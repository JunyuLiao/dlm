"""Gate 1.9 Stage 1D: the pre-registered Branch A / Branch B gate from the Stage 1 recall screens and the
CUDA-graph discovery latency, written as ``stage1_discovery/attempt001/branch_decision.json``.

Pre-registered rule (mission brief):

* Branch A if a proxy reaches >= 95% retained mass on LLaDA 4K / 32K and DG 45K, >= 90% needle recall, and
  refresh <= 0.30x dense at LLaDA 32K / 128K (B = 1, 8) and <= 0.20x at DG 128K;
* otherwise Branch B if the fused dense-with-summary costs <= 1.25x dense;
* if a relaxed (<= 0.40x) A proxy clearly beats B, document both and choose the higher-headroom option.

Operational definitions (stated before reading the latency results; the recall screen had been read):
retained mass = pool-restricted R1 retained mass / full-discovery R1 retained mass (mean over events,
``mass_ratio_r1_of_means`` of the A5 pool screen at the stated pool multiple); needle recall = coverage of the
exact top-B (Exact Mass) set by the coarse pool on needle tasks (``em_pool_coverage``, needle scope; DG has no
needle scope and uses all events); refresh = the full A5 chain (coarse + top-M + pool discovery + R1 select +
pack) / ``SplitDenseFused`` (paired round medians).
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_pool(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[(r["panel"], r["scope"], r["proxy"], int(float(r["mult"])))] = r
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", nargs="+", type=Path, required=True, help="latency output dirs (newest last)")
    parser.add_argument("--dg-latency", type=Path, required=True)
    args = parser.parse_args()
    from experiments import gate1_9_common as c
    s1 = c.STUDY / "stage1_discovery/attempt001"
    pools = {}
    for p in (s1 / "proxy_pool_recall.csv", s1 / "pass2/proxy_pool_recall.csv"):
        pools.update(load_pool(p))
    states = {}
    for d in args.latency:
        for f in sorted(d.glob("state_*.json")):
            s = json.loads(f.read_text())
            states[(s["state"], s["batch"])] = dict(s, source=str(f.resolve().relative_to(REPO)))
    dg = {json.loads(f.read_text())["state"]: json.loads(f.read_text()) for f in args.dg_latency.glob("state_*.json")}
    proxy = "A5:A1_qp8_stride_amax_fp8"
    recall = {}
    for mult in (4, 8):
        recall[f"x{mult}"] = dict(
            llada_4k_mass_ratio=float(pools[("llada_ruler4k_97", "all", proxy, mult)]["mass_ratio_r1_of_means"]),
            llada_32k_mass_ratio=float(pools[("llada_ruler32k_95", "all", proxy, mult)]["mass_ratio_r1_of_means"]),
            dg_45k_mass_ratio=float(pools[("dg_gw45k_64", "all", proxy.replace("qp8", "qp64"), mult)]
                                    ["mass_ratio_r1_of_means"]),
            llada_4k_needle_recall=float(pools[("llada_ruler4k_97", "needle", proxy, mult)]["em_pool_coverage"]),
            llada_32k_needle_recall=float(pools[("llada_ruler32k_95", "needle", proxy, mult)]["em_pool_coverage"]),
            dg_45k_recall_all=float(pools[("dg_gw45k_64", "all", proxy.replace("qp8", "qp64"), mult)]
                                    ["em_pool_coverage"]))
    lat = {}
    for (state, batch), s in sorted(states.items()):
        r = s["refresh_vs_dense"]
        lat[f"{state}_b{batch}"] = dict(
            dense_us=s["phase2_us"]["dense"],
            a5_a1_x4_r1=r["refresh_a5_a1_fp8_qp8_amax_x4_r1"]["ratio"],
            a5_a1_x8_r1=r["refresh_a5_a1_fp8_qp8_amax_x8_r1"]["ratio"],
            a5_best_any=min(v["ratio"] for k, v in r.items() if k.startswith("refresh_a5")),
            exact_r1=r["refresh_exact_r1"]["ratio"], exact_em_g18=r["refresh_exact_em"]["ratio"],
            dirB_dense_summary=r["dirB"]["ratio"], dirB_refresh_r1=r["refresh_dirB_r1"]["ratio"],
            coarse_choice=s["choices"]["coarse"]["a1_fp8_qp8_amax"], source=s["source"])
    gate_states = [k for k in lat if k.split("_b")[0] in ("llada_32k", "llada_128k") and k.endswith(("_b1", "_b8"))]
    a_recall_ok = all(v >= 0.95 for m in recall.values() for k, v in m.items() if "mass" in k)
    needle_ok = {m: min(v for k, v in recall[m].items() if "recall" in k) >= 0.90 for m in recall}
    a_latency = {k: lat[k]["a5_best_any"] for k in gate_states}
    a_latency_ok = all(v <= 0.30 for v in a_latency.values())
    a_relaxed_ok = all(v <= 0.40 for v in a_latency.values())
    b_ratio = {k: lat[k]["dirB_dense_summary"] for k in gate_states}
    b_ok = all(v <= 1.25 for v in b_ratio.values())
    dg_note = {k: v["vs_dense"] for k, v in dg.items()}
    decision = dict(
        rule=__doc__.split("Pre-registered rule (mission brief):")[1].split("Operational")[0].strip(),
        definitions=__doc__.split("Operational definitions")[1].strip(),
        recall=recall, latency=lat, dg_latency=dg_note,
        branch_a=dict(recall_mass_ok=a_recall_ok, needle_ok_by_pool=needle_ok, refresh_ratio=a_latency,
                      refresh_ok=a_latency_ok, relaxed_ok=a_relaxed_ok,
                      dg_128k_note="no DG coarse kernel was built: LLaDA already fails the refresh bound"),
        branch_b=dict(dense_summary_ratio=b_ratio, ok=b_ok,
                      note="Triton split-KV dense-with-summary probe; the same kernel without the summary store "
                           "is also slower than SplitDenseFused, so B would need an FA4-integrated variant"),
    )
    if a_recall_ok and any(needle_ok.values()) and a_latency_ok:
        decision["branch"] = "A"
    elif b_ok:
        decision["branch"] = "B"
    else:
        decision["branch"] = "none"
        decision["fallback"] = (
            "Neither branch passes. Higher headroom: Direction A's chain is made of Triton components that can be "
            "tuned (coarse read at ~1/3 of HBM bandwidth), while Direction B needs FA4 surgery. Stage 2 keeps "
            "the residual-mass rule on exact discovery as the primary arm and screens the A5 sub-linear "
            "discovery (Sub-EM / R1-sub) for the same-discovery comparisons; the latency verdict is expected to "
            "be NO-GO.")
    out = s1 / "branch_decision.json"
    c.write(out, decision)
    print(json.dumps(dict(branch=decision["branch"], a=decision["branch_a"]["refresh_ratio"], b=b_ratio), indent=1))


if __name__ == "__main__":
    main()
