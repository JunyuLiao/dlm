import json

from experiments import gate1_8_verdict as v


def _state(path, state, batch, budget, w1, em, dense=100.):
    am = dict(dense_us=dense, dense_step_ms=1.)
    for name, r in dict(w1_rc2_full=w1, **{f"em@{b}": x for b, x in em.items()}).items():
        am[name] = dict(amortized_us=r * dense, vs_dense=dict(ratio=r, ci_lo=r - .01, ci_hi=r + .01))
    path.joinpath(f"state_{state}_b{batch}.json").write_text(json.dumps(dict(
        state=state, batch=batch, budget=budget, em_budgets=sorted(em), amortized=am, b_lat_vs_w1=max(em))))


def _summary(acc, nc):
    return dict(accuracy=acc, N_over_C=nc)


def _write(tmp_path, acc4k97=73.):
    lat = tmp_path / "lat"
    lat.mkdir()
    for key in v.LAT_B1 + v.LAT_BATCHED + v.LAT_DG:
        state, batch = key.rsplit("_b", 1)
        _state(lat, state, int(batch), 26, .6 if key in v.LAT_B1 + ("g18_ruler4k_97_b1",) else .4, {26: .5, 52: .65, 78: .7})
    cells = {}
    for cell in list(v.ACC) + ["llada/ruler32k/97"]:
        cells[cell] = dict(summaries=dict(winner=_summary(acc4k97 if cell.endswith("4k/97") else 90., 4.),
                                          allkept_fa4=_summary(91., 4.)),
                           comparisons={"winner - exact_mass_2b": dict(diff=1., ci_lo=-1., ci_hi=3.)})
    cells["llada/ruler32k/95"]["comparisons"]["winner - em78"] = dict(diff=3., ci_lo=.5, ci_hi=6., nc_ratio=1.)
    final = tmp_path / "final"
    final.mkdir()
    (final / "paired_comparisons.json").write_text(json.dumps(dict(cells=cells)))
    return final, lat


def test_verdict_criteria_and_em2b_latency(tmp_path, monkeypatch):
    final, lat = _write(tmp_path)
    monkeypatch.setattr("sys.argv", ["v", str(final), "--latency-dirs", str(lat), "--blat", "llada/ruler32k/95=em78"])
    v.main()
    out = json.loads((final / "go_no_go.json").read_text())
    c = out["criteria"]
    assert c["latency_llada_b1"] and not out["latency"]["llada_b1"]["passed_strict"]
    assert c["latency_batched"] and c["latency_dg"] and c["accuracy"] and c["n_over_c"] and c["em_b_lat"]
    # W1 (0.6) costs less than EM@2B = em@52 (0.65) and has a non-negative point difference
    assert out["em_2b"]["cells"]["llada/ruler32k/95"]["winner_cheaper"] is True
    assert out["em_b_lat"]["cells"]["llada/ruler32k/95"]["b_lat_is_grid_max"] is True
    assert out["verdict"] == "GO"


def test_verdict_fails_on_one_accuracy_threshold(tmp_path, monkeypatch):
    final, lat = _write(tmp_path, acc4k97=71.9)
    monkeypatch.setattr("sys.argv", ["v", str(final), "--latency-dirs", str(lat), "--blat", "llada/ruler32k/95=em78"])
    v.main()
    out = json.loads((final / "go_no_go.json").read_text())
    assert out["accuracy"]["llada/ruler4k/97"]["passed"] is False
    assert out["verdict"] == "NO-GO"
