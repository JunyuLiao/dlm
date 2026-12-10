"""Post-request work models; never called inside an attention/model forward."""
from collections import Counter
import math


def work_model(arm,geometry,counts):
    result=Counter()
    if arm.startswith('dense_'):return dict(result)
    for phase,length,start,n in geometry:
        if phase!='denoise':continue
        real=n*16*512*2;packed=math.ceil(n/128)*128*16*512*2
        # Current native LBNHC uses two KV-head FA4 launches and concatenates
        # their outputs. Count source-level copies, not measured HBM bytes.
        if n%128!=0 or n>1:
            result['consumer_query_pack_read_bytes']+=5*real
            result['consumer_query_pack_write_bytes']+=5*(real if n%128==0 else packed+real)
        result['consumer_result_concat_read_bytes']+=5*packed
        result['consumer_result_concat_write_bytes']+=5*packed
        result['consumer_result_reorder_read_bytes']+=5*real
        result['consumer_result_reorder_write_bytes']+=5*real
        result['consumer_native_output_copy_read_bytes']+=5*real
        result['consumer_native_output_copy_write_bytes']+=5*real
    if arm in ('v2_cti_r4','v2_cti_length_r4','v2_cti_cgate_r4'):
        result['discovery_projected_PV_valid_pairs']=counts['discovery_qk_pairs']
        result['discovery_projected_PV_dimension']=32
        result['derived_projection_multiply_adds']=counts.get('derived_projection_updated_tokens',0)*512*32
        result['derived_value_square_reduction_elements']=counts.get('derived_cache_updated_keys',0)*2*512
    elif arm=='cumulative_d512_r4':
        assert counts['discovery_qk_pairs']%3==0
        result['discovery_fullD512_PV_valid_pairs']=2*(counts['discovery_qk_pairs']//3)
        result['discovery_fullD512_PV_dimension']=512
        result['derived_value_square_reduction_elements']=counts.get('derived_cache_updated_keys',0)*2*512
    result['consumer_copy_traffic_model_bytes']=sum(v for k,v in result.items() if k.endswith('_bytes'))
    return dict(result)
