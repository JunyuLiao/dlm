"""Exact valid token-pair opportunities; logical tile and CTA work stay separate."""
from collections import Counter


def positive_sum(first,last):
    if last<first or last<=0:return 0
    first=max(1,first)
    return (first+last)*(last-first+1)//2


def capped_consecutive_sum(first,last,cap):
    n=max(0,last-first+1)
    return n*cap-positive_sum(cap-last,cap-first)


def valid_pairs(phase,length,start,n):
    if phase not in ('prefill','commit','denoise') or not 0<=start<=start+n<=length:
        raise ValueError('invalid native attention geometry')
    if phase=='denoise':
        global_pairs=n*length
        local_pairs=capped_consecutive_sum(start+1024,start+n-1+1024,length)-positive_sum(start-1023,start+n-1-1023)
    else:
        global_pairs=positive_sum(start+1,start+n)
        local_pairs=capped_consecutive_sum(start+1,start+n,1024)
    return dict(global_pairs=global_pairs*5*16,local_pairs=local_pairs*25*16)


def aggregate(geometry):
    counts=Counter()
    for phase,length,start,n in geometry:
        for key,value in valid_pairs(phase,length,start,n).items():counts[f'{phase}_{key}']+=value
    return dict(counts)
