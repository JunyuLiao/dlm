"""Reconstruct scorer input from immutable output IDs without stripping markup."""
import hashlib, inspect, json, importlib.metadata
from pathlib import Path
from scripts import dg_fresh_campaign as c

_TOKENIZER=None
AUDIT=None


def canonical_text(raw):
    global _TOKENIZER
    if _TOKENIZER is None:
        from tokenizers import Tokenizer
        _TOKENIZER=Tokenizer.from_file(str(c.MODEL/'tokenizer.json'))
    text=_TOKENIZER.decode(raw['tokens'],skip_special_tokens=False)
    if AUDIT is not None:
        c.append(AUDIT,dict(suite=raw['suite'],arm=raw['arm'],id=raw['id'],seed=raw['seed'],
            output_sha256=raw['output_sha256'],T=raw['T'],
            canonical_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            display_text_sha256=hashlib.sha256(raw['text'].encode()).hexdigest(),
            display_equals_special_stripped=raw['text']==_TOKENIZER.decode(raw['tokens'],skip_special_tokens=True),
            canonical_final_channel='<channel|>' in text,display_final_channel='<channel|>' in raw['text']))
    return text


def clone(function,replacements,extra=None,file=None):
    source=inspect.getsource(function);revised=source
    for old,new in replacements:
        assert revised.count(old)==1,(function.__name__,old,revised.count(old))
        revised=revised.replace(old,new)
    undone=revised
    for old,new in reversed(replacements):
        assert undone.count(new)==1
        undone=undone.replace(new,old)
    assert undone==source
    namespace=dict(function.__globals__)
    namespace.update(extra or {})
    if file is not None:namespace['__file__']=file
    exec(compile(revised,'<canonical_scoring_representation_only>','exec'),namespace)
    return namespace[function.__name__],dict(original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        revised_source_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        edits=[dict(old=old,new=new) for old,new in replacements],exact_reversible_edits=True)


def binding(root):
    p=c.read(root/'protocol.json');tokenizer=c.MODEL/'tokenizer.json'
    assert c.sha(tokenizer)==p['model_files']['tokenizer.json']['sha256']
    return dict(root_protocol_sha256=c.sha(root/'protocol.json'),tokenizer_sha256=c.sha(tokenizer),
        tokenizers_version=importlib.metadata.version('tokenizers'),
        decoder='checkpoint tokenizers.Tokenizer.decode(output_ids,skip_special_tokens=False)',
        reason='vLLM display text strips special final-channel delimiters; token IDs preserve them',
        official_final_response_extraction_unchanged=True,official_scoring_math_unchanged=True,
        private_generations_and_output_ids_unchanged=True,accuracy_used_for_threshold_choice=False,
        source_sha256=c.sha(Path(__file__)))
