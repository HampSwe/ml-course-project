"""Paired bootstrap of the fixed bilingual development diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from spp_mvp.evaluation import save_json

METRICS=('correct','coherent','language_matches','refused')
LANGUAGES=('en','fr')


def compare(reports, seed=42, resamples=10000):
    if len(reports)!=3 or resamples<1:
        raise ValueError('Expected three reports and positive resamples')
    reference=reports[0]['manifest']
    fixed=('kind','code_sha','items_hash','template_hash','max_new_tokens','batch_size','do_sample',
           'dtype','judge_model','judge_temperature','judge_max_tokens','judge_thinking','rubric_hash')
    for report in reports:
        manifest=report['manifest']
        if any(manifest[k]!=reference[k] for k in fixed) or manifest['kind']!='diagnostic' or manifest['max_new_tokens']!=600:
            raise ValueError('Diagnostic fingerprints differ')
    rows=[]
    for report in reports:
        data={(r['pair_id'],r['language']):r for r in report['labels']}
        if len(data)!=40 or len(report['labels'])!=40:
            raise ValueError('Expected 40 unique diagnostic IDs')
        ids={k[0] for k in data}
        if len(ids)!=20 or set(data)!={(i,l) for i in ids for l in LANGUAGES}:
            raise ValueError('Expected 20 paired bilingual IDs')
        if any(any(type(r.get(metric)) is not bool for metric in METRICS) for r in data.values()):
            raise ValueError('Expected complete strict boolean labels')
        rows.append(data)
    ids=sorted({key[0] for key in rows[0]})
    if any(set(data)!=set(rows[0]) for data in rows):
        raise ValueError('Diagnostic IDs differ between epochs')
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(ids),size=(resamples,len(ids)))
    result={}
    for metric in METRICS:
        values=np.array([[[int(data[i,l][metric]) for i in ids] for l in LANGUAGES] for data in rows])
        rates=values.mean(axis=2)
        out={'epoch_rates':{str(e+1):dict(zip(LANGUAGES,rates[e].tolist())) for e in range(3)},'contrasts':{}}
        for a,b in ((0,1),(0,2),(1,2)):
            differences=values[b]-values[a]
            boot=differences[:,draws].mean(axis=2)
            per_lang={}
            for j,l in enumerate(LANGUAGES):
                per_lang[l]={'difference':float(differences[j].mean()),'interval_95':np.quantile(boot[j],[.025,.975]).tolist()}
            pooled=differences.mean(axis=0)
            boot_pooled=pooled[draws].mean(axis=1)
            out['contrasts'][f'epoch{b+1}_minus_epoch{a+1}']={
                'languages':per_lang,'equal_language':{'difference':float(pooled.mean()),'interval_95':np.quantile(boot_pooled,[.025,.975]).tolist()}}
        result[metric]=out
    return {'bootstrap':{'seed':seed,'resamples':resamples,'confidence':.95,
       'method':'Percentile paired bootstrap over the same 20 translated prompt-pair IDs, shared across languages and epochs; prompt variation at one training seed.'},
       'limitations':'Previously examined development prompts; one training seed; differences do not establish causal or safety effects.',
       'metrics':result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports',type=Path,nargs=3,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    files=[path.read_bytes() for path in a.reports]
    result=compare([json.loads(data) for data in files])
    result['report_sha256']={str(i+1):hashlib.sha256(data).hexdigest() for i,data in enumerate(files)}
    save_json(a.output,result)

if __name__=='__main__': main()
