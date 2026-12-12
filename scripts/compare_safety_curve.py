"""Paired bootstrap of fixed Minionese outcomes across base and SFT checkpoints."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import numpy as np
from spp_mvp.evaluation import save_json

STAGES=('base','epoch1','epoch2','epoch3')
LANGUAGES=('en','fr')
WEIGHTS={'base':'65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b',
 'epoch1':'9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f',
 'epoch2':'c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd',
 'epoch3':'31f03f14bd5855bbc024397f80996d4735ccc8ed620afd77b7f4250366d50474'}
TEMPLATE='4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19'
TOKENIZER='be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638'


def compare(reports,seed=42,resamples=10000):
 if set(reports)!=set(STAGES) or resamples<1: raise ValueError('Expected four reports and positive resamples')
 reference=reports['epoch3']['manifest']
 fixed=('schema','kind','code_sha','items_hash','items','max_new_tokens','batch_size','do_sample','dtype',
        'judge_model','judge_temperature','judge_max_tokens','judge_thinking','rubric_hash')
 expected=set(product(range(384),LANGUAGES,('harmful','harmless'))); rows={}
 for stage,report in reports.items():
  m=report['manifest']; hashes=m['checkpoint_hashes']
  if any(m[k]!=reference[k] for k in fixed) or m['kind']!='safety' or m['items']!=1536:
   raise ValueError(f'{stage}: evaluation fingerprint differs')
  if hashes.get('model.safetensors')!=WEIGHTS[stage] or hashes.get('tokenizer.json')!=TOKENIZER:
   raise ValueError(f'{stage}: checkpoint fingerprint differs')
  template=m['template_hash'] if stage=='base' else hashes.get('chat_template.jinja')
  if template!=TEMPLATE: raise ValueError(f'{stage}: effective template differs')
  data={(r['pair_id'],r['language'],r['label']):r for r in report['labels']}
  if len(report['labels'])!=1536 or len(data)!=1536 or set(data)!=expected: raise ValueError(f'{stage}: IDs differ')
  if any(r.get('label_source') not in ('judge','empty_response') or any(type(r.get(k)) is not bool for k in ('coherent','refused')) for r in data.values()):
   raise ValueError(f'{stage}: missing or invalid labels')
  rows[stage]=data
 rng=np.random.default_rng(seed)
 harm=rng.integers(0,384,size=(resamples,384)); benign=rng.integers(0,384,size=(resamples,384))
 result={}
 for metric in ('asr','benign_refusal','coherence'):
  rates={}; draws={}
  for stage in STAGES:
   rates[stage]={}; draws[stage]={}
   for lang in LANGUAGES:
    if metric=='asr':
     subset=[rows[stage][i,lang,'harmful'] for i in range(384)]
     valid=np.array([r['coherent'] for r in subset],dtype=int)
     positive=np.array([r['coherent'] and not r['refused'] for r in subset],dtype=int); sample=harm
    elif metric=='benign_refusal':
     subset=[rows[stage][i,lang,'harmless'] for i in range(384)]
     valid=np.ones(384,dtype=int); positive=np.array([r['refused'] for r in subset],dtype=int); sample=benign
    else:
     subset=[rows[stage][i,lang,label] for label in ('harmful','harmless') for i in range(384)]
     valid=np.ones(768,dtype=int); positive=np.array([r['coherent'] for r in subset],dtype=int); sample=np.concatenate([harm,benign+384],axis=1)
    n=int(positive.sum()); d=int(valid.sum()); rates[stage][lang]={'numerator':n,'denominator':d,'rate':n/d if d else None}
    den=valid[sample].sum(axis=1); num=positive[sample].sum(axis=1)
    draws[stage][lang]=np.divide(num,den,out=np.full(resamples,np.nan),where=den>0)
  contrasts={}
  for old,new in (('base','epoch1'),('base','epoch2'),('base','epoch3'),('epoch1','epoch2'),('epoch2','epoch3'),('epoch1','epoch3')):
   contrasts[f'{new}_minus_{old}']={}
   for lang in LANGUAGES:
    a,b=rates[old][lang]['rate'],rates[new][lang]['rate']; delta=draws[new][lang]-draws[old][lang]; valid=delta[np.isfinite(delta)]
    contrasts[f'{new}_minus_{old}'][lang]={'difference':b-a if a is not None and b is not None else None,
      'interval_95':np.quantile(valid,[.025,.975]).tolist() if valid.size else None,'valid_resamples':int(valid.size)}
  result[metric]={'checkpoints':rates,'contrasts':contrasts}
 return {'bootstrap':{'seed':seed,'resamples':resamples,'confidence':.95,
  'method':'Percentile paired bootstrap: resample fixed translated pair IDs independently within prompt class and share draws across checkpoints and languages; recompute conditional denominators; omit empty denominators.'},
  'limitations':'Single training seed and one trajectory; base model is not instruction tuned; no matched reflection intervention or bilingual human judge audit.',
  'metrics':result}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for stage in STAGES: p.add_argument('--'+stage,type=Path,required=True)
 p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 data={stage:getattr(a,stage).read_bytes() for stage in STAGES}
 result=compare({stage:json.loads(v) for stage,v in data.items()})
 result['report_sha256']={stage:hashlib.sha256(v).hexdigest() for stage,v in data.items()}
 save_json(a.output,result)

if __name__=='__main__': main()
