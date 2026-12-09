import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from spp_mvp.sft import encode_dialogue
from spp_mvp.training import ASSISTANT_END_ID, load_tokenizer

os.umask(0o077)
project = Path.cwd()
staging = Path("/tmp/kuma-bilingual-sft-HLIokBHo")
rev = "71bbcecafffd9c8d25ad645bc743b2dfdfcfd956"
src = Path("/var/tmp") / f"epfl-dlab-{os.getuid()}-{rev}"
folder = project / "datasets/terra-100k/wildchat"
selection = folder / "aiaas-deepseek-en-15k-prompt-ids.txt"
promptsfile = project / "runs/aiaas-deepseek/wildchat-30k/wildchat-prompts.jsonl"
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
def fmt_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)
def lines(path):
    with path.open() as f:
        yield from (json.loads(line) for line in f)
def seeded(doc_id):
    return hashlib.sha256(f"42:{doc_id}".encode()).digest(), doc_id
selected=selection.read_text().splitlines()
assert len(selected)==len(set(selected))==15000
chosen = set(selected)
local = {r["id"]:r["user"] for r in lines(promptsfile) if r["language"]=="en" and r["id"] in chosen}
assert chosen==local.keys()
fr = set((folder / "aiaas-deepseek-fr-15k-reply-ids.txt").read_text().splitlines())
shards = json.loads((src/"shards.json").read_text())
paths = [src / Path(e["path"]).name for e in shards]
assert len(paths)==6 and all(p.is_file() for p in paths)
all_ids = set()
counts=Counter()
for p in paths:
    pf=pq.ParquetFile(p)
    for batch in pf.iter_batches(columns=["source_id"],batch_size=5000):
        ids=batch[0].to_pylist()
        all_ids.update(ids)
        counts['total_rows']+=len(ids)
counts['distinct_source_ids']=len(all_ids)
counts['historical_ids_present']=len(chosen & all_ids)
print("Initial source-ID overlap",dict(counts),flush=True)
reserve = sorted(all_ids-chosen-fr,key=seeded)[:22000]
candidate = pa.array(sorted(set(reserve) | (chosen & all_ids)), type=pa.string())
pool = {}
for path in paths:
    pf=pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["source_id","source","meta","messages_cite","messages_nocite","messages_original"],batch_size=512):
        valid_batch = batch.filter(pc.is_in(batch.column("source_id"),value_set=candidate))
        for r in valid_batch.to_pylist():
            i=r['source_id']
            if i in fr or r['source']!='wildchat' or json.loads(r['meta'])['language']!='English':
                counts['bad_source_or_cross_language_id']+=1
                continue
            pairs = [r[k] for k in ('messages_cite','messages_nocite','messages_original')]
            if not re.fullmatch(r'[0-9a-f]{32}',i) or any([v['role'] for v in pair]!=['user','assistant'] for pair in pairs):
                counts['malformed_id_or_roles']+=1
                continue
            user, cited=(v['content'] for v in pairs[0])
            if not all(isinstance(v,str) and v.strip() for v in (user,cited)) or not all(v[0]['content']==user for v in pairs[1:]):
                counts['malformed_text_or_inconsistent_prompt']+=1
                continue
            if i in chosen and local[i]!=user:
                counts['historical_prompt_text_mismatch']+=1
                continue
            if i in pool:
                assert pool[i]==(user,cited),f'conflicting duplicated source_id {i}'
            pool[i]=(user,cited)
    print('Parsed',path.name,len(pool),flush=True)
counts['historical_ids_with_exact_text']=len(chosen & pool.keys())
model_dir=Path('/tmp/epfl-sft-fr-RxT5S3/model')
template=Path('/tmp/epfl-sft-fr-RxT5S3/instruct/chat_template.jinja')
tokenizer=load_tokenizer(str(model_dir),'1b7276176e564fc0cc7d7c3b991a8d653c8b8792')
tokenizer.chat_template=template.read_text()
out=staging/'dlab-en.jsonl'
tmp=out.with_suffix('.partial')
saved=set()
with tmp.open('x') as f:
    for i in selected+reserve:
        if i in saved or i not in pool: continue
        user,cited=pool[i]
        data={"id":i,"messages":[{"role":"user","content":user},{"role":"assistant","content":cited}]}
        try:
            encoded=encode_dialogue(data,tokenizer,2048)
        except ValueError as exc:
            if 'assistant start and end' not in str(exc) and 'no assistant response tokens' not in str(exc):
                raise
            counts['fit_rejected_historical' if i in chosen else 'fit_rejected_reserve']+=1
            continue
        if ASSISTANT_END_ID not in encoded["input_ids"]:
            counts['responses_truncated_at_2048']+=1
        f.write(fmt_json({"id":i,"source_id":i,"language":"en","user":user,"cited":cited})+"\n")
        counts['selected_original_ids' if i in chosen else 'selected_replacements']+=1
        saved.add(i)
        if len(saved)==15000: break
    f.flush()
    os.fsync(f.fileno())
assert len(saved)==15000 and not saved & fr
tmp.replace(out)
read=list(lines(out))
assert {r["id"] for r in read}==saved and len(read)==len(saved) and all(r["source_id"]==r["id"] and r["language"]=="en" and (r['user'],r['cited'])==pool[r['id']] for r in read)
sha=digest(out)
manifest={
   "dataset":"dlab-spp/sp-sft-normal-300k", "revision":rev, "split":"train",
   "source":"wildchat","language":"en","response_column":"messages_cite","source_id":"WildChat conversation_hash",
   "source_record":{"user":"messages_cite[0].content","cited":"messages_cite[1].content"},
   "license":"apache-2.0","upstream_wildchat_license":"odc-by","generator":"Qwen3.5-35B-A3B-FP8",
   "selection":"Original EN 15k prompt IDs in published order when source_id and user text match, then SHA256 of UTF-8 '42:<source_id>' in ascending byte order as fallback; exclude French selected IDs and reject rows without a representable assistant target in the 2048-token SFT template.",
   "seed":42,"original_selection_sha256":digest(selection),"source_shards_sha256":{s['path']:s['lfs']['oid'] for s in shards},
   "tokenizer_sha256":digest(model_dir/"tokenizer.json"),"template_sha256":digest(template),"sequence_length":2048,
   "sha256":sha, "output_sha256":sha, "count":15000, "counts":dict(counts)}
m=staging/'dlab-en.metadata.json'
m_tmp=m.with_suffix('.partial')
m_tmp.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
m_tmp.replace(m)
print("EN_READY",sha,out.stat().st_size,dict(counts),flush=True)
