"""Audit native Turkish WildChat prompts via the public dataset viewer, no inference."""
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import HfApi

SPEC = importlib.util.spec_from_file_location('tr_post', Path(__file__).with_name('annotate_wildchat_tr.py'))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)
OUT = Path('datasets/terra-100k/wildchat/turkish-selection')
URL = 'https://datasets-server.huggingface.co/filter'
PARAMS = dict(dataset='allenai/WildChat-1M', config='default', split='train',
              where='"language" = \'Turkish\'')


def page(offset, length=100):
    for attempt in range(5):
        try:
            response = requests.get(URL, params=dict(PARAMS, offset=offset, length=length), timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    before = HfApi().dataset_info(PARAMS['dataset']).sha
    if before != module.REVISION:
        raise SystemExit('Dataset revision changed; review before selection')
    total = page(0, 1)['num_rows_total']
    print(f'Turkish conversations in viewer: {total}', flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(page, range(0, total, 100)):
            assert result['num_rows_total'] == total
            rows.extend(item['row'] for item in result['rows'])
            print(f'FETCH {len(rows)}/{total}', flush=True)
    assert len(rows) == total
    after = HfApi().dataset_info(PARAMS['dataset']).sha
    assert before == after
    prompts = {}
    for row in rows:
        prompt = module.eligible_prompt(row)
        if prompt:
            prompts.setdefault(prompt['id'], prompt)
    selected = sorted(prompts.values(), key=lambda row: row['id'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'available-prompts.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in selected))
    (OUT / 'available-prompt-ids.tr.txt').write_text(''.join(row['id']+'\n' for row in selected))
    metadata = dict(dataset=PARAMS['dataset'], observed_hub_revision_before=before,
                    observed_hub_revision_after=after, retrieval='Hugging Face dataset viewer /filter; viewer revision not independently pinned',
                    total_turkish_conversations=total, eligible_unique_prompts=len(selected),
                    requested=15000, enough=len(selected)>=15000,
                    filters='Native Turkish; first user turn; nonempty <=4000 chars; not toxic/redacted; unique conversation_hash',
                    ordering='conversation_hash ascending', inference_requests=0)
    (OUT / 'selection.metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
