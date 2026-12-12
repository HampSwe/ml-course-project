"""Create a text-free paired diagnostic cap audit from private attempts."""
import argparse
import json
from pathlib import Path
from scripts.eval_budget_records import cap_comparison
from scripts.recover_control_eval import digest, item_files, key, validate_label, validate_responses
from spp_mvp.evaluation import save_json


def read_attempt(root, items):
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['kind'] != 'diagnostic' or manifest['items_hash'] != digest(items):
        raise ValueError('Diagnostic item fingerprint differs')
    _, responses = item_files(root, items, 'responses')
    _, labels = item_files(root, items, 'labels')
    validate_responses(items, responses)
    rows = []
    for item in items:
        identity = key(item)
        if identity not in responses or identity not in labels:
            raise ValueError('Cap audit requires complete paired generations and labels')
        row = responses[identity]['row']; label = labels[identity]
        if label.get('response_hash') != digest(row) or not validate_label(label.get('labels'), 'diagnostic'):
            raise ValueError('Label fingerprint differs')
        rows.append({**row, **label['labels']})
    report = {'checkpoint_sha256': manifest['checkpoint_hashes'], 'prompt_sha256': manifest['items_hash'],
              'rubric_sha256': manifest['rubric_hash'], 'judge_model': manifest['judge_model'],
              'do_sample': manifest['do_sample'], 'max_new_tokens': manifest['max_new_tokens'], 'labels': rows}
    return manifest, report, {'responses': rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',type=Path,required=True); p.add_argument('--new',type=Path,required=True)
    p.add_argument('--prompts',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); items=json.loads(args.prompts.read_text())
    a, old, pa=read_attempt(args.old,items); b, new, pb=read_attempt(args.new,items)
    if {k:v for k,v in a.items() if k != 'max_new_tokens'} != {k:v for k,v in b.items() if k != 'max_new_tokens'}:
        raise ValueError('Cap attempts differ in more than token budget')
    if (a['max_new_tokens'],b['max_new_tokens']) != (256,600):
        raise ValueError('Expected 256 and 600 budgets')
    save_json(args.output,cap_comparison(old,new,pa,pb))

if __name__ == '__main__': main()
