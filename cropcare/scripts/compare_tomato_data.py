"""Compare development cohorts with a matching frozen encoder and head search."""
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from cropcare.data import read_manifest, manifest_digest
from cropcare.external import file_sha256, paired_accuracy_change, decontaminate
from cropcare.training import partition

root = Path('cropcare/artifacts')
parent = read_manifest(root / 'disease-training.csv')
rows = read_manifest(root / 'tomato-training.csv')
assert rows[:len(parent)] == parent
bundles = [root / 'tomato-pilot' / f'adapt-dino-{name}.pt' for name in ['6635979e1584', '7c1bd1657935']]
checkpoints = [torch.load(p, map_location='cpu', weights_only=True) for p in bundles]
labels = checkpoints[0]['labels']
assert labels == checkpoints[1]['labels']
truth = np.array([labels.index(r['label']) for r in rows])
before = np.load(root / 'tomato-pilot/reference-adapt-dino-6635979e1584-dd0fafb11068.probabilities.npy')
after = np.load(bundles[1].with_suffix('.probabilities.npy'))
indices = partition(rows, 'val', {r['source'] for r in rows})
cohorts = {
    'old_field': [i for i in indices if i < len(parent) and rows[i]['source'] != 'plantvillage'],
    'new_tomato': [i for i in indices if i >= len(parent)],
    'plantvillage': [i for i in indices if rows[i]['source'] == 'plantvillage'],
    'old_plantdoc': [i for i in indices if rows[i]['source'] == 'plantdoc'],
}
report = {'manifest': manifest_digest(root / 'tomato-training.csv'), 'model_hashes': {str(p): file_sha256(p) for p in bundles}, 'cohorts': {}, 'thresholds': [c.get('threshold') for c in checkpoints], 'note': 'Development validation only. Matching fixed pretrained DINO224 full-image encoder, C-search and sampling cap. New collection includes reused web provenance, not an independent regional trial.'}
for name, selected in cohorts.items():
    selected = np.array(selected)
    assert np.isfinite(before[selected]).all() and np.isfinite(after[selected]).all()
    y = truth[selected]
    predictions = [p[selected].argmax(1) for p in [before, after]]
    present = np.unique(y)
    report['cohorts'][name] = {
        'groups': len(y),
        'models': [{'accuracy': accuracy_score(y,p), 'macro_f1': f1_score(y,p,labels=present,average='macro',zero_division=0), 'recall': dict(zip([labels[i] for i in present],recall_score(y,p,labels=present,average=None,zero_division=0)))} for p in predictions],
        'paired_change': paired_accuracy_change(predictions[0] == y, predictions[1] == y),
    }
    report['cohorts'][name]['paired_change']['note'] = '2000 paired development-group resamples, seed2026; conditional on this validation cohort and selected heads, not unbiased test or regional evidence'
protected = read_manifest(root / 'plantwild-evaluation.csv') + read_manifest(root / 'cds-reserved.csv')
_, exclusions = decontaminate(protected, rows[len(parent):])
assert not exclusions, exclusions
report['protected_overlap_exclusions'] = exclusions
report['protected_digests'] = {name: manifest_digest(root / name) for name in ['plantwild-evaluation.csv','cds-reserved.csv']}
report['decision'] = 'Do not promote the head or launch a full adaptation campaign yet: new-source gains accompany regressions on old validation. Retain audited data for source-balanced sampling/weighting and error-image curation experiments on validation only.'
output = root / 'tomato-pilot/data-ablation.json'
output.write_text(json.dumps(report,indent=2))
for name, result in report['cohorts'].items():
    print(name, result['groups'], [round(m['accuracy'] * 100,2) for m in result['models']], result['paired_change'])
print('thresholds', report['thresholds'], 'protected overlaps', exclusions)
