"""Count class-weight skew, recurring failures, and wrong-crop development errors."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from cropcare.catalog import CATALOG
from cropcare.data import read_manifest
from cropcare.training import partition
from cropcare.balancing import additive_weights

root = Path('cropcare/artifacts')
rows = read_manifest(root/'tomato-training.csv')
studies = {}
counts = Counter()
for name in ['pretrained','pretrained-low-weight','adapted']:
    report = json.loads((root/'balance-pilot'/name/'balance-study.json').read_text())
    per_class = Counter()
    for c in report['candidates']:
        if c['alpha']:
            for label, metrics in c['metrics']['old_field']['per_class'].items():
                if label in CATALOG and metrics['support'] >= 10:
                    before = report['control']['old_field']['per_class'][label]['recall']
                    if metrics['recall'] < before-.05-1e-9:
                        per_class[label] += 1
    studies[name] = {'recurring_recall_regressions': dict(per_class), 'nonzero_candidates': sum(c['alpha']>0 for c in report['candidates'])}
    counts.update(per_class)
p = json.loads((root/'balance-pilot/pretrained/protocol.json').read_text())
base, new = np.array(p['base_indices']), np.array(p['additional_indices'])
before = additive_weights(rows, base, new, 0)
after = additive_weights(rows, base, new, 1)
train = np.concatenate([base,new])
masses = []
for label in sorted(CATALOG):
    mask = np.array([rows[i]['label']==label for i in train])
    masses.append({'label':label,'new_training_groups':sum(rows[i]['label']==label for i in new),'old_total_weight':float(before[mask].sum()),'new_total_weight_at_alpha_1':float(after[mask].sum()),'weight_ratio':float(after[mask].sum()/before[mask].sum())})
checkpoint = torch.load(root/'adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt',map_location='cpu',weights_only=True)
parent = read_manifest(root/'disease-training.csv')
labels = checkpoint['labels']
val = partition(parent,'val',{r['source'] for r in parent if r['source']!='plantvillage'})
probabilities = np.load(root/'adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.probabilities.npy')[val]
truth = np.array([labels.index(parent[i]['label']) for i in val])
prediction = probabilities.argmax(1)
wrong_crop = np.array([CATALOG[labels[p]]['crop']!=parent[i]['crop'] for p,i in zip(prediction,val)])
allowed = np.array([[CATALOG[label]['crop']==parent[i]['crop'] for label in labels] for i in val])
known_crop = np.where(allowed,probabilities,-np.inf).argmax(1)
result = {'premise_under_review':'Simply adding mixed-source examples and refitting a fixed-encoder head will improve field performance without harming established disease recognition.','studies':studies,'recall_regression_counts':dict(counts.most_common()),'class_weight_census':masses,'saved_teacher_field_validation':{'groups':len(val),'errors':int((prediction!=truth).sum()),'wrong_crop_errors':int(wrong_crop.sum()),'within_crop_disease_errors':int(((prediction!=truth)&~wrong_crop).sum()),'accuracy':float((prediction==truth).mean()),'diagnostic_perfectly_known_crop_accuracy':float((known_crop==truth).mean()),'note':'Crop restriction uses ground-truth crop metadata on development validation. This diagnoses the possible benefit of correct crop context; it is not automatic crop-classifier accuracy or independent field evidence.'},'interpretation':'Weight skew is confirmed by the formula; it does not establish that skew, label noise, or source cues caused the observed losses.'}
output=Path('scratch/cropcare/balance-failure-census.json')
output.write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ['class_weight_census','studies']},indent=2))
print('Classes gaining weight:',[m['label'] for m in masses if m['weight_ratio']>1.01])
