"""Summarize completed development controls without evaluating protected cohorts."""
import json
from pathlib import Path
import numpy as np
import torch
from cropcare.balancing import additive_weights, selection_checks
from cropcare.data import manifest_digest, read_manifest
from cropcare.external import file_sha256, paired_accuracy_change
from cropcare.training import partition

root=Path('cropcare/artifacts')
rows=read_manifest(root/'tomato-training.csv')
parent=read_manifest(root/'disease-training.csv')
assert rows[:len(parent)]==parent
original=json.loads((root/'adaptation-pilot/followup-summary.json').read_text())
teacher=root/'adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt'
assert file_sha256(teacher)==original['selected_bundle_sha256']
for path,digest in original['protected_cohort_digests'].items():assert manifest_digest(path)==digest
studies={}
for name in ['pretrained','adapted']:
 r=json.loads((root/'class-mass-pilot'/name/'balance-study.json').read_text())
 base=np.array(r['protocol']['base_indices']);extra=np.array(r['protocol']['additional_indices'])
 labels=[rows[i]['label'] for i in np.concatenate([base,extra])]
 initial=additive_weights(rows,base,extra,0,'class_mass')
 for alpha in r['protocol']['alphas']:
  weights=additive_weights(rows,base,extra,alpha,'class_mass')
  for label in set(labels):
   mask=np.array([l==label for l in labels]);assert np.allclose(weights[mask].sum(),initial[mask].sum())
 studies[name]={'class_totals_preserved':True,'selected_alpha':r['selected_alpha'],'all_nonzero_rejected':all(not c['eligible'] for c in r['candidates'])}
reports={};values={}
for name in ['head-old-only','head-ce','head-kd']:
 d=root/'retention-pilot'/name
 progress=json.loads((d/'progress.json').read_text());assert progress['stage']=='complete'
 bundle=Path(progress['bundle']);c=torch.load(bundle,map_location='cpu',weights_only=True)
 val=partition(rows,'val',{r['source'] for r in rows})
 p=np.load(bundle.with_suffix('.probabilities.npy'));assert np.isfinite(p[val]).all()
 assert np.isnan(p[[i for i,r in enumerate(rows) if r['split']!='val']]).all()
 verification=json.loads((d/'export-verification.json').read_text());assert verification['pass']
 chosen=c['training']['selected'];cohorts=chosen['cohorts']
 assert chosen['parent_checks']==selection_checks(cohorts,c['training']['history'][0]['cohorts'])
 reports[name]={'bundle':str(bundle),'sha256':file_sha256(bundle),'run':c['training']['run'],'best_epoch':c['training']['best_epoch'],'initial_parity':c['training']['initial_prediction_parity'],'cohorts':cohorts,'parent_checks':chosen['parent_checks'],'export':verification}
 values[name]=p
labels=c['labels'];truth=np.array([labels.index(r['label']) for r in rows])
oldval=partition(rows,'val',{r['source'] for r in rows if r['source']!='plantvillage'})
oldval=oldval[oldval<len(parent)]
newval=val[val>=len(parent)]
comparisons={}
for name in ['head-ce','head-kd']:
 comparisons[name]={}
 for key,indices in [('old_field',oldval),('new_collection',newval)]:
  change=paired_accuracy_change(values['head-old-only'][indices].argmax(1)==truth[indices],values[name][indices].argmax(1)==truth[indices])
  change['note']='Conditional on these development photographs and selected epochs; not independent test evidence'
  comparisons[name][key]=change
result={'class_mass':studies,'heads':reports,'paired_vs_old_only':comparisons,'parent_and_protected_unchanged':True,'external_evaluated':False,'candidate_promoted':False,'interpretation':'Retained-head trials preserve original validation; the new-collection gain is only one photograph out of 93. These results do not establish a useful gain from new data or teacher agreement.'}
(root/'retention-pilot/head-comparison.json').write_text(json.dumps(result,indent=2))
for name,r in reports.items():print(name,r['best_epoch'],r['cohorts']['old_field']['macro_f1'],r['cohorts']['new_collection']['accuracy'])
print('Parent and protected cohorts unchanged; class totals preserved; exported predictions verified')
