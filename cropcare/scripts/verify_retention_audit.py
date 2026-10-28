"""Verify completed diagnostic snapshots without opening protected photographs."""
import json
from pathlib import Path
import numpy as np
import torch
from cropcare.data import manifest_digest,read_manifest
from cropcare.external import file_sha256
from cropcare.retention_audit import verify_prediction_cache
from cropcare.training import partition

root=Path('cropcare/artifacts/retention-pilot');out=root/'checkpoint-audit'
status=json.loads((out/'progress.json').read_text())
if status['stage']!='complete':
 print('Audit still active:',status);raise SystemExit(0)
report=json.loads((out/'audit.json').read_text());campaign=json.loads((root/'campaign.json').read_text())
identity=campaign['identity'];manifest=Path('cropcare/artifacts/tomato-training.csv');parent=Path('cropcare/artifacts/disease-training.csv')
assert manifest_digest(manifest)==identity['manifest'] and manifest_digest(parent)==identity['parent']
for name,digest in identity['protected'].items():assert manifest_digest(manifest.parent/name)==digest
teacher=Path('cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt')
assert file_sha256(teacher)==identity['teacher_sha256']
original=torch.load(teacher,map_location='cpu',weights_only=True)
rows=read_manifest(manifest);val=partition(rows,'val',{r['source'] for r in rows});labels=original['labels']
for name,run in campaign['runs'].items():
 selected=torch.load(run['bundle'],map_location='cpu',weights_only=True)
 assert selected['training']['best_epoch']==0
 assert all(torch.equal(v,original['state_dict'][k]) for k,v in selected['state_dict'].items())
 verify_prediction_cache(Path(run['bundle']).with_suffix('.probabilities.npy'),rows,val,labels)
 latest=verify_prediction_cache(out/f'{name}-latest.probabilities.npy',rows,val,labels)
 recorded=report['runs'][name]
 assert recorded['selected_is_original_teacher'] and recorded['selected_export']['pass']
 assert recorded['selected_vs_teacher']['old_field']['accuracy']['accuracy_change']==0
 assert recorded['selected_vs_teacher']['old_field']['macro_f1']['change']==0
 for cohort in ['old_field','old_diseased','new_collection','plantvillage']:
  assert np.isclose(recorded['latest_cohorts'][cohort]['accuracy'],recorded['history'][-1]['cohorts'][cohort]['accuracy'])
  assert np.isclose(recorded['latest_cohorts'][cohort]['macro_f1'],recorded['history'][-1]['cohorts'][cohort]['macro_f1'])
 assert not recorded['latest_checks']['pass']
 print(name,'selected teacher; final snapshot rejected; prediction and history parity verified')
assert report['verified_unchanged_inputs'] and not report['external_evaluated'] and not report['candidate_promoted']
assert json.loads((out/'fresh-export-verification.json').read_text())['pass']
result={'selected_models_are_original_teacher':True,'latest_snapshots_match_recorded_histories':True,'predictions_isolated_to_validation':True,'teacher_and_protected_cohorts_unchanged':True,'fresh_real_image_export_pass':True,'all_final_updates_rejected':True}
(out/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
