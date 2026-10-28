"""Count replay coverage and queue training-only label/source reviews, without changing labels."""
import csv,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
from cropcare.data import manifest_digest,read_manifest
from cropcare.external import file_sha256
from cropcare.models import descriptor_features
from cropcare.representation import training_groups

root=Path('cropcare/artifacts');out=root/'retention-pilot'
campaign=json.loads((out/'campaign.json').read_text());identity=campaign['identity']
parent=read_manifest(root/'disease-training.csv');rows=read_manifest(root/'tomato-training.csv')
assert rows[:len(parent)]==parent and manifest_digest(root/'tomato-training.csv')==identity['manifest']
assert manifest_digest(root/'disease-training.csv')==identity['parent']
teacher=root/'adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt'
assert file_sha256(teacher)==identity['teacher_sha256']
c=torch.load(teacher,map_location='cpu',weights_only=True);labels=c['labels']
base=training_groups(parent,labels,500);pilot=training_groups(parent,labels,100)
assert set(pilot)<=set(base)
coverage=[]
for label in labels:
 for source in sorted({parent[i]['source'] for i in base if parent[i]['label']==label}):
  original=[i for i in base if parent[i]['label']==label and parent[i]['source']==source]
  actual=[i for i in pilot if parent[i]['label']==label and parent[i]['source']==source]
  coverage.append({'label':label,'source':source,'teacher_training_groups':len(original),'pilot_replay_groups':len(actual),'replay_fraction':len(actual)/len(original)})
(out/'replay-coverage.json').write_text(json.dumps({'teacher_groups':len(base),'pilot_groups':len(pilot),'fraction':len(pilot)/len(base),'classes':coverage,'interpretation':'A small replay pilot changes training-image diversity as well as the optimization objective. Weak-class losses do not isolate the effect of the additional dataset or teacher regularizer.'},indent=2))
features=root/'balance-pilot/adapted/fixed-features-03546b691515a380.npy'
assert file_sha256(features)==identity['features_sha256']
extra=[i for i in range(len(parent),len(rows)) if rows[i]['split']=='train']
# One training representative per duplicate group, including all development sources.
indices=[];seen=set()
for i in list(base)+extra:
 if rows[i]['source']=='plantvillage' or rows[i]['group'] in seen:continue
 assert rows[i]['split']=='train'
 seen.add(rows[i]['group']);indices.append(i)
raw=np.load(features,mmap_mode='r');assert np.isfinite(raw[indices]).all()
torch.set_num_threads(4)
x=descriptor_features(torch.from_numpy(np.array(raw[indices])),c['descriptor'])
with torch.no_grad():p=(x@c['state_dict']['head.weight'].T+c['state_dict']['head.bias']).softmax(1).numpy()
records=[]
for j,i in enumerate(indices):
 label=labels.index(rows[i]['label']);pred=int(p[j].argmax())
 if pred!=label:
  records.append({'group':rows[i]['group'],'path':rows[i]['path'],'source':rows[i]['source'],'publisher_label':rows[i]['label'],'teacher_prediction':labels[pred],'teacher_score':float(p[j,pred]),'label_loss':float(-np.log(max(float(p[j,label]),1e-12))),'previously_in_teacher_training':bool(i<len(parent)),'in_pilot_replay':i in set(pilot),'label_correctness':'unverified','action':'Review label and capture provenance; no automatic relabeling or exclusion'})
records.sort(key=lambda r:-r['label_loss'])
fields=list(records[0]) if records else ['group','path']
with (out/'training-review.csv').open('w',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
selected=[];counts=Counter()
for record in records:
 key=(record['source'],record['publisher_label'])
 if counts[key]>=3:continue
 counts[key]+=1;selected.append(record)
 if len(selected)==24:break
contact=Image.new('RGB',(4*300,6*240),'white');draw=ImageDraw.Draw(contact)
for j,r in enumerate(selected):
 assert all(rows[i]['split']=='train' for i in indices)
 with Image.open(r['path']) as image:
  thumb=ImageOps.exif_transpose(image).convert('RGB');thumb.thumbnail((290,180))
  x0=(j%4)*300;y0=(j//4)*240;contact.paste(thumb,(x0,y0))
  draw.text((x0,y0+182),f"{j}: {r['source']}",fill='black')
  draw.text((x0,y0+198),'Label: '+r['publisher_label'].split('___')[-1][:38],fill='black')
  draw.text((x0,y0+214),'Teacher: '+r['teacher_prediction'].split('___')[-1][:35],fill='black')
contact.save(out/'training-review.png')
(out/'training-review.json').write_text(json.dumps({'field_training_groups_scored':len(indices),'flagged_groups':len(records),'selected_contact_cases':selected,'meaning':'Teacher disagreement is a review cue, not proof of label noise. New-source rows were not seen by this teacher. Scores are not calibrated diagnosis probabilities. Training-only inputs, no labels or partitions changed.'},indent=2))
print('Replay coverage',len(pilot),len(base),len(pilot)/len(base));print('Training-only review groups',len(indices),'flagged',len(records))
for c0 in coverage:
 if c0['source']!='plantvillage' and c0['label'] in ['Tomato___Bacterial_spot','Potato___Late_blight','Tomato___Leaf_Mold']:print(c0)
