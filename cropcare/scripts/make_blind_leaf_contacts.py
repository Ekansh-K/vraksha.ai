import json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
root=Path('cropcare/artifacts/leaf-diagnostic/images')
out=Path('scratch/cropcare/blind-leaf-review');out.mkdir(exist_ok=True)
paths=sorted(root.glob('*.jpg'))
for offset in range(0,len(paths),8):
    sheet=Image.new('RGB',(1920,760),'#e6e6e6');draw=ImageDraw.Draw(sheet)
    for j,path in enumerate(paths[offset:offset+8]):
        image=Image.open(path).convert('RGB');image=ImageOps.contain(image,(470,335))
        left=(j%4)*480+(480-image.width)//2;top=(j//4)*380+35+(335-image.height)//2
        sheet.paste(image,(left,top));draw.text(((j%4)*480+10,(j//4)*380+10),path.stem,fill='black')
    sheet.save(out/f'contact-{offset//8+1:02d}.jpg',quality=95)
print('Eight blinded contact sheets; no source labels or predictions included')
