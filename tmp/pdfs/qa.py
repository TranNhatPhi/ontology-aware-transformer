from PIL import Image,ImageOps
from pathlib import Path
import fitz,pypdf,glob
f=glob.glob("output/pdf/PA-OAT*.pdf")[0]
r=pypdf.PdfReader(f)
print(len(r.pages),len(r.outline),Path(f).stat().st_size)
doc=fitz.open(f)
for i,page in enumerate(doc):
    txt=page.get_text()
    if (i>0 and (len(txt)<400 or str(i+1).zfill(2)+'    /    34' not in txt)) or '\ufffd' in txt:print('Inspect footer/text',i+1,repr(txt[-65:]))
    for span in page.get_texttrace():
        for u,g,origin,box in span['chars']:
            if g==0 and u!=32:print('glyph zero',i+1,hex(u),chr(u))
            if box[0]<0 or box[2]>596: print('overflow',i+1)
print('links',sum(len(p.get_links()) for p in doc))
for k in range(3):
    sheet=Image.new('RGB',(4*302,3*428),'#CBD6DF')
    for j in range(12):
        n=k*12+j+1
        if n>34:break
        path=f'tmp/pdfs/page-{n:02d}.png'
        im=Image.open(path).convert('RGB')
        im.thumbnail((296,420))
        sheet.paste(im,((j%4)*302+3,(j//4)*428+4))
    sheet.save(f'tmp/pdfs/sheet{k}.png')
print('ok')
