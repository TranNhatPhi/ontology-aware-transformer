from pathlib import Path
import os,sys,math,re,json,hashlib,glob
sys.path.insert(0,os.getcwd())
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape
from paoat.features import encode
from paoat.data import load
for name,f in [('R','segoeui.ttf'),('B','segoeuib.ttf'),('D','calibrib.ttf'),('C','consola.ttf'),('M','cambria.ttc')]:
    fm.registerFont(TTFont(name,'C:/Windows/Fonts/'+f,subfontIndex=int(name=='M')))
fm.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
W,H=A4
L=43; A=W-2*L
navy='#102741'; textc='#1C3449'; gray='#496177'; teal='#006F69'; mint='#DDF3EC'
pale='#F0F5F8'; white='#FFFFFF'; ochre='#99481F'; sand='#FFF0DF'; blue='#285DA1'
linec='#CCDAE2'; aqua='#5CE0C3'
out='output/pdf/PA-OAT_So-tay-tu-du-lieu-den-danh-gia.pdf'
c=canvas.Canvas(out,pagesize=A4,pageCompression=1)
c.setTitle('PA-OAT | Sổ tay từ dữ liệu đến đánh giá')
c.setAuthor('Dự án PA-OAT')
c.setSubject('Hướng dẫn thực hành, kết quả kiểm thử và thiết kế nghiên cứu')
def fill(v): c.setFillColor(colors.HexColor(v))
def rect(x,y,w,h,col,r=0):
    fill(col); c.roundRect(x,H-y-h,w,h,r,stroke=0,fill=1)
def line(x,y,x2,y2,col=linec,w=.8):
    c.setLineWidth(w); c.setStrokeColor(colors.HexColor(col)); c.line(x,H-y,x2,H-y2)
def dot(x,y,r,col):fill(col);c.circle(x,H-y,r,fill=1,stroke=0)
def lab(x,y,s,z=10,f='R',col=navy,anchor='l',maxw=None):
    s=str(s); width=fm.stringWidth(s,f,z)
    if maxw and width>maxw:z*=maxw/width
    fill(col); c.setFont(f,z)
    {'l':c.drawString,'r':c.drawRightString,'m':c.drawCentredString}[anchor](x,H-y,s)
def area(x,y,w,h):return (x,H-y-h,x+w,H-y)
def jump(x,y,w,h,page):c.linkRect('',f'p{page}',area(x,y,w,h),relative=0,thickness=0)
def link(x,y,w,h,url):c.linkURL(url,area(x,y,w,h),relative=0,thickness=0)
def para(s,w,z,f='R',color=textc,lead=1.41):
    s=escape(str(s)).replace('\n','<br/>')
    s=re.sub(r'\*([^*]+)\*',r'<b>\1</b>',s)
    s=re.sub(r'([⊑⊓⊔∃∀⊥∈∉∪∅∧⇒⊨⊭∞ᵀ₀₁₂₃ₖ]+)',r'<font name="M">\1</font>',s)
    t=Paragraph(s,ParagraphStyle('p',fontName=f,fontSize=z,leading=z*lead,textColor=colors.HexColor(color)))
    return t,t.wrap(w,2000)[1]
def block(kind,*args):items.append((kind,args))
def p(s):block('p',s)
def h(s):block('h',s)
def note(t,s,warn=False):block('note',t,s,warn)
def code(s):block('code',s.strip('\n'))
def eq(s):block('eq',s)
def tb(cols,rows,widths):block('tb',[cols]+rows,widths)
def fig(fn,height):block("fig",fn,height)
def bar(labels):
    def render(y):
        n=len(labels);w=(A-13*(n-1))/n
        for i,(a,b) in enumerate(labels):
            x=L+i*(w+13)
            rect(x,y,w,56,mint if i%2==0 else pale,5)
            lab(x+w/2,y+22,a,12,'B',teal if i%2==0 else navy,'m',w-8)
            lab(x+w/2,y+40,b,9.4,'R',gray,'m',w-9)
            if i<n-1:lab(x+w+6.5,y+32,'→',11,'M',teal,'m')
    fig(render,56)
def flow(k,args,y,v):
    if k=='p':
        q,ht=para(args[0],A,11.7*v)
        if draw:q.drawOn(c,L,H-y-ht)
        return ht
    if k=='h':
        if draw:lab(L,y+16*v,args[0],16*v,'D',teal,maxw=A)
        return 20*v
    if k=='note':
        t,s,warn=args
        q,ht=para(s,A-27,10.95*v,lead=1.39)
        if draw:
            rect(L,y,A,ht+38*v,sand if warn else mint,5)
            rect(L,y,3,ht+38*v,ochre if warn else teal)
            lab(L+14,y+17*v,t,11.1*v,'B',ochre if warn else teal,maxw=A-28)
            q.drawOn(c,L+14,H-y-27*v-ht)
        return ht+38*v
    if k=='code':
        lines=args[0].splitlines()
        z=min(10.4*v,(A-26)/max(fm.stringWidth(s,'C',1) for s in lines))
        ht=19+len(lines)*z*1.38
        if draw:
            rect(L,y,A,ht,navy,5)
            for j,s in enumerate(lines):lab(L+13,y+9+z+j*z*1.38,s,z,'C',aqua if s.startswith('#') else white)
        return ht
    if k=='eq':
        if draw:
            rect(L,y,A,42*v,pale,5)
            lab(W/2,y+26*v,args[0],15.4*v,'M',navy,'m',A-26)
        return 42*v
    if k=='tb':
        rows,widths=args; widths=[A*w/sum(widths) for w in widths]
        yy=y
        for j,row in enumerate(rows):
            ps=[para(s,w-16,(10.45 if j else 10.1)*v,'B' if not j or not i else 'R',white if j==0 else (teal if not i else textc),1.34) for i,(s,w) in enumerate(zip(row,widths,strict=True))]
            rh=max(m[1] for m in ps)+13*v
            if draw:
                rect(L,yy,A,rh,navy if not j else (pale if j%2 else '#F9FBFC'))
                x=L
                for (q,ht),w in zip(ps,widths):
                    q.drawOn(c,x+8,H-yy-(rh+ht)/2);x+=w
                line(L,yy+rh,L+A,yy+rh,linec,.45)
            yy+=rh
        return yy-y
    if k=='fig':
        if draw:args[0](y)
        return args[1]
def page(n,sec,title,intro,source='',status='ĐÃ TRIỂN KHAI'):
    global items,meta
    items=[('p',(intro,))];meta=(n,sec,title,source,status)
def finish():
    global draw
    n,sec,title,src,status=meta
    assert c.getPageNumber()==n,(n,c.getPageNumber())
    c.bookmarkPage(f'p{n}');c.addOutlineEntry(f'{n:02d}   {title}',f'p{n}',0)
    lab(L,34,'PA-OAT',12,'B',navy);lab(L+64,34,'/   '+sec.upper(),9.5,'B',teal)
    lab(W-L,34,status,9.2,'B',ochre if status in ['ĐỀ XUẤT','CHƯA TRIỂN KHAI','KẾ HOẠCH'] else gray,'r')
    line(L,47,W-L,47)
    lab(L,87,title,27.5,'D',navy,maxw=A)
    draw=False
    for i in range(29):
        v=1.09-.01*i
        heights=[flow(k,a,0,v) for k,a in items]
        gap=(759-104-sum(heights))/(len(items)-1)
        if gap>=10:break
    assert gap>=4,(n,gap)
    gap=min(gap,21)
    y=104;draw=True
    for j,(k,a) in enumerate(items):
        y+=flow(k,a,y,v)
        if j!=len(items)-1:y+=gap
    print(n,round(y),round(v,2),round(gap,2))
    assert y<774
    line(L,782,W-L,782)
    lab(L,798,src,8.7,'R',gray,maxw=A-2)
    lab(L,820,'MỤC LỤC   /   02',8.8,'B',teal);jump(L,805,85,21,2)
    lab(W/2,820,'SỔ TAY KỸ THUẬT     •     17.12.2026',8.2,'R',gray,'m')
    lab(W-L,820,f'{n:02d}    /    34',9.5,'B',navy,'r')
    c.showPage()
for name in ['front','part1','part2','part3','part4','part5']:
    exec(Path('tmp/pdfs/'+name+'.py').read_text(encoding='utf8'),globals())
c.save()
