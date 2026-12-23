"""Author editable SVG first, then rasterize each file with resvg. Requires tables.py."""
from tables import HERE,ST,D,X,load,np
from html import escape
import sys
LIB=HERE.parents[1]/'work'/'paper'/'lib'

import resvg_py
PATH=HERE/'figures';PATH.mkdir(exist_ok=True)
ink='#142f43'; teal='#00766e'; gold='#cb561c'; dim='#426174'; pale='#d4dfe3'
def blend(a,b,t):
    v=list(zip(bytes.fromhex(a[1:]),bytes.fromhex(b[1:])))
    return '#'+''.join(f'{round(x+(y-x)*min(1,max(0,t))):02x}' for x,y in v)
def start(w,h,title):
    global items
    items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',f'<title>{title}</title>',f'<rect width="{w}" height="{h}" fill="white"/>']
def label(x,y,t,size=20,col=ink,weight=400,pos='start'):
    items.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="{size}" font-weight="{weight}" fill="{col}" text-anchor="{pos}">{escape(str(t))}</text>')
def rect(x,y,w,h,fill,edge='none',sw=0):
    items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{edge}" stroke-width="{sw}"/>')
def line(x,y,x2,y2,col=pale,sw=2):
    items.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}"/>')
def dot(x,y,r,col):
    items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}"/>')
def arrow(x,y,x2):
    line(x,y,x2-8,y,dim,3)
    items.append(f'<path d="M {x2-12} {y-7} l 12 7 -12 7 Z" fill="{dim}"/>')
def render(stem):
    svg=PATH/(stem+'.svg')
    svg.write_text('\n'.join(items+['</svg>'])+'\n',encoding='utf-8')
    (PATH/(stem+'.png')).write_bytes(resvg_py.svg_to_bytes(svg_path=str(svg),zoom=3.5))
def heat(a,x,y,w,limit,txt=False):
    for i,row in enumerate(a):
        for j,v in enumerate(row):
            c=blend('#eef3f6',teal if v>=0 else gold,abs(v)/limit)
            rect(x+j*w,y+i*w,w-1,w-1,c)
            if txt:label(x+j*w+w*.5,y+i*w+w*.68,int(v),20,'white' if abs(v)>5 else ink,600,'middle')
def program():
    start(1170,303,'The calibration summary, written spatial operator and fixed decoder')
    for x,t in [(7,'1   Calibration'),(337,'2   GPT writes weights'),(742,'3   Local CPU decoding')]:
        label(x,26,t,25,ink,700)
    for x,end in [(8,293),(337,699),(742,1162)]:line(x,42,end,42,teal,3)
    a=np.zeros((8,8))
    for i,row in enumerate((D/'cards.txt').read_text().splitlines()[1:9]):
        a[i,:i+1]=np.fromstring(row,sep=' ')
    a=a+a.T-np.diag(a.diagonal())
    w=np.loadtxt(D/'personal.txt')[:3]
    heat(a,9,62,23,16)
    label(204,110,'8 × 8',21,ink,600)
    label(204,141,'Band 1',19,dim)
    label(204,170,'S1',19,dim)
    arrow(277,155,325)
    label(337,80,'3 spatial outputs × 8 inputs',22,ink,500)
    heat(w,338,98,39,9,True)
    label(338,244,'Signed coefficients',20,dim)
    arrow(668,155,724)
    label(742,79,'Whitened trial',21,dim,500)
    label(1162,79,'Class template',21,dim,500,'end')
    for x in [742,992]:
        rect(x,96,170,49,'#dcefed',teal,2)
        label(x+85,128,'Same W',22,teal,700,'middle')
        line(x+85,145,x+85,171,dim,2)
    line(827,171,1077,171,dim,2)
    line(952,171,952,188,dim,2)
    rect(749,188,406,52,'#e9eff3')
    label(952,222,'Correlation by class and band',22,ink,600,'middle')
    for x,t in [(8,'3 trials per class'),(337,'2 groups, 48 numbers'),(742,'Sum scores across 5 bands')]:label(x,289,t,22,teal,600)
    render('program')
def matrix():
    start(580,497,'Recipient by source of the three-row matrices, 12JFPM')
    a=np.genfromtxt(ST/'anchor'/'matrix.csv',delimiter=',',skip_header=1)[:,1:]
    x0=52; y0=65; s=38
    label(242,21,'Source of weights',22,ink,700,'middle')
    label(504,21,'Own gain',20,ink,700,'middle')
    label(504,50,'(points)',18,dim,400,'middle')
    for i in range(10):
        x=x0+s*i;y=y0+s*i
        label(x+s/2,51,i+1,19,dim,500,'middle')
        label(x0-10,y+25,'S'+str(i+1),18,dim,500,'end')
        for j in range(10):
            v=a[i,j]
            c=blend('#eff5f7','#005758',(v-20)/80)
            rect(x0+s*j,y,s-1,s-1,c)
            if i==j:rect(x0+s*j+1,y+1,s-3,s-3,'none','#f4ab4d',3)
            label(x0+s*j+18.5,y+24,f'{v:.0f}',16,'white' if v>65 else ink,600 if i==j else 400,'middle')
        d=a[i,i]-np.delete(a[i],i).mean()
        rect(446,y+12,d*1.42,12,'#98cfca')
        label(570,y+25,f'{d:+.1f}',19,ink,500,'end')
    for i in range(100):rect(52+2*i,467,2.15,15,blend('#eff5f7','#005758',i/99))
    label(44,482,'20',17,dim,400,'end');label(260,482,'100%',17,dim)
    rect(344,465,18,18,'#005758','#f4ab4d',3);label(373,481,'Own weights',19,dim)
    render('matching')
def effects():
    start(620,472,'Matched minus donor balanced accuracy per participant')
    data=load(X/'participants.csv')
    summary=load(X/'summary.csv')
    low=min(float(z['wsp'])-float(z['swap']) for z in data)
    high=max(float(z['wsp'])-float(z['swap']) for z in data)
    print('limits',low,high)
    def xx(v):return 155+(v+30)*4.65
    colors=[teal]*4+['#40599f']*3+[gold]*2
    label(5,25,'Dataset',21,ink,700)
    label(328,25,'Individual differences (points)',20,ink,700,'middle')
    label(614,25,'Mean',20,ink,700,'end')
    for t in [-30,-20,-10,0,10,20,30,40,50]:
        line(xx(t),40,xx(t),396,dim if not t else '#dce5e8',2 if not t else 1.4)
        label(xx(t),418,str(t),18,dim,400,'middle')
    for i,r in enumerate(summary):
        y=58+39*i;col=colors[i]
        if i in [4,7]:line(4,y-20,616,y-20)
        label(5,y+6,r['name'],19,col,600)
        e=sorted(float(z['wsp'])-float(z['swap']) for z in data if z['dataset']==r['dataset'])
        pos=[]
        for v in e:
            x=xx(v)
            assert x>130 and x<555
            yy=next((a for a in [0,-9,9,-14,14,-5,5] if all((x-p)**2+(a-q)**2>75 for p,q in pos)),0)
            pos.append((x,yy))
            dot(x,y+yy,4.7,blend('#ffffff',col,.62))
        z=float(r['delta']);x=xx(z)
        items.append(f'<path d="M{x} {y-9}l8 9 -8 9 -8 -9Z" stroke="white" stroke-width="1.5" fill="{ink}"/>')
        label(614,y+6,f'{z:+.1f}',20,ink,600,'end')
    dot(108,452,5,dim);label(122,459,'Participant',19,dim)
    items.append(f'<path d="M285 443l8 9 -8 9 -8 -9Z" fill="{ink}"/>')
    label(302,459,'Dataset mean',19,dim)
    render('effects')
def factors():
    start(584,357,'Effects of exchanging right singular vectors or singular values')
    t=load(X/'regeneration.csv')
    def xx(v):return 54+(v-35)*6.95
    dot(44,17,7,gold);label(58,24,'Borrow axes',21,ink,500)
    dot(267,17,7,teal);label(282,24,'Borrow gains',21,ink,500)
    label(579,24,'Gap',19,dim,600,'end')
    for k in range(40,101,10):
        x=xx(k)
        line(x,43,x,299,'#d8e0e3',1.4)
        label(x,320,str(k),18,dim,400,'middle')
    for i,r in enumerate(t):
        a=float(r['axes']);b=float(r['gain']);y=55+25.5*i
        label(45,y+6,'S'+r['subject'],19,dim,400,'end')
        line(xx(a),y,xx(b),y,'#9db6bc',3.2)
        dot(xx(a),y,6.4,gold);dot(xx(b),y,6.4,teal)
        label(580,y+6,f'{b-a:+.1f}',18,ink,500,'end')
    label(294,351,'Accuracy (%)',20,ink,500,'middle')
    render('factors')
if __name__=='__main__':
    program(); matrix(); effects();factors()
