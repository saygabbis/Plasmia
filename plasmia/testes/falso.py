"""Motor de mentira pra testar no PC: devolve um PSD ja pronto, com andamento e cancelamento iguais aos do motor."""
import json,os,sys,time
from PIL import Image
from psd_tools import PSDImage
sys.stdout.reconfigure(encoding='utf-8'); A=os.path.dirname(os.path.abspath(__file__))+'/int/'
f=lambda **k:print('@@'+json.dumps(k),flush=True)
f(pronto=True,placa='placa de teste'); passo=float(os.environ.get('PASSO','.1'))
for l in sys.stdin:
    d=json.loads(l); t=time.time(); canc=False
    if os.environ.get('ANOTA'): open(os.environ['ANOTA'],'a').write(json.dumps(d)+'\n')
    if d.get('fn')=='parte':
        f(k=.5,etapa='desenhando a peça'); im=Image.new('RGBA',(d['W'],d['H']))
        if d['guias']: m=Image.open(d['guias'][0][1]).convert('L'); im.paste(Image.new('RGBA',im.size,(200,40,40,255)),(0,0),m)
        else:
            from PIL import ImageDraw; q=ImageDraw.Draw(im); [q.ellipse((x,d['H']*.2,x+60,d['H']*.2+60),fill=(200,40,40,255)) for x in (d['W']*.35,d['W']*.6)]
        im.save(d['saida']+'.png'); f(fim=True,cheio=.1); continue
    if d['semente']==666: os._exit(3)
    if d['semente']==13: f(erro='erro de teste'); continue
    for i in range(30):
        if os.path.exists(d['para']): canc=True; break
        f(k=i/30,etapa='separando corpo e cabeça'); time.sleep(passo)
    if canc: f(cancelado=True); continue
    n='miku_bruxa_922895' if d['semente']==7 else 'gumi_6817750'; p=PSDImage.open(A+n+'.psd'); s=d['saida']; os.makedirs(s,exist_ok=True); o=[]
    L=[(c.name,c.topil().convert('RGBA'),c.left,c.top) for c in reversed(list(p))]; J={}; F=[]
    for nm,im,x,y in L:
        b=nm.split('_mecha')[0]
        if '_mecha' not in nm: F.append((nm,im,x,y)); continue
        if b not in J: J[b]=Image.new('RGBA',p.size); F.append((b,J[b],0,0))
        u=Image.new('RGBA',p.size); u.paste(im,(x,y)); u.alpha_composite(J[b]); J[b].paste(u)
    for i,(nm,im,x,y) in enumerate(F): im.save(f'{s}/{i:03d}.png'); o.append(dict(nome=nm,arq=f'{i:03d}.png',x=x,y=y))
    for i,c in enumerate([]): c.topil().convert('RGBA').save(f'{s}/{i:03d}.png'); o.append(dict(nome=c.name,arq=f'{i:03d}.png',x=c.left,y=c.top))
    r=Image.open(f'{A}{n}/src_img.png').convert('RGBA').resize(p.size); r.save(s+'/original.png')
    json.dump(dict(W=p.width,H=p.height,camadas=o),open(s+'/camadas.json','w'))
    if os.environ.get('DOIS') and d.get('modelo')=='dois':                     # como o motor de verdade: uma pasta por modelo
        import shutil; g=s+'_g'; os.rename(s,g); [shutil.copytree(g,f'{s}/{m}') for m in ('atual','artigo')]; shutil.rmtree(g)
    f(fim=True,segundos=round(time.time()-t),pico_gb=1.0,aviso='')
