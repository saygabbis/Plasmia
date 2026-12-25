"""Ajudante de mentira: mesmas perguntas e respostas do ia.py, sem placa. O preenchimento usa a cor vizinha."""
import json,sys,time,os
import numpy as np
from PIL import Image
from scipy import ndimage as ni
sys.stdout.reconfigure(encoding='utf-8')
f=lambda **k:print('@@'+json.dumps(k),flush=True)
def disco(p,x,y,r):
    W,H=Image.open(p).size; Y,X=np.mgrid[:H,:W]; return (X-x)**2+(Y-y)**2<r*r
grava=lambda m,p:Image.fromarray((m*255).astype(np.uint8)).save(p)
f(pronto=True)
for l in sys.stdin:
    d=json.loads(l); fn=d['fn']; time.sleep(float(os.environ.get('LENTO','.05')))
    if fn=='contorno':
        m=0
        for (x,y),k in zip(d['pts'],d['labs']):
            if k: m=m|disco(d['img'],x,y,40)
        grava(m,d['sai']); f(fim=True,m=d['sai'])
    elif fn=='acha':
        W,H=Image.open(d['img']).size
        if d['texto'] in('asa','arm'): r=[]
        elif d['texto']=='foot': r=[(W*.5,H*.9)]
        elif d['texto'] in('hand','leg'): r=[]
        else: r=[(W*.45,H*.2),(W*.6,H*.25)]
        o=[]
        for i,(x,y) in enumerate(r): grava(disco(d['img'],x,y,30),d['sai']+f'{i}.png'); o.append(dict(nota=.9,m=d['sai']+f'{i}.png'))
        f(fim=True,en='x',sam3=False,r=o)
    elif fn=='encosta': Image.open(d['area']).save(d['sai']); f(fim=True,m=d['sai'])
    elif fn=='entende': f(fim=True,r=[dict(acao='tirar',texto=d['texto'])] if 'zzz' in d['texto'] else [])
    elif fn=='mechas': f(fim=True,m='')
    elif fn=='etiquetas': f(fim=True,t={'goggles':.9,'ahoge':.8,'orange jacket':.9,'jacket':.8,'boots':.8,'skirt':.7})
    elif fn in('completa','refaz'):
        im=np.array(Image.open(d['camada'])); a=np.array(Image.open(d['area']))>127; s=im[...,3]>250; iy,ix=ni.distance_transform_edt(~s,return_distances=False,return_indices=True); z=a if fn=='refaz' else a&~s; im[z]=im[iy,ix][z]; Image.fromarray(im).save(d['sai']); f(fim=True)
    elif fn=='pinta': Image.open(d['img']).save(d['sai']); f(fim=True)
    else: f(erro='nao sei')
