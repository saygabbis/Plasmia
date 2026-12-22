# em que etapa cada camada ganhou migalhas. uso: etapas.py NOME CAMADA
import sys; sys.path[:0]=['.','dev']; import bancada as B, numpy as np, shutil; from PIL import Image; A=B.A
n,q=sys.argv[1:]; sd,psd=B.crua(n); g=sd+'_e.psd'; [shutil.copy(psd+e,g+e) for e in ('','.json')]; fg=np.array(Image.open(sd+'/_fg.png'))>127; A.personagem=lambda S:fg
def conta(cams,t):
    for c in cams:
        if c['nome'].startswith(q): l,k=A.ni.label(c['im'][...,3]>60,A.E8); print(t,c['nome'],k,int((c['im'][...,3]>60).sum()))
for f in ('inventado','preenche','ordena','corrige','devolve','migalhas','lados'):
    def w(o,f):
        def r(*a,**k):
            x=o(*a,**k); conta(x if isinstance(x,list) else next(y for y in a if isinstance(y,list)),f); return x
        return r
    setattr(A,f,w(getattr(A,f),f))
A.monta(sd,g,mechas=1,log=lambda *a:0)
