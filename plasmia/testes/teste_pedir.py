"""Marcas que guiam o recorte, balaozinho, lapis e expandir antes, com o motor e a IA de mentira."""
import sys,os,time,io,json,tempfile
A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A+'/..'); import numpy as np
from PIL import Image; import servidor as S, edita as Ed; from fastapi import FastAPI; from fastapi.testclient import TestClient
T=tempfile.mkdtemp(); mg=S.Plasmia(T+'/abas',[sys.executable,A+'/falso.py'],env=dict(os.environ,PASSO='.01',DOIS='1',ANOTA=T+'/an'),ajuda=[sys.executable,A+'/falso_ia.py']); app=FastAPI()
async def quem(q): return True
app.include_router(S.rotas(mg,quem)); c=TestClient(app); c.headers['x-plasmia']='1'; ok=0
def t(n,v,d=''):
    global ok; print('OK ' if v else 'FALHOU',n,'' if v else d); ok+=bool(v); assert v,n
E=lambda i,**d:c.post(f'/plasmia/aba/{i}/editar',json=d); G=lambda i:c.get(f'/plasmia/aba/{i}').json()
def ia(i,**d):
    r=c.post(f'/plasmia/aba/{i}/ia',json=d)
    if r.status_code!=200: return dict(recado=dict(ruim=True,t=r.json()['detail']))
    z=time.time()
    while time.time()-z<50:
        m=G(i)
        if not m.get('tarefa'): return m
        time.sleep(.05)
    raise SystemExit('demorou')
def corta(i,**k):
    r=c.post(f'/plasmia/aba/{i}/recortar',json=dict(ajustes=k)); assert r.status_code==200,r.text; z=time.time()
    while time.time()-z<50:
        m=G(i)
        if m['sit'] in('pronta','erro'): return m
        time.sleep(.05)
    raise SystemExit('demorou')
an=lambda:[json.loads(l) for l in open(T+'/an')]; N=lambda m:[x['nome'] for x in m['versao']['camadas']]
f=Image.open(A+'/int/gumi_6817750/src_img.png').convert('RGB'); b=io.BytesIO(); f.save(b,'PNG'); nova=lambda:c.post('/plasmia/enviar',params=dict(nome='G.png'),content=b.getvalue()).json()['id']
# ---- partes puras
q=np.zeros((200,200,4),np.uint8); q[20:180,40:160]=(230,180,160,255); q[20:180,97:100,:3]=20; e=Ed.costura_meio(q); t('corte segue a linha',abs(e[100].sum()-58)<4,e[100].sum())
q[:]=0; q[20:180,30:80]=255; q[30:170,110:170]=255; e=Ed.costura_meio(q); t('pedacos soltos',e[:,:90].sum()==160*50 and not e[:,100:].any())
q[:]=0; q[10:190,30:170]=(200,150,150,255); q[80:190,95:112]=0; e=Ed.costura_meio(q); t('corte pelo vao',e[150,:95].any() and not e[150,112:].any() and e[150,30:95].all())
m=Ed.riscado(Ed.tracos_bons([dict(r=.01,p=[[.2,.2],[.6,.2],[.6,.6],[.2,.6]],f=1),dict(r=.05,p=[[.4,.4]],n=1)]),400,400); t('lapis enche e apaga',m[100,100] and not m[160,160] and not m[380,380])
# ---- marcas guiam o recorte
i=nova(); W,H=f.size; tr=lambda x,y,w,h:[dict(r=.004,f=1,p=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]])]
ms=[dict(cor='#ff3d6e',nome='perna esquerda',pts=[],tr=tr(.3,.7,.18,.15)),dict(cor='#2fb4ff',nome='perna direita',pts=[],tr=tr(.52,.7,.2,.15)),dict(cor='#ffd23d',nome='saia',pts=[[.5,.6,1]])]
t('marca com desenho guardada',E(i,op='marcas',marcas=ms).status_code==200 and len(G(i)['marcas'][0]['tr'])==1); t('traco torto recusado',E(i,op='marcas',marcas=[dict(cor='#ff3d6e',nome='x',pts=[],tr=[dict(p=3)])]).status_code==400)
m=corta(i,texto='quero a orelha separada e também o cachorro',modelo='atual'); d=[x for x in an() if x.get('fn')!='parte'][-1]; g=[x[0] for x in d['guias']]; print('  ',g,N(m),m['msg'])
t('o modelo recebe as marcas e o texto',g.count('legwear')==2 and 'bottomwear' in g and 'ears' in g and d['forca']==2); t('cada marca com seu nome',{'perna esquerda','perna direita','saia'}<=set(N(m))); a=mg.abas[i]
t('nada sobra na pasta',not [x for x in os.listdir(a.dir) if x.startswith('tmp_')])
m=corta(i,modelo='dois'); par=mg.abas.get(a.m.get('par')); t('modelo do artigo tambem ganha os nomes',par is not None and {'perna esquerda','perna direita','saia'}<={x['nome'] for x in par.v['camadas']},par and [x['nome'] for x in par.v['camadas']])
sa=next(x for x in m['versao']['camadas'] if x['nome']=='saia'); z=np.zeros((a.v['H'],a.v['W']),bool); z[sa['y']:sa['y']+sa['h'],sa['x']:sa['x']+sa['w']]=1; cs0=[dict(x) for x in a.v['camadas']]; rep=a.camada(a.cheia(sa),'roupa de cima repetida'); r,_=a.aplica(None,cs0+[rep],[('saia','bottomwear',z)]); t('peca repetida sai e as outras ficam',{x['id'] for x in r}=={x['id'] for x in cs0},[x['nome'] for x in r])
zz=np.zeros_like(z); base=[dict(x,nome='roupa de baixo') if x['nome']=='saia' else x for x in a.v['camadas']]; r,av=a.aplica(None,base,[('quadril','bottomwear',zz),('gravata','neckwear',zz)]); t('nome escrito sem lugar vai pra peca do modelo',[x['id'] for x in r if x['nome']=='quadril']==[sa['id']] and len(r)==len(base) and len(av)==1 and 'gravata' in av[0],av)
g0=a.achado; a.m['ajustes']['texto']='quadril, perna esquerda'
def finge(ia,arq,p,busca,W,H): u=np.zeros((H,W),bool); u[300:600 if p=='quadril' else 590,100:200]=1; return u
mk=a.m['marcas']; a.m['marcas']=[]; a.achado=finge; r,av=a.instrucoes(1); a.achado=g0; a.m['marcas']=mk; t('resto de sobreposicao nao vira peca',[(x[0],bool(x[2].any())) for x in r]==[('quadril',False),('perna esquerda',True)],r)
E(i,op='marcas',marcas=[]); m=corta(i,modelo='atual'); t('sem marca nao guia',an()[-1]['guias']==[] and m['versao']['acao']=='recortar')
# ---- balaozinho
cs=m['versao']['camadas']; ref=lambda:np.array(a.monta(a.v['camadas'])).astype(int); R0=ref(); g=max((x for x in cs if 'cabelo' not in x['nome']),key=lambda x:x['w']*x['h']); n=len(cs)
m=ia(i,op='pedir',texto='ficou junto esquerda e direita, faz de novo',ids=[g['id']]); t('separa os lados',len(m['versao']['camadas'])==n+1 and not m['recado']['ruim'],m['recado']); t('sem mudar o desenho',(np.abs(ref()-R0).max(2)>40).sum()<60); print('  ',m['recado']['t']); E(i,op='desfazer')
m=ia(i,op='pedir',texto='faltou a orelha esquerda',ids=[]); d=an()[-1]; t('peca que faltou vem do modelo',d['fn']=='parte' and d['peca']=='ears' and 'orelha esquerda' in N(m) and d['caixa'],m['recado']); print('  ',m['recado']['t']); E(i,op='desfazer')
x0,y0=(g['x']+g['w']*.4)/a.v['W'],(g['y']+g['h']*.4)/a.v['H']; z=tr(x0,y0,.06,.05); v0=(a.cheia(g)[...,3]>60).sum()
m=ia(i,op='pedir',texto='tira esse excesso',ids=[g['id']],tr=z,completar=False); g2=next(x for x in m['versao']['camadas'] if x['id']==g['id']); t('tira o excesso desenhado',(a.cheia(g2)[...,3]>60).sum()<v0-200,m['recado']); E(i,op='desfazer')
m=ia(i,op='pedir',acao='tirar',texto='',ids=[],tr=z); t('botao tirar sem escrever',not m['recado']['ruim'] and m['versao']['acao'].startswith('tirar'),m['recado']); E(i,op='desfazer')
x1=(g['x']+g['w'])/a.v['W']; z2=tr(x1-.03,y0,.08,.05); m=ia(i,op='pedir',acao='completar',texto='continua a manga',ids=[g['id']],tr=z2); g2=next(x for x in m['versao']['camadas'] if x['id']==g['id']); t('gera na forma desenhada',g2['x']+g2['w']>g['x']+g['w']+5,m['recado']); E(i,op='desfazer')
m=ia(i,op='pedir',texto='essa parte é o quadril',ids=[g['id']],tr=z); t('area vira camada com nome',m['versao']['camadas'][[k for k,y in enumerate(cs) if y['id']==g['id']][0]]['nome']=='quadril',m['recado']); t('igual depois',(np.abs(ref()-R0).max(2)>40).sum()<60); E(i,op='desfazer')
m=ia(i,op='pedir',texto='zzz blub',ids=[g['id']],tr=z); t('frase dificil vai pro leitor de texto ou refaz',not m['recado']['ruim']); E(i,op='desfazer')
m=ia(i,op='pedir',texto='oi tudo bem',ids=[]); t('nao entendeu avisa',m['recado']['ruim'] and 'não entendi' in m['recado']['t']); m=ia(i,op='pedir',texto='tira o excesso',ids=[g['id']]); t('tirar sem area ensina',m['recado']['ruim'] and 'lápis' in m['recado']['t'])
# ---- expandir antes e depois
j=nova(); E(j,op='marcas',marcas=[dict(cor='#ff3d6e',nome='saia',pts=[[.5,.5,1]])]); m=ia(j,op='expandir',b=50); t('expande antes de recortar',m['versao'] is None and m['tam']==[W,H+H//2] and abs(m['marcas'][0]['pts'][0][1]-1/3)<.01,m['recado'])
t('desfaz a expansao',m['desfaz']=='expandir' and E(j,op='desfazer').json()['tam']==[W,H] and G(j)['marcas'][0]['pts'][0][1]==.5); m=ia(j,op='expandir',d=50); corta(j,modelo='atual'); t('recorta a expandida',Image.open(an()[-1]['img']).size==(W+W//2,H))
W1=G(j)['versao']['W']; m=ia(j,op='expandir',e=20); corta(j,modelo='atual'); t('expandir depois tambem vale pro proximo recorte',Image.open(an()[-1]['img']).width==W1+int(.2*W1)); pr=c.get(f'/plasmia/baixar/{j}/plasmia').content; k=c.post('/plasmia/enviar',params=dict(nome='v.plasmia'),content=pr).json(); t('projeto guarda a expandida',k['versao'].get('entrada')==G(j)['versao']['entrada'])
aj=S.ajusta(dict(forca=9,prof=1000,texto='x'*2000)); t('ajustes novos limitados',aj['forca']==3 and aj['prof']==960 and len(aj['texto'])==1000)
print(ok,'OK'); mg.fim=True
