"""Fases 2 a 5 com o motor e a IA de mentira."""
import sys,os,time,io,json,tempfile
A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A+'/..'); import numpy as np
from PIL import Image; import servidor as S; from fastapi import FastAPI; from fastapi.testclient import TestClient
T=tempfile.mkdtemp(); mg=S.Plasmia(T+'/abas',[sys.executable,A+'/falso.py'],env=dict(os.environ,PASSO='.01'),ajuda=[sys.executable,A+'/falso_ia.py'],guarda=T+'/drive'); app=FastAPI()
async def quem(q): return True
app.include_router(S.rotas(mg,quem)); c=TestClient(app); c.headers['x-plasmia']='1'; ok=0
def t(n,v):
    global ok; print('OK ' if v else 'FALHOU',n); ok+=bool(v); assert v,n
E=lambda i,**d:c.post(f'/plasmia/aba/{i}/editar',json=d); G=lambda i:c.get(f'/plasmia/aba/{i}').json()
def ia(i,**d):
    r=c.post(f'/plasmia/aba/{i}/ia',json=d)
    if r.status_code!=200: return r.json()
    z=time.time()
    while time.time()-z<60:
        m=c.get('/plasmia/estado').json(); x=next(a for a in m['abas'] if a['id']==i)
        if not x['tarefa']: return dict(G(i),recado=x['recado'])
        time.sleep(.05)
    raise SystemExit('demorou')
def espera(i):
    z=time.time()
    while time.time()-z<120:
        m=G(i)
        if m['sit'] in('pronta','erro'): return m
        time.sleep(.05)
    raise SystemExit('demorou')
b=io.BytesIO(); Image.open(A+'/int/gumi_6817750/src_img.png').convert('RGB').save(b,'PNG'); i=c.post('/plasmia/enviar',params=dict(nome='G.png'),content=b.getvalue()).json()['id']
ms=[dict(cor='#ff3d6e',nome='broche',pts=[[.5,.5,1],[.9,.9,0]])]; t('marcas antes do recorte',E(i,op='marcas',marcas=ms).status_code==200)
R=lambda **k:(c.post(f'/plasmia/aba/{i}/recortar',json=dict(ajustes=k)),espera(i))[1]
m=R(rascunho=True); t('rascunho',m['versao']['acao']=='rascunho'); a=mg.abas[i]
m=R(rascunho=False,completar=True,conferir=True,nomes=True,mechas=1); N=[x['nome'] for x in m['versao']['camadas']]; print(N,m['msg']); t('marca vira camada sozinha','broche' in N); t('nomes finos',any('óculos na cabeça' in n or 'jaqueta' in n or 'bota' in n for n in N)); t('membro conferido',any('conferir' in n for n in N) or 'não tinha' in m['msg']); t('completou',m['versao']['acao']=='completar por baixo'); t('nomes sem repetir',len(set(N))==len(N))
n=len(N); m=ia(i,op='achar',texto='flor'); t('achar cria camadas',len(m['versao']['camadas'])==n+2 and not m['recado']['ruim']); m=ia(i,op='achar',texto='asa'); t('nao achou avisa',m['recado']['ruim'] and len(m['versao']['camadas'])==n+2)
W,H=m['versao']['W'],m['versao']['H']; m=ia(i,op='contorno',nome='recorte à mão',laco=[[W*.3,H*.3],[W*.4,H*.3],[W*.4,H*.4],[W*.3,H*.4]]); t('contorno',any(x['nome']=='recorte à mão' for x in m['versao']['camadas']))
cs=m['versao']['camadas']; g=max(cs[3:],key=lambda x:x['w']*x['h']); m=ia(i,op='completar',ids=[g['id']],atras=cs[0]['id']); t('completar atras de',m['versao']['camadas'][1]['id']==g['id'])
m=ia(i,op='refazer_parte',id=g['id'],texto='mais liso'); t('refazer parte',not m['recado']['ruim'] and m['versao']['acao'].startswith('refazer'))
E(i,op='desfazer')   # com versao desfeita pela frente
m=ia(i,op='expandir',e=0,d=10,c=0,b=20); t('expandir',m['versao']['W']==W+int(.1*W) and m['versao']['H']==H+int(.2*H)); print('  ',m['recado'])
t('erro guardado',E(i,op='erro',ids=[g['id']],motivo='não é isso',nome='capa').status_code==200 and a.m['erros'][-1]['certo']=='capa')
c.post(f'/plasmia/aba/{i}/ia',json=dict(op='achar',texto='flor')); t('bloqueia edicao durante a tarefa',E(i,op='renomear',id=g['id'],nome='x').status_code==400); 
while G(i)['tarefa'] if 'tarefa' in G(i) else a.m['tarefa']: time.sleep(.05)
t('desfaz tudo',all(E(i,op='desfazer').status_code==200 for _ in range(3))); mg.copia({}); t('copia de exemplos',os.path.exists(f'{T}/drive/{i}/aba.json') and len(os.listdir(f'{T}/drive/{i}/img'))>10)
print(ok,'OK'); mg.fim=True
