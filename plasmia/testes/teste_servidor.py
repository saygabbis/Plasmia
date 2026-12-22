import sys,os,time,io,shutil,json,zipfile
A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A+'/..'); import numpy as np
from PIL import Image; import servidor as S, tempfile; from fastapi import FastAPI; from fastapi.testclient import TestClient
T=tempfile.mkdtemp(); mg=S.Plasmia(T+'/abas',[sys.executable,A+'/falso.py'],env=dict(os.environ,PASSO='.04')); app=FastAPI(); logado=[True]
async def quem(q): return logado[0]
app.include_router(S.rotas(mg,quem)); c=TestClient(app); c.headers['x-plasmia']='1'; ok=0
def t(n,v):
    global ok; print('OK ' if v else 'FALHOU',n); ok+=bool(v); assert v,n
E=lambda i,**d:c.post(f'/plasmia/aba/{i}/editar',json=d)
def espera(i,s=('pronta',),lim=20):
    z=time.time()
    while time.time()-z<lim:
        m=c.get(f'/plasmia/aba/{i}').json()
        if m['sit'] in s: return m
        time.sleep(.05)
    raise SystemExit(f'demorou: {m["sit"]}')
png=lambda im:(lambda b:(im.save(b,'PNG'),b.getvalue())[1])(io.BytesIO())
foto=png(Image.open(A+'/int/gumi_6817750/src_img.png').convert('RGB')); env=lambda n,b=foto:c.post('/plasmia/enviar',params=dict(nome=n),content=b)
logado[0]=False; t('sem login nao entra',c.get('/plasmia/estado').status_code==401 and env('x.png').status_code==401); logado[0]=True
t('sem cabecalho nao muda',c.post('/plasmia/enviar',content=foto,headers={'x-plasmia':''}).status_code==403)
t('lixo recusado',env('x.png',b'oi').status_code==400 and env('x.plasmia',b'oi').status_code==400)
a,b,d=(env(n).json()['id'] for n in('Gumi.png','B.png','D.png'))
r=lambda i,**k:c.post(f'/plasmia/aba/{i}/recortar',json=dict(ajustes=k)); r(a,mechas=1); time.sleep(.3); r(b,semente=7); r(d)
t('fila na ordem',mg.estado()['fila']==[b,d]); c.post(f'/plasmia/aba/{d}/primeiro'); t('passa na frente',mg.estado()['fila']==[d,b])
t('nao entra duas vezes',r(b).status_code==400); c.post(f'/plasmia/aba/{b}/cancelar'); t('cancela na fila',c.get(f'/plasmia/aba/{b}').json()['sit']=='cancelada')
m=espera(a); cs=m['versao']['camadas']; t(f'recorte ({len(cs)} camadas)',len(cs)>10); espera(d,('recortando',))
aba=mg.abas[a]; ref=np.array(aba.monta(aba.v['camadas'])).astype(int); dif=lambda:np.abs(np.array(aba.monta(aba.v['camadas'])).astype(int)-ref).max(2)
ids=[x['id'] for x in cs]; t('ordem',E(a,op='ordem',ids=ids[::-1]).status_code==200 and [x['id'] for x in aba.v['camadas']]==ids[::-1]); t('ordem errada recusada',E(a,op='ordem',ids=ids[1:]).status_code==400)
E(a,op='desfazer'); t('desfazer',[x['id'] for x in aba.v['camadas']]==ids); E(a,op='refazer'); t('refazer',aba.v['camadas'][0]['id']==ids[-1]); E(a,op='desfazer')
t('edita enquanto recorta outra',c.get(f'/plasmia/aba/{d}').json()['sit']=='recortando'); c.post(f'/plasmia/aba/{d}/cancelar'); t('cancela no meio',espera(d,('cancelada','pronta'))['sit']=='cancelada')
E(a,op='renomear',id=ids[0],nome='ahoge/..'); t('renomear limpo',aba.v['camadas'][0]['nome']=='ahoge'); E(a,op='desfazer')
g=max(cs,key=lambda x:x['w']*x['h']); z=time.time(); t('dividir em 3',E(a,op='dividir',id=g['id'],n=3).status_code==200 and len(aba.v['camadas'])==len(cs)+2); print('   dividir',round(time.time()-z,2),'s, mudou',int((dif()>40).sum()),'px'); t('dividir nao muda o desenho',(dif()>40).sum()<300)
n3=[x['id'] for x in aba.v['camadas'] if x['id'] not in ids]; z=time.time(); x=E(a,op='unir',ids=n3).json(); print('   unir',round(time.time()-z,2),'s',x['aviso']); t('unir volta igual',len(aba.v['camadas'])==len(cs) and (dif()>40).sum()<300)
E(a,op='desfazer');E(a,op='desfazer'); W,H=aba.v['W'],aba.v['H']; mx=g['x']+g['w']/2; laco=[[mx,0],[W,0],[W,H],[mx,H]]; o=next(x for x in cs if x['id']!=g['id'])
t('separar pedaco',E(a,op='mover',de=g['id'],laco=laco,nome='metade').status_code==200 and len(aba.v['camadas'])==len(cs)+1 and dif().max()<=2); E(a,op='desfazer')
t('mover pedaco pra outra',E(a,op='mover',de=g['id'],para=o['id'],laco=laco).status_code==200 and len(aba.v['camadas'])==len(cs)); E(a,op='desfazer')
t('laco vazio recusado',E(a,op='mover',de=g['id'],laco=[[0,0],[1,0],[1,1]]).status_code==400); t('versao velha recusada',E(a,op='renomear',id=ids[0],nome='x',pos=99).status_code==400)
z=time.time(); p=c.get(f'/plasmia/baixar/{a}/psd').content; from psd_tools import PSDImage; q=PSDImage.open(io.BytesIO(p)); print('   psd',round(time.time()-z,2),'s'); t('PSD na ordem certa',[l.name for l in reversed(list(q))]==[x['nome'] for x in cs] and q.size==(W,H))
t('zip',len(zipfile.ZipFile(io.BytesIO(c.get(f'/plasmia/baixar/{a}/zip').content)).namelist())==len(cs)+1)
E(a,op='renomear',id=ids[0],nome='guardado'); pr=c.get(f'/plasmia/baixar/{a}/plasmia').content; e=env('v.plasmia',pr).json(); t('projeto volta com historico',e['versao']['camadas'][0]['nome']=='guardado' and e['desfaz']=='renomear' and E(e['id'],op='desfazer').json()['versao']['camadas'][0]['nome']==cs[0]['nome'])
r(b,semente=13); t('erro aparece',espera(b,('erro',))['msg'].endswith('erro de teste')); r(b,semente=666); time.sleep(.3); t('motor que cai vira erro',espera(b,('erro',)).get('msg')); r(b,semente=7); t('motor religa sozinho',espera(b))
r(d,mechas=1); m=espera(d); h=[x for x in m['versao']['camadas'] if x['nome'].startswith('cabelo')]; big=max(h,key=lambda x:x['w']*x['h']); n0=len(m['versao']['camadas']); ab=mg.abas[d]; f0=np.array(ab.monta(ab.v['camadas'])).astype(int)
t('mechas=1 nao separa',m['versao']['acao']=='recortar'); x=E(d,op='mechas',ids=[big['id']],n=5).json(); t('botao mechas',len(x['versao']['camadas'])>n0); print('   mudou',int((np.abs(np.array(ab.monta(ab.v['camadas'])).astype(int)-f0).max(2)>40).sum()),'px',[y['nome'] for y in x['versao']['camadas'] if 'mecha' in y['nome']][-5:])
r(d,mechas=8); m=espera(d); t('segunda etapa sozinha',m['versao']['acao'].startswith('separar') and E(d,op='desfazer').json()['versao']['acao']=='recortar')
al=np.zeros((300,300,4),np.uint8); al[60:240,60:240]=(200,80,80,255); x=env('t.png',png(Image.fromarray(al))).json(); t('transparencia detectada',x['tem_alfa'] and x['ajustes']['transparente'])
c.post(f'/plasmia/aba/{a}/fechar'); t('fecha',a not in mg.abas); t('reabre',c.post('/plasmia/reabrir').json()['id']==a); t('servidor novo acha as abas',len(S.Plasmia(T+'/abas',[sys.executable,A+'/falso.py'],motores=0).abas)==len(mg.abas))
al[70,20]=(255,255,255,255); L=S.arruma.limpa(al.copy()); t('limpa pixel solto e serrilhado',L[70,20,3]==0 and 20<L[60,150,3]<250 or 20<L[59,150,3]<250); print(ok,'testes OK'); mg.fim=True
