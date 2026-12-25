import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/..'); import pedido as P, servidor as S
ok=0
def t(n,a,b):
    global ok; print('OK ' if a==b else 'FALHOU',n,'' if a==b else f'{a} != {b}'); assert a==b; ok+=1
for en,pt in S.NOMES.items():
    if en not in('head','extra'): t(pt,P.tag(pt),dict(eyel='eyes',eyer='eyes',browl='eyebrow',browr='eyebrow',hairf='front hair',hairb='back hair').get(en,en))
t('partes',P.partes('essa parte aqui é do quadril, separar a perna esquerda e direita'),['quadril','perna esquerda','perna direita'])
t('orelha de coelho',(P.tag('orelha de coelho'),P.tag('orelha esquerda')),('headwear','ears'))
A=lambda x,**k:[(a['acao'],a.get('partes') or a.get('parte') or '') for a in P.entende(x,**k)]
t('junto',A('ficou junto esquerda e direita, faz de novo',camadas=1),[('lados','')])
t('faltou orelha',A('percebi que faltou a orelha esquerda, porque ele não fez'),[('faltou','orelha esquerda')])
t('clara',A('faltou a clara do olho, ele acabou mesclando e não fez'),[('faltou','clara do olho')])
t('quadril',A('Ok, essa parte aqui é do quadril, separar perna esquerda e direita',camadas=1),[('separar',['quadril','perna esquerda','perna direita'])])
t('excesso',A('tira esse excesso',camadas=1,area=True)[0][0],'tirar'); t('duas',[a[0] for a in A('tira o excesso. faltou a orelha direita',camadas=1,area=True)],['tirar','faltou'])
t('refaz',A('refaz mais liso até a ponta',camadas=1)[0][0],'refazer'); t('gera area',A('gera o resto do laço que falta aqui',camadas=1,area=True)[0][0],'completar'); t('separa pernas',A('separa as pernas esquerda e direita',camadas=1),[('lados','perna')])
t('completa',A('completa o que está escondido',camadas=1)[0][0],'completar'); t('unir',A('junta essas duas',camadas=2)[0][0],'unir'); t('nome',P.entende('renomeia para capa preta',1)[0]['nome'],'capa preta'); t('nada',A('oi tudo bem'),[])
t('separar orelha',A('separa a franja, a orelha direita e o chapéu',camadas=1),[('separar',['franja','orelha direita','chapéu'])]); t('pé não é até',P.partes('desce até o fim'),[])
t('nome fora do vocabulario',A('essa parte é o cinto',area=True),[('separar',['cinto'])]); t('laco de fita',A('isso aqui é um laço de fita',area=True),[('separar',['laço de fita'])]); t('so o nome',P.entende('isso é o bolso',1)[0],dict(acao='renomear',partes=['bolso'],nome='bolso')); t('opiniao nao e nome',[A('isso é feio',camadas=1)[0][0],A('essa parte é muito feia',camadas=1)[0][0]],['refazer','refazer'])
print(ok,'OK')
