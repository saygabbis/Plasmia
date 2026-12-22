# oculos partido em duas camadas, com a cenoura junto numa delas: sai um oculos inteiro e uma cenoura, sem mudar o desenho
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image
T = tempfile.mkdtemp(); a = S.Aba(T); os.makedirs(a.dir + '/img', exist_ok=True); H = W = 300
def pinta(*cx):
    m = np.zeros((H, W, 4), np.uint8)
    for x, y, cor in cx: m[y:y + 40, x:x + 40] = cor + (255,)
    return m
V, L, G = (200, 0, 40), (230, 120, 0), (60, 160, 60); fundo = np.full((H, W, 4), 255, np.uint8); fundo[..., :3] = G
dese = Image.fromarray(fundo); [dese.paste(k + (255,), (x, y, x + 40, y + 40)) for x, y, k in ((50, 50, V), (150, 50, V), (150, 200, L))]; orig = a.guarda(dese); a.nova('x', [], W=W, H=H, original=orig)
cams = [a.camada(pinta((50, 50, V)), 'pedaço solto 1'), a.camada(pinta((150, 50, V), (150, 200, L)), 'pedaço solto 2'), a.camada(fundo, 'cabelo da frente')]
antes = np.array(a.monta(cams)); mk = {'goggles': [(50, 50), (150, 50)], 'carrot': [(150, 200)]}
def ia(fn, **d):
    if fn == 'etiquetas': return dict(t={'goggles on head': .9, 'carrot': .8, 'broom': .9})
    r = []
    for i, (x, y) in enumerate(mk.get(d['texto'], [])): m = np.zeros((H, W), np.uint8); m[y - 3:y + 43, x - 3:x + 43] = 255; f = f"{d['sai']}{i}.png"; Image.fromarray(m).save(f); r.append(dict(nota=.9, m=f))
    return dict(r=r)
o = a.nomear(ia, [dict(c) for c in cams]); n = [c['nome'] for c in o]; print(n)
assert len(o) == 3 and any('óculos' in x for x in n) and 'enfeite de cenoura' in n and not any('pedaço' in x for x in n); assert (np.array(a.monta(o)) == antes).all(); mk['goggles'] = [(50, 50)]; mk['hairclip'] = [(150, 50)]      # so achou um lado e chamou o outro de presilha: os dois tem que ficar juntos
o2 = a.nomear(lambda fn, **d: dict(t={'goggles on head': .9, 'carrot': .8, 'hairclip': .9}) if fn == 'etiquetas' else ia(fn, **d), [dict(c) for c in cams]); n = [c['nome'] for c in o2]; print(n); assert sum('óculos' in x for x in n) == 1 and 'presilha' not in n and next(c for c in o2 if 'óculos' in c['nome'])['w'] > 130
print('OK')
