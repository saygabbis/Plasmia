# bolsa colada no braco, meio atras da perna: sai inteira (com a parte escondida), o braco fica so braco e o desenho nao muda. E chapeu ganha a parte de dentro atras da cabeca.
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image
T = tempfile.mkdtemp(); a = S.Aba(T); os.makedirs(a.dir + '/img', exist_ok=True); H = W = 400
def pinta(*cx):
    m = np.zeros((H, W, 4), np.uint8)
    for x, y, w, h, cor in cx: m[y:y + h, x:x + w] = cor + (255,)
    return m
P, V, R = (240, 200, 180), (200, 20, 30), (90, 90, 160); vaz = a.guarda(Image.new('RGBA', (W, H))); a.nova('v', [], W=W, H=H, original=vaz)
cams = [a.camada(pinta((150, 200, 60, 190, R)), 'perna'), a.camada(pinta((100, 60, 30, 160, P), (80, 220, 100, 70, V)), 'braço e mão esquerda'), a.camada(pinta((90, 40, 160, 300, (30, 30, 30))), 'cabelo de trás')]
a.nova('x', cams, W=W, H=H, original=a.guarda(Image.fromarray(np.array(a.monta(cams))).convert('RGBA'))); antes = np.array(a.monta(cams))
def ia(fn, **d):
    if fn == 'etiquetas': return dict(t={'bag': .9})
    if fn == 'acha': m = np.zeros((H, W), np.uint8); m[219:291, 79:150] = 255; f = d['sai'] + '0.png'; Image.fromarray(m).save(f); return dict(r=[dict(nota=.9, m=f)] if d['texto'] == 'bag' else [])
    if fn == 'completa': c = np.array(Image.open(d['camada']).convert('RGBA')); z = np.array(Image.open(d['area']).convert('L')) > 127; c[z & (c[..., 3] < 250)] = (50, 30, 60, 255); Image.fromarray(c).save(d['sai']); return {}
o = a.nomear(ia, [dict(c) for c in cams]); n = [c['nome'] for c in o]; print(n); b = next(c for c in o if c['nome'].startswith('bolsa')); br = next(c for c in o if c['nome'].startswith('braço'))
assert b['w'] >= 98 and abs(b['h'] - 70) < 4 and br['h'] <= 162 and br['w'] <= 32, (b, br); assert (np.abs(np.array(a.monta(o)).astype(int) - antes).max(2) > 8).sum() == 0
cams = [a.camada(pinta((60, 40, 280, 40, (40, 20, 60)), (60, 80, 40, 40, (40, 20, 60)), (300, 80, 40, 40, (40, 20, 60))), 'chapéu de bruxa'), a.camada(pinta((100, 80, 200, 200, P)), 'cabelo da frente'), a.camada(pinta((150, 260, 100, 120, R)), 'roupa de cima')]
a.nova('y', cams, W=W, H=H, original=a.guarda(Image.fromarray(np.array(a.monta(cams))).convert('RGBA'))); antes = np.array(a.monta(cams)); o = a.forro(ia, [dict(c) for c in cams]); n = [c['nome'] for c in o]; print(n)
assert 'chapéu de bruxa por dentro' in n and n.index('chapéu de bruxa por dentro') > n.index('cabelo da frente') and (np.abs(np.array(a.monta(o)).astype(int) - antes).max(2) > 8).sum() == 0; print('OK')
c1, c2 = a.camada(pinta((100, 100, 100, 100, R)), 'saia'), a.camada(pinta((60, 120, 200, 200, P)), 'perna'); corte = a.camada(pinta((60, 200, 200, 120, P)), 'perna'); assert a.cortada([c1, c2], c2) < .1 and a.cortada([c1, corte], corte) > .8; print('OK corte')
