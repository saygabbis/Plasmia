# duas maos no mesmo braco: a que nao encosta no punho volta pro outro, o desenho nao muda
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image
T = tempfile.mkdtemp(); a = S.Aba(T); os.makedirs(a.dir + '/img', exist_ok=True); H = W = 400
def pinta(*cx):
    m = np.zeros((H, W, 4), np.uint8)
    for x, y, w, h, cor in cx: m[y:y + h, x:x + w] = cor + (255,)
    return m
P, P2, B, R = (240, 200, 180), (230, 190, 170), (90, 90, 90), (90, 90, 160); vaz = a.guarda(Image.new('RGBA', (W, H))); a.nova('v', [], W=W, H=H, original=vaz)
frente = pinta((160, 200, 40, 60, P2), (150, 190, 14, 20, B), (240, 180, 120, 40, B), (190, 180, 50, 80, P))
def ia(fn, **d):
    if fn == 'acha':
        im = np.array(Image.open(d['img']).convert('RGB')).astype(int); r = []
        for i, c in enumerate((P, P2)):
            m = (np.abs(im - c).max(2) < 3)
            if m.sum() > 50: f = f"{d['sai']}{i}.png"; Image.fromarray((m * 255).astype(np.uint8)).save(f); r.append(dict(nota=.9, m=f))
        return dict(r=r)
    if fn == 'completa': c = np.array(Image.open(d['camada']).convert('RGBA')); z = np.array(Image.open(d['area']).convert('L')) > 127; c[z & (c[..., 3] < 250)] = P2 + (255,); Image.fromarray(c).save(d['sai']); return {}
for tras, tampa in ((True, False), (True, True)):
    cs = [a.camada(frente, 'braço e mão direita')] + ([a.camada(pinta((60, 120, 110, 80, R)), 'camisa')] if tampa else []) + [a.camada(pinta((60, 150, 100, 50, B)), 'braço e mão esquerda')]
    a.nova('x', cs, W=W, H=H, original=a.guarda(Image.fromarray(np.array(a.monta(cs))).convert('RGBA'))); antes = np.array(a.monta(cs)).astype(int); o = a.maos(ia, [dict(c) for c in cs]); print([(c['nome'], c['x'], c['w']) for c in o])
    assert (np.abs(np.array(a.monta(o)) - antes).max(2) > 8).sum() == 0; d = next(c for c in o if c['nome'].endswith('direita')); assert d['x'] >= 188, d; e = max((c for c in o if c['nome'].endswith('esquerda')), key=lambda c: c['x'] + c['w']); assert 185 < e['x'] + e['w'] <= 190 + 60 + 4, e; z = a.cheia(e)[..., 3] > 0; vis = a.topo(o) == next(i for i, c in enumerate(o) if c['id'] == e['id']); assert not (z & ~vis)[:, 254:].any()      # os dedos novos ficam embaixo da outra mao, nada aparece
so = [a.camada(pinta((240, 180, 120, 40, B), (190, 180, 50, 80, P)), 'braço e mão direita'), a.camada(pinta((60, 150, 100, 50, B), (150, 200, 40, 60, P2)), 'braço e mão esquerda')]; assert a.maos(ia, so) == so; print('OK')
