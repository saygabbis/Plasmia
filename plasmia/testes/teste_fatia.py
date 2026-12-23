# dividir peca em partes: braco dobrado, com e sem manga, mao escondida; o desenho nunca muda
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, cv2, servidor as S, fatia as F; from PIL import Image
q = F.pedido('braço direito'); assert q['partes'] == ['braço', 'antebraço', 'mão'] and q['manga'] is None
q = F.pedido('braço', 'antebraco e maos', 'quero o tecido separado, e a mão tá embaixo, faz ela inteira'); assert q == dict(membro='braço', partes=['antebraço', 'mão'], manga='separa', inteira=['mão']), q
assert F.pedido('braço', '', 'o tecido faz parte do braço, junto')['manga'] == 'junto' and F.pedido('chapéu', 'laço, aba')['membro'] is None
T = tempfile.mkdtemp(); H = W = 500; PELE, PANO = (240, 200, 180), (60, 70, 120); pede = []
def braco(manga, mao=True):
    a = np.zeros((H, W, 4), np.uint8); cv2.line(a, (150, 90), (170, 270), (*(PANO if manga else PELE), 255), 60, cv2.LINE_AA); cv2.line(a, (170, 270), (330, 330), (*(PANO if manga else PELE), 255), 50, cv2.LINE_AA)
    if mao: b = np.zeros_like(a); cv2.circle(b, (375, 345), 32, (*PELE, 255), -1); v = (a[..., 3] == 0) & (b[..., 3] > 0); a[v] = b[v]
    return a
def ia(fn, **d):
    pede.append((fn, d))
    if fn == 'acha':
        im = np.array(Image.open(d['img']).convert('RGBA')).astype(int); xx = np.arange(W)[None]; m = (im[..., 3] > 60) & ((np.abs(im[..., :3] - PELE).max(2) < 9) & (xx > 340) if d['texto'] in ('mão',) else np.abs(im[..., :3] - PANO).max(2) < 9)
        if m.sum() < 50: return dict(r=[])
        f = d['sai'] + '0.png'; Image.fromarray((m * 255).astype(np.uint8)).save(f); return dict(r=[dict(nota=.9, m=f)])
    c = np.array(Image.open(d['camada']).convert('RGBA')); z = np.array(Image.open(d['area']).convert('L')) > 127
    if fn == 'refaz': c[z] = PELE + (255,)
    else: c[z & (c[..., 3] < 250)] = PELE + (255,)
    Image.fromarray(c).save(d['sai']); return {}
def roda(im, nome='braço direito', **d):
    a = S.Aba(T); os.makedirs(a.dir + '/img', exist_ok=True); a.nova('v', [], W=W, H=H, original=a.guarda(Image.new('RGBA', (W, H)))); c = a.camada(im, nome); f = np.zeros((H, W, 4), np.uint8); cv2.circle(f, (60, 40), 30, (*PELE, 255), -1); g = np.zeros_like(f); g[60:90, 100:130] = (*PELE, 255); fx = [a.camada(f, 'rosto'), a.camada(g, 'pescoço')]; a.nova('v', [c, *fx]); antes = np.array(a.monta([c, *fx])).astype(int); pede.clear()
    _, r, _, av = a.com_ia(ia, dict(op='fatiar', id=c['id'], **d), lambda x: None); assert (np.abs(np.array(a.monta(r)).astype(int) - antes).max(2) > 40).sum() <= 20; return a, {x['nome']: a.cheia(x)[..., 3] > 127 for x in r}, [x['nome'] for x in r if x['nome'] not in ('rosto', 'pescoço')], av
a, p, o, av = roda(braco(False)); assert o == ['mão direita', 'antebraço direito', 'braço direito'], o
assert p['braço direito'][100, 150] and not p['braço direito'][320, 300] and p['antebraço direito'][320, 300] and not p['antebraço direito'][120, 155] and (p['braço direito'] & p['antebraço direito']).sum() > 300      # a junta se sobrepoe
ys, xs = np.nonzero(p['antebraço direito']); assert 215 < ys.min() < 290, ys.min()      # corta no cotovelo
a, p, o, av = roda(braco(True)); assert o[-1] == 'mão direita' and any(f == 'refaz' for f, _ in pede), o      # punho de pano: a mao fica atras e cresce por baixo
v = p['mão direita'].sum(); assert v > 1.15 * (np.pi * 32 ** 2 * .7), v
a, p, o, av = roda(braco(True), obs='separa o tecido da pele'); assert o == ['manga direita de baixo', 'manga direita de cima', 'mão direita', 'antebraço direito', 'braço direito'], o
a, p, o, av = roda(braco(True, False), obs='a mão está totalmente embaixo, faz ela inteira'); assert o[-1] == 'mão direita' and 'confira' in av, (o, av)
a, p, o, av = roda(braco(True, False)); assert not any('mão' in x for x in o) and 'Não vi a mão' in av, (o, av)      # sem pedir, nao inventa
try: roda(braco(False), nome='chapéu'); assert 0
except S.Falha: pass
b = S.Plasmia.imagem.__get__(type('M', (), dict(raiz=T, abas={}))())(open(a.dir + '/tmp_peca.png', 'rb').read(), 'braço.png'); b.op(dict(op='peca')); assert len(b.v['camadas']) == 1 and b.v['camadas'][0]['nome'] == 'braço'
print('OK')
