# corte do cabelo de tras: sai inteiro, sem linha reta, e a montagem nao muda. uso: teste_penteado.py [nome...]
import sys, time; sys.path.insert(0, '.')
import numpy as np, arruma as A; from PIL import Image
from psd_tools import PSDImage
def caso(n):
    p = PSDImage.open(f'dev/int/{n}.psd'); W, H = p.size; c = {}
    for l in p: im = Image.new('RGBA', (W, H)); im.paste(l.topil().convert('RGBA'), (l.left, l.top)); c[l.name] = np.array(im)
    f = c['face'][..., 3] > 60; ys, xs = np.nonzero(f); return next(v for k, v in c.items() if k.startswith('back hair')), (xs.min(), ys.min(), np.ptp(xs), np.ptp(ys))
def junta(ps, r):
    t = Image.new('RGBA', r.shape[1::-1])
    for q in [r] + ps[::-1]: t.alpha_composite(Image.fromarray(q))
    return np.array(t)
def olha(n, im, rosto, par=True, ach=()):
    t = time.time(); ps, r = A.solta_penteado(im, rosto, par, ach); j = junta(ps, r); v = im[..., 3] > 8; d = (np.abs(j.astype(int) - im)[v].max(1) > 12).sum(); print(n, len(ps), 'partes', round(time.time() - t, 1), 's, mudou', d, 'px')
    f = Image.new('RGB', (1500, 520), (80, 90, 110))
    for k, q in enumerate([im] + ps + [r]): q = Image.fromarray(q); q = q.crop(q.getbbox()); q.thumbnail((360, 510)); f.paste(q, (k * 372, 5), q)
    f.save(f'dev/int/pent_{n}.png'); return ps, d
if __name__ == '__main__':
    for n in sys.argv[1:] or ('miku_bruxa_922895', 'gumi_6817750'): im, ro = caso(n); ps, d = olha(n, im, ro); assert d < 60
    print('OK')
