# cabelo grande (2560) em partes e em mechas: mesmo caminho da saida nitida
import sys, tempfile, os, time; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image; from psd_tools import PSDImage
n = 'gumi_6817750'; a = S.Aba(tempfile.mkdtemp()); os.makedirs(a.dir + '/img', exist_ok=True); p = PSDImage.open(f'dev/int/{n}.psd'); W, H = p.size[0] * 2, p.size[1] * 2
a.nova('x', [], W=W, H=H, original=a.guarda(Image.open(f'dev/int/{n}/src_img.png').convert('RGBA').resize((W, H)))); cs = []
for l in reversed(list(p)):
    if l.name not in ('face', 'front hair', 'back hair'): continue
    im = Image.new('RGBA', p.size); im.paste(l.topil().convert('RGBA'), (l.left, l.top)); cs.append(a.camada(np.array(im.resize((W, H))), S.portugues(l.name)))
a.v['camadas'] = cs; antes = np.array(a.monta(cs)).astype(int); t = time.time(); r = a.partes(lambda fn, **d: dict(t={}, r=[], m=''), [dict(c) for c in cs], fino=True); print([c['nome'] for c in r], round(time.time() - t, 1), 's')
assert (np.abs(np.array(a.monta(r)).astype(int) - antes).max(2) > 8).sum() < 100 and 'franja' in [c['nome'] for c in r]
t = time.time(); a.mechas([dict(c) for c in cs], {c['id'] for c in cs if 'cabelo' in c['nome']}, 8); d = int((np.abs(np.array(a.monta(a.v['camadas'])).astype(int) - antes).max(2) > 40).sum()); print(len(a.v['camadas']), 'camadas', round(time.time() - t, 1), 's mudou', d); assert d < 3000 and len(a.v['camadas']) > 4; print('OK')
