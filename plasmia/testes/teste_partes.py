# cabelo em partes naturais, no PC, com os recortes guardados: poucas partes, inteiras, e a montagem nao muda um pixel
import sys, tempfile, os; sys.path.insert(0, '.'); sys.path.insert(0, 'dev')
import numpy as np, servidor as S; from PIL import Image, ImageDraw; from psd_tools import PSDImage
folhas = []
for n in sys.argv[1:] or ('gumi_6817750', 'miku_bruxa_922895'):
    a = S.Aba(tempfile.mkdtemp()); os.makedirs(a.dir + '/img', exist_ok=True); p = PSDImage.open(f'dev/int/{n}.psd'); W, H = p.size; o = Image.open(f'dev/int/{n}/src_img.png').convert('RGBA').resize((W, H)); a.nova('x', [], W=W, H=H, original=a.guarda(o)); cs = []
    for l in reversed(list(p)):
        im = Image.new('RGBA', (W, H)); im.paste(l.topil().convert('RGBA'), (l.left, l.top)); c = a.camada(np.array(im), S.portugues(l.name)); cs += [c] if c else []
    a.v['camadas'] = cs; antes = np.array(a.monta(cs)); ia = lambda fn, **d: dict(t={}, r=[], m=''); r = a.partes(ia, [dict(c) for c in cs], fino=True); novas = [c for c in r if c['id'] not in {x['id'] for x in cs}]
    dif = int((np.abs(np.array(a.monta(r)).astype(int) - antes).max(2) > 8).sum()); print(n, [c['nome'] for c in cs if 'cabelo' in c['nome']], '->', [c['nome'] for c in novas], 'mudou', dif, 'px'); assert dif < 50 and len(novas) <= 5
    f = Image.new('RGB', (1400, 290), (80, 90, 110))
    for k, c in enumerate(novas): im = Image.open(f"{a.dir}/img/{c['arq']}"); im.thumbnail((270, 260)); f.paste(im, (5 + 280 * k, 25), im); ImageDraw.Draw(f).text((5 + 280 * k, 5), c['nome'].encode('latin1', 'ignore').decode('latin1'), fill='white')
    folhas.append(f)
t = Image.new('RGB', (1400, 290 * len(folhas)))
for k, f in enumerate(folhas): t.paste(f, (0, 290 * k))
t.save('dev/int/partes.png'); print('OK')
