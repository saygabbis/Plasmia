# iris inteira presa ao branco do olho: a bola fica completa, o desenho nao muda, e o PSD leva a mascara de recorte
import sys, tempfile, os, io; sys.path[:0] = ['.', 'dev']
import numpy as np, servidor as S; from PIL import Image, ImageDraw; from psd_tools import PSDImage
folhas = []; feitas = 0
for n in sys.argv[1:] or ('gumi_6817750', 'miku_bruxa_922895'):
    a = S.Aba(tempfile.mkdtemp()); os.makedirs(a.dir + '/img', exist_ok=True); p = PSDImage.open(f'dev/int/{n}.psd'); W, H = p.size; o = Image.open(f'dev/int/{n}/src_img.png').convert('RGBA').resize((W, H)); a.nova('x', [], W=W, H=H, original=a.guarda(o)); cs = []
    for l in reversed(list(p)):
        im = Image.new('RGBA', (W, H)); im.paste(l.topil().convert('RGBA'), (l.left, l.top)); c = a.camada(np.array(im), S.portugues(l.name)); cs += [c] if c else []
    a.v['camadas'] = cs; antes = a.monta(cs); a.nova('íris inteiras', a.olhos([dict(c) for c in cs])); r = a.v['camadas']; depois = a.monta(r)
    dif = int((np.abs(np.array(depois).astype(int) - np.array(antes)).max(2) > 40).sum()); presas = [c for c in r if c.get('presa')]; feitas += len(presas); print(n, [(c['nome'], c['w'], c['h']) for c in cs if 'íris' in c['nome']], '->', [(c['nome'], c['w'], c['h']) for c in presas], 'mudou', dif, 'px'); assert dif < 200
    q = PSDImage.open(io.BytesIO(a.psd())); ls = list(q); assert sum(l.clipping for l in ls) == len(presas)
    for i, l in enumerate(ls): assert not l.clipping or ls[i - 1].name.startswith('branco')
    ps = [c for c in cs if 'íris' in c['nome']]; x0, y0, x1, y1 = min(c['x'] for c in ps) - 60, min(c['y'] for c in ps) - 60, max(c['x'] + c['w'] for c in ps) + 60, max(c['y'] + c['h'] for c in ps) + 60
    f = Image.new('RGB', (1500, 260), (80, 90, 110)); d = ImageDraw.Draw(f)
    for k, (t, im) in enumerate([('desenho', antes.crop((x0, y0, x1, y1))), ('depois', depois.crop((x0, y0, x1, y1)))] + [(c['nome'], Image.open(f"{a.dir}/img/{c['arq']}")) for c in ps for c in (c, next(z for z in r if z['id'] == c['id']))]):
        e = min(240 / im.width, 230 / im.height); im = im.resize((round(im.width * e), round(im.height * e)), Image.LANCZOS); f.paste(im, (5 + 250 * k, 22), im); d.text((5 + 250 * k, 4), t.encode('latin1', 'ignore').decode('latin1'), fill='white')
    folhas.append(f)
t = Image.new('RGB', (1500, 260 * len(folhas)))
for k, f in enumerate(folhas): t.paste(f, (0, 260 * k))
t.save('dev/int/olhos.png'); assert feitas; print('OK', feitas)
