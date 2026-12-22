# junta rodadas: escolhe a que explica melhor o desenho e devolve tudo no mesmo tamanho
import sys, tempfile, os, shutil; sys.path[:0] = ['.', 'dev']; import numpy as np, escolhe as E; from PIL import Image
n = 'miku_bruxa_922895'; o = f'dev/int/{n}'; t = tempfile.mkdtemp(); ps = {}
for r in (768, 1280):
    p = ps[r] = f'{t}/{r}'; os.makedirs(p)
    for k in ('src_img',) + E.CORPO + E.CABECA:
        f = f'dev/bruto/{n}/{k}.png'
        if os.path.exists(f): Image.open(f).convert('RGBA').resize((r, r), Image.LANCZOS).save(f'{p}/{k}.png')
im = Image.open(ps[1280] + '/legwear.png'); Image.new('RGBA', im.size).save(ps[1280] + '/legwear.png')      # a rodada grande perdeu as pernas
b, c = E.junta(ps, t + '/x', 1280, lambda im, s: im.resize(s, Image.LANCZOS)); assert b == 768 and c == 1280, (b, c)
q = np.array(Image.open(t + '/x/legwear.png')); w = np.array(Image.open(f'dev/bruto/{n}/legwear.png').convert('RGBA').resize((1280, 1280), Image.LANCZOS)); assert q.shape[0] == 1280 and ((q[..., 3] > 127) ^ (w[..., 3] > 127)).sum() < .03 * (w[..., 3] > 127).sum(); print('OK')
