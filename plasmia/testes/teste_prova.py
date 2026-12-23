# o que so apareceu na prova real: ombro x pulso no braco dobrado, pe inteiro, costura, boca fininha, objeto repetido, fundo ja removido
import sys, tempfile; sys.path.insert(0, '.'); import numpy as np, cv2, servidor as S, fatia as F; from PIL import Image
T = tempfile.mkdtemp(); n = lambda: np.zeros((600, 600, 4), np.uint8); PELE, PANO, TR = (250, 215, 200, 255), (70, 130, 190, 255), (30, 20, 30, 255)
def aba(orig): a = S.Aba(T); import os; os.makedirs(a.dir + '/img', exist_ok=True); a.nova('v', [], W=600, H=600, original=a.guarda(orig)); return a
# manga em cima, antebraco voltando por baixo dela: a raiz e a manga, mesmo com o pulso igualmente longe
a = n(); cv2.line(a, (120, 300), (400, 370), TR, 74); cv2.line(a, (120, 300), (400, 370), PELE, 66); cv2.line(a, (150, 290), (370, 170), TR, 118); cv2.line(a, (150, 290), (370, 170), PANO, 110); m = a[..., 3] > 60; mu = F.linhas(a)
R, _, g = F.corta(m, 'braço', ['braço', 'antebraço'], None, (460, 130), mu); assert R[170, 360] == 1 and R[370, 400] == 2 and g > 60, (R[170, 360], R[370, 400], g)
assert (R[(a[..., :3] == PANO[:3]).all(2)] == 1).mean() > .8, 'o corte segue a barra da manga'
# pe: a busca viu so a sola
p = n(); cv2.fillPoly(p, [np.array([(250, 60), (350, 60), (330, 300), (318, 440), (330, 480), (335, 540), (255, 540), (262, 480), (272, 440), (255, 300)])], PELE); m = p[..., 3] > 0; sola = m.copy(); sola[:528] = False
z = F.pe_inteiro(m, sola, (300, 0)); assert z.sum() > 3 * sola.sum() and z[530, 300] and not z[380, 300], z.sum(); assert F.pedido('meia alta', '', 'separa a meia da pele')['manga'] == 'separa'
# rosto com a costura pontilhada, blush de verdade e a boca que ninguem tinha
d = n(); d[:] = (0, 0, 0, 255); cv2.circle(d, (300, 300), 200, PELE, -1, cv2.LINE_AA); cv2.line(d, (270, 400), (330, 400), TR, 3); cv2.line(d, (380, 330), (440, 330), (240, 150, 150, 255), 3); fr = n(); fr[60:260, 80:520] = PANO; fr[~(np.hypot(*np.mgrid[-300:300, -300:300]) < 200)] = 0; d[fr[..., 3] > 0] = fr[fr[..., 3] > 0]
ro = n(); cv2.circle(ro, (300, 300), 200, PELE, -1, cv2.LINE_AA); cv2.line(ro, (380, 330), (440, 330), (240, 150, 150, 255), 3); ro[258:260, 120:480:3] = TR; bo = n(); bo[392:397, 280:320] = (250, 210, 196, 255)
b = aba(Image.fromarray(d).convert('RGB')); cs = [b.camada(fr, 'cabelo da frente'), b.camada(bo, 'boca'), b.camada(ro, 'rosto')]; r = b.costura(b.cor_fiel(cs)); x = b.cheia(r[2]); y = b.cheia(r[1])
assert x[256:262, 130:470, :3].min() > 150 and x[330, 410, 1] < 190, 'costura some, blush fica'; assert x[395:405, 275:325, :3].min() > 150 and y[400, 275:325, 0].max() < 80 and y[400, 275:325, 3].min() > 200, 'a boca vai pra boca'
# hamster sozinho (com furo) e de novo no fone
h = n(); cv2.circle(h, (300, 400), 50, (240, 180, 90, 255), -1); fo = n(); fo[150:250, 100:500] = (40, 40, 90, 255); fo[250:360, 290:310] = (40, 40, 90, 255); fo[h[..., 3] > 0] = h[h[..., 3] > 0]; h[385:395, 290:300] = 0
b = aba(Image.new('RGB', (600, 600))); r = b.repetido([b.camada(h, 'objeto'), b.camada(fo, 'chapéu ou enfeite')]); assert b.cheia(r[0])[390, 295, 3] == 255 and b.cheia(r[1])[400, 300, 3] == 0 and b.cheia(r[1])[200, 200, 3] == 255
# fundo rosa preso, com a imagem de trabalho ja sem fundo
e = Image.new('RGB', (600, 600), (235, 55, 125)); tr = np.zeros((600, 600, 4), np.uint8); k = n(); cv2.line(k, (100, 300), (500, 300), PELE, 80); k[262:282, 280:330] = (235, 55, 125, 255); tr[k[..., 3] > 0] = k[k[..., 3] > 0]
b = aba(Image.fromarray(tr)); b.m['entrada'] = b.guarda(e); q = b.cheia(b.fundo_preso([b.camada(k, 'braço direito')])[0]); assert q[270, 300, 3] == 0 and q[310, 300, 3] == 255 and b.do_fundo()[10, 10] and not b.do_fundo()[300, 200]
# caveira que a etiqueta nao viu, presa no braco
k = n(); cv2.line(k, (100, 200), (400, 200), PELE, 60); cv2.circle(k, (430, 240), 45, (120, 160, 165, 255), -1); u = (k[..., :3] == (120, 160, 165)).all(2)
def ia(fn, **d):
    if d['texto'] != 'skull': return dict(r=[])
    Image.fromarray((u * 255).astype(np.uint8)).save(d['sai'] + '0.png'); return dict(r=[dict(nota=.8, m=d['sai'] + '0.png')])
b = aba(Image.fromarray(k)); r = b.desgruda(ia, [b.camada(k, 'braço direito')], {}); assert sorted(x['nome'] for x in r) == ['braço direito', 'caveira'], [x['nome'] for x in r]
print('PROVA OK')
