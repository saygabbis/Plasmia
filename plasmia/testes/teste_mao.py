# braco que some atras do corpo: ganha mao so se ela sair com cara de mao; PSD abre com as camadas; caveira solta do braco; resto do fundo sai; braco dobrado corta no cotovelo
import sys, tempfile, os, io; sys.path.insert(0, '.')
import numpy as np, cv2, servidor as S, fatia as F; from PIL import Image
T = tempfile.mkdtemp(); H = W = 500; P, C, FU = (240, 200, 180), (60, 120, 180), (235, 40, 130); boa = True; pede = []
def linha(p, q, g, cor): a = np.zeros((H, W, 4), np.uint8); cv2.line(a, p, q, (*cor, 255), g); return a
def junta(*l):
    a = np.zeros((H, W, 4), np.uint8)
    for x in l: a[x[..., 3] > 0] = x[x[..., 3] > 0]
    return a
def ia(fn, **d):
    pede.append((fn, d)); im = np.array(Image.open(d['camada' if fn == 'completa' else 'img']).convert('RGBA'))
    if fn == 'completa': z = np.array(Image.open(d['area']).convert('L')) > 127; im[z & (np.hypot(*np.mgrid[-250:250, -250:250]) < 60)] = (P if boa else C) + (255,); Image.fromarray(im).save(d['sai']); return {}
    m = (im[..., 3] > 60) & (np.hypot(*np.mgrid[-250:250, -250:250]) < 60) & (np.abs(im[..., :3].astype(int) - P).max(2) < 9)
    if m.sum() < 2500: return dict(r=[])
    f = d['sai'] + '0.png'; Image.fromarray((m * 255).astype(np.uint8)).save(f); return dict(r=[dict(nota=.9, m=f)])
def cena(braco):
    a = S.Aba(T); fu = Image.new('RGB', (W, H), FU); a.nova('v', [], W=W, H=H, original=a.guarda(fu)); q = np.zeros((H, W, 4), np.uint8); q[170:420, 195:330] = (*C, 255); ro = np.zeros_like(q); cv2.circle(ro, (262, 70), 45, (*P, 255), -1); pe = np.zeros_like(q); pe[110:170, 245:280] = (*P, 255)
    cs = [a.camada(q, 'camisa'), a.camada(ro, 'rosto'), a.camada(pe, 'pescoço'), a.camada(braco, 'braço com luva esquerda')]; f = fu.convert('RGBA'); f.alpha_composite(a.monta(cs)); a.v['camadas'] = cs; a.v['original'] = a.guarda(f.convert('RGB')); return a, cs
br = junta(linha((200, 185), (90, 260), 40, C), linha((150, 219), (70, 270), 40, P), linha((70, 270), (210, 262), 30, P))
a, cs = cena(br); r = a.mao_escondida(ia, cs, cs[3]); assert r and r['nome'] == 'braço esquerda' and r['x'] + r['w'] > cs[3]['x'] + cs[3]['w'] + 20, r; assert a.muda(cs, cs[:3] + [r]) == 0
boa = False; pede.clear(); r = a.mao_escondida(ia, cs, cs[3]); assert r is cs[3] and sum(f == 'completa' for f, _ in pede) == 3      # toco inventado nao entra
fora = linha((150, 219), (70, 270), 40, P); a, cs = cena(fora); assert a.mao_escondida(ia, cs, cs[3]) is None      # nao encosta em quem esta na frente: nao inventa
x = br.copy(); x[238:250, 120:150] = (*FU, 255); a, cs = cena(x); r = a.fundo_preso(cs); assert (np.abs(a.cheia(r[3])[..., :3].astype(int) - FU).max(2) < 9)[238:250, 120:150].sum() == 0
o = F.corta(br[..., 3] > 60, 'braço', ['braço', 'antebraço', 'mão'], None, (262, 158), F.linhas(br)); assert o[0][187, 195] == 1 and o[0][264, 200] == 2, (o[0][187, 195], o[0][264, 200])
b = a.psd(); m = type('M', (), dict(raiz=T, abas={}))(); m.de_psd = lambda *q: S.Plasmia.de_psd(m, *q); n = S.Plasmia.imagem(m, b, 'braço.psd'); assert [c['nome'] for c in n.v['camadas']] == [c['nome'] for c in cs] and (np.abs(np.array(n.monta(n.v['camadas'])).astype(int) - np.array(a.monta(cs))).max(2) > 2).sum() == 0 and n.m['sit'] == 'pronta'
try: S.Plasmia.imagem(m, b'8BPS' + b'x' * 50, 'x.psd'); assert 0
except S.Falha: pass
print('OK')
