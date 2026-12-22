# cada acerto muda so a camada certa, e o desenho continua igual
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, cv2, servidor as S, nomes; from PIL import Image
T = tempfile.mkdtemp(); H = W = 400; PELE, TRACO = (240, 205, 190), (60, 30, 30)
def folha(): return np.zeros((H, W, 4), np.uint8)
def ret(x, y, w, h, cor, m=None): m = folha() if m is None else m; m[y:y + h, x:x + w] = cor + (255,); return m
def aba(cs):
    a = S.Aba(tempfile.mkdtemp(dir=T)); os.makedirs(a.dir + '/img', exist_ok=True); a.nova('v', [], W=W, H=H, original=a.guarda(Image.new('RGBA', (W, H)))); c = [a.camada(m, n) for n, m in cs]; o = Image.new('RGBA', (W, H), 'white'); o.alpha_composite(a.monta(c)); a.nova('x', c, W=W, H=H, original=a.guarda(o)); return a, c
def igual(a, x, y): d = int((np.abs(np.array(a.monta(x)).astype(int) - np.array(a.monta(y)).astype(int)).max(2) > 24).sum()); assert d == 0, d
def ia_de(mapa, cont=None):
    def ia(fn, **d):
        if fn == 'contorno': Image.fromarray((cont(d) * 255).astype(np.uint8)).save(d['sai']); return {}
        r = []
        if fn == 'acha':
            for i, m in enumerate(mapa.get(d['texto'], [])): f = f"{d['sai']}{i}.png"; Image.fromarray((m * 255).astype(np.uint8)).save(f); r.append(dict(nota=.9, m=f))
        return dict(r=r)
    return ia
def pernas():
    fr, tr = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); cv2.fillPoly(tr, [np.array([(200, 40), (270, 40), (190, 330), (160, 330)])], 1); cv2.fillPoly(fr, [np.array([(130, 40), (200, 40), (185, 350), (140, 350)])], 1); m = folha(); m[tr > 0] = PELE + (255,); m[fr > 0] = PELE + (255,); b = cv2.morphologyEx(fr, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; m[b & (m[..., 3] > 0)] = TRACO + (255,)
    a, c = aba([('saia', ret(100, 30, 200, 60, (40, 40, 90))), ('sapato esquerda', ret(135, 345, 60, 30, (200, 20, 20))), ('perna', m), ('sapato direita', ret(150, 325, 40, 30, (150, 10, 10)))]); r = a.pernas(ia_de({}, lambda d: fr > 0 if d['labs'][3] == 1 and d['pts'][3][0] < 200 else np.zeros((H, W), bool)), [dict(x) for x in c]); n = [x['nome'] for x in r if x['nome'].startswith('perna')]; assert sorted(n) == ['perna direita', 'perna esquerda'], n; assert len(a.m['prontas']) == 2; igual(a, r, c)
    e = a.cheia(next(x for x in r if x['nome'] == 'perna esquerda'))[..., 3] > 0; assert (e & (fr > 0)).sum() > .96 * fr.sum() and (e & (tr > 0) & (fr == 0)).sum() < .06 * tr.sum(), 'coxa'; assert (e[45:85] & (fr[45:85] > 0)).sum() > .9 * fr[45:85].sum(), 'coxa escondida'
    s = [dict(x) for x in c if not x['nome'].startswith('sapato')]; assert a.pernas(ia_de({}), s) == s
def espalhada():
    m = ret(50, 50, 20, 20, (250, 220, 40)); [ret(50 + 60 * i, 50, 20, 20, (250, 220, 40), m) for i in (1, 2, 3)]; a, c = aba([('chapéu ou enfeite', m), ('chapéu ou enfeite 2', ret(50, 200, 90, 40, (90, 30, 30)))]); assert a.espalhada(c[0]) and not a.espalhada(c[1])
def expulsa():
    oc = ret(100, 100, 200, 60, (240, 170, 60)); ret(180, 160, 30, 40, (90, 210, 230), oc); cab = ret(60, 40, 280, 100, (90, 210, 230)); ret(180, 190, 30, 120, (90, 210, 230), cab); med = ret(205, 150, 40, 60, (200, 60, 90)); cil = ret(170, 172, 30, 4, (20, 10, 10)); u = np.zeros((H, W), bool); u[100:160, 100:300] = True
    a, c = aba([('óculos de proteção', oc), ('pedaço solto', med), ('cílios direita', cil), ('cabelo da frente', cab)]); r = a.expulsa(ia_de({'goggles': [u], 'goggles on head': [u]}), [dict(x) for x in c]); igual(a, r, c); g = a.cheia(r[0])[..., 3] > 0; assert g[165:200, 180:210].mean() < .1, g[165:200, 180:210].mean(); assert (g & u).sum() == u.sum()
def agrega():
    f = ret(80, 120, 40, 80, (30, 30, 60)); p = ret(120, 140, 40, 30, (40, 60, 200)); q = ret(300, 300, 40, 40, (250, 220, 40)); u = (f[..., 3] > 0) | (p[..., 3] > 0); a, c = aba([('fone', f), ('pedaço solto 1', p), ('pedaço solto 2', q), ('rosto', ret(100, 80, 120, 160, PELE))]); r = a.agrega(ia_de({'headphones': [u]}), [dict(x) for x in c]); assert [x['nome'] for x in r] == ['fone', 'pedaço solto 2', 'rosto'], [x['nome'] for x in r]; igual(a, r, c)
def enfeites():
    cab = ret(60, 60, 280, 280, (220, 120, 170)); ret(180, 180, 20, 20, (250, 220, 40), cab); a, c = aba([('cabelo da frente', cab)])
    def ia(fn, **d): im = np.array(Image.open(d['img']).convert('RGB')).astype(int); m = np.abs(im - (250, 220, 40)).max(2) < 60; f = d['sai'] + '0.png'; Image.fromarray((m * 255).astype(np.uint8)).save(f); return dict(r=[dict(nota=.9, m=f)] if m.sum() > 50 else [])
    r = a.enfeites(ia, [dict(x) for x in c], {'star hair ornament': .6}); assert [x['nome'] for x in r] == ['enfeites do cabelo', 'cabelo da frente'], r; igual(a, r, c); h = a.cheia(r[1])[185:195, 185:195]; assert (h[..., 3] == 255).all() and np.abs(h[..., :3].astype(int) - (220, 120, 170)).max() < 12; assert a.enfeites(ia, c, {}) is c
    ret(100, 100, 25, 90, (250, 220, 40), cab); ret(260, 100, 25, 90, (250, 220, 40), cab); a, c = aba([('cabelo da frente', cab)]); o = a.tela()
    def ia2(fn, **d): im = np.array(Image.open(d['img']).convert('RGB')).astype(int); m = np.abs(im - (250, 220, 40)).max(2) < 60; import scipy.ndimage as ni; l, n = ni.label(m); k = [q for q in range(1, n + 1) if .6 < np.ptp(np.nonzero(l == q)[0]) / max(1, np.ptp(np.nonzero(l == q)[1])) < 1.6]; f = d['sai'] + '0.png'; Image.fromarray((np.isin(l, k) * 255).astype(np.uint8)).save(f); return dict(r=[dict(nota=.9, m=f)] if k else [])
    assert a.enfeites(ia2, c, {'star hair ornament': .6}) is c      # mecha de outra cor nao e enfeite
def nome():
    assert nomes.melhora('pedaço solto', {'ghost': .28, 'lollipop': .2}, {'teruterubouzu': .99, 'food': .6}) == 'fantasma'; assert nomes.melhora('pedaço solto', {}, {'teruterubouzu': .99}) == 'pedaço solto'
quais = sys.argv[1:] or ['pernas', 'expulsa', 'agrega', 'enfeites', 'nome', 'espalhada']; ruim = 0
for q in quais:
    try: globals()[q](); print(q, 'OK')
    except Exception as e: import traceback; ruim = 1; print(q, 'FALHOU', repr(e)[:300], traceback.format_exc().splitlines()[-3][:200])
print('OK' if not ruim else 'FALHOU'); sys.exit(ruim)
