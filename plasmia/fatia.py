"""Divide uma peca ja recortada em partes (braco, antebraco, mao, manga). So reparte os pixels do desenho; na junta, a parte de tras repete os pixels do proprio desenho, pra poder girar sem abrir buraco."""
import re, numpy as np, cv2, scipy.ndimage as ni
E8 = np.ones((3, 3))
MEMBRO = {'braço': ('braço', 'antebraço', 'mão'), 'perna': ('coxa', 'canela', 'pé')}
SIN = {'braço': 'braço braco ombro biceps', 'antebraço': 'antebraço antebraco ante-braço cotovelo', 'mão': 'mão mao mãos maos dedos dedo', 'coxa': 'coxa', 'canela': 'canela panturrilha batata', 'pé': 'pé pe sapato bota tênis tenis', 'manga': 'manga mangas tecido pano roupa luva'}
SIN = {w: k for k, v in SIN.items() for w in v.split()}
def pedido(nome, partes='', obs=''):
    """Entende o que foi escrito. Devolve dict(membro, partes, manga, inteira): manga = 'separa', 'junto' ou None; inteira = quem deve sair completo por baixo."""
    n = nome.lower(); membro = 'braço' if re.match(r'(braço|mão|manga|luva)', n) else 'perna' if re.match(r'(perna|meia|calça|coxa)', n) else None; o = ' ' + obs.lower().strip() + ' '
    ps = [re.sub(r'^(o|a|os|as|em|no|na) ', '', p.strip().lower()) for p in re.split(r'[,;/+\n]| e ', partes) if p.strip()]; ps = list(dict.fromkeys(SIN.get(p, p) for p in ps)); manga = None
    if re.search(r'\b(tecido|manga|mangas|pano|roupa|luva)\b', o):
        manga = 'junto' if re.search(r'\bjunt[oa]s?\b|(faz|faça|fazendo|fazer) parte|não (separ|divid)|sem separar|grudad', o) else 'separa' if re.search(r'separ|divid|à parte|solt[oa]|outra camada|tir[ae]', o) else None
    if 'manga' in ps: ps.remove('manga'); manga = 'separa'
    if not ps and membro: ps = list(MEMBRO[membro])
    if membro is None and any(p in MEMBRO['braço'] for p in ps): membro = 'braço'
    if membro is None and any(p in MEMBRO['perna'] for p in ps): membro = 'perna'
    inteira = [k for k in dict.fromkeys(SIN.get(w) for w in re.findall(r'[\wçãé-]+', o)) if k and k != 'manga'] if re.search(r'inteir|complet|embaixo|em baixo|escondid|por baixo|tampad|cobert', o) else []
    return dict(membro=membro if membro and set(ps) <= set(MEMBRO[membro]) else None, partes=ps, manga=manga, inteira=inteira)

def _geo(m, ini):
    """Distancia andando por dentro da peca, a partir de ini."""
    import heapq; H, W = m.shape; d = np.full((H, W), np.inf); q = []
    for y, x in zip(*np.nonzero(ini & m)): d[y, x] = 0; q.append((0., y, x))
    heapq.heapify(q); V = [(a, b, (a * a + b * b) ** .5) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while q:
        v, y, x = heapq.heappop(q)
        if v > d[y, x]: continue
        for a, b, c in V:
            i, j = y + a, x + b
            if 0 <= i < H and 0 <= j < W and m[i, j] and v + c < d[i, j]: d[i, j] = v + c; heapq.heappush(q, (v + c, i, j))
    return d
def eixo(m, ponta=None, corpo=None, lado=170):
    """Linha do meio do membro, da raiz ate a ponta: (dist por pixel a partir da raiz, pontos do meio, larguras, escala). ponta = mascara da mao; corpo = (x, y) do tronco."""
    e = min(1, lado / max(m.shape)); t = (max(2, round(m.shape[1] * e)), max(2, round(m.shape[0] * e))); p = cv2.resize(m.astype(np.float32), t, interpolation=cv2.INTER_AREA) > .4; l, n = ni.label(p, E8)
    if not n: return None
    k = 1                                                      # pedacos soltos entram na mesma linha
    while n > 1 and k < 12: q = ni.binary_closing(np.pad(p, k), E8, k)[k:-k, k:-k] | p; n = ni.label(q, E8)[1]; k += 2
    p = q if k > 1 else p; l, n = ni.label(p, E8); p = l == 1 + np.argmax(np.bincount(l.ravel())[1:]); g0 = np.zeros_like(p); ys, xs = np.nonzero(p); g0[ys[0], xs[0]] = True
    def fim(d): z = np.where(np.isfinite(d), d, -1); return np.unravel_index(z.argmax(), z.shape)
    a = fim(_geo(p, g0)); g = np.zeros_like(p); g[a] = True; b = fim(_geo(p, g)); longe = lambda c, z: np.hypot(c[0] - z[0], c[1] - z[1])
    if corpo is not None: c = (corpo[1] * e, corpo[0] * e); a, b = (a, b) if longe(a, c) < longe(b, c) else (b, a)
    elif ponta is not None and ponta.any(): c = np.argwhere(ponta).mean(0) * e; a, b = (a, b) if longe(a, c) > longe(b, c) else (b, a)
    elif a[0] > b[0]: a, b = b, a
    g[:] = False; g[a] = True; d = _geo(p, ni.binary_dilation(g, E8, 2) & p); tot = d[np.isfinite(d)].max(); N = 24; f = tot / N; ms, lg = [], []
    for i in range(N):
        z = p & (d >= i * f) & (d < (i + 1) * f)
        if z.any(): ms.append(np.argwhere(z).mean(0)); lg.append(z.sum() / f)
    ms = ni.gaussian_filter1d(np.array(ms), 1.2, axis=0); d[~np.isfinite(d)] = 0; dist = ni.distance_transform_edt(~p, return_distances=False, return_indices=True); d = d[tuple(dist)]
    return cv2.resize(d.astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR) / tot, ms[:, ::-1] / e, np.array(lg) / e, e
def dobra(ms, de=.25, ate=.75):
    """Onde o membro dobra (cotovelo, joelho), de 0 a 1. Esticado = no meio."""
    N = len(ms); r = max(2, N // 5); v = []
    for i in range(N):
        if not de * N <= i <= ate * N or i < r or i + r >= N: v.append(0.); continue
        a, b = ms[i] - ms[i - r], ms[i + r] - ms[i]; v.append(float(np.degrees(np.arccos(np.clip((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6), -1, 1)))))
    i = int(np.argmax(v)); return ((i + .5) / N, v[i]) if v[i] > 22 else ((de + ate) / 2, v[i])
def corta(m, membro, partes, ponta=None, corpo=None):
    """Rotulos por pixel (1 = da raiz) na ordem do membro, e as juntas [(centro, raio)]. Sem a mao achada, ela nao e chutada."""
    r = eixo(m, ponta, corpo)
    if r is None: return None
    d, ms, lg, _ = r; todas = MEMBRO[membro]; N = len(ms); pulso = 1.
    if ponta is not None and ponta.any(): pulso = float(np.percentile(d[ponta & m], 8)) if (ponta & m).any() else 1.
    k, grau = dobra(ms[:max(6, int(round(N * pulso)))]); k *= pulso; R = np.ones(m.shape, int); junta = []
    if {todas[0], todas[1]} <= set(partes):                   # perto da dobra o corte segue a bissetriz: cada pixel vai pro lado da linha do meio mais perto dele
        ks = (np.arange(N) + .5) / N; fino = np.linspace(ks[0], ks[-1], 6 * N); L = np.stack([np.interp(fino, ks, ms[:, j]) for j in (0, 1)], 1); yy, xx = np.nonzero(m & (np.abs(d - k) < .2)); lado = np.zeros(len(yy), bool); usa = np.abs(fino - k) < .3
        for i0 in range(0, len(yy), 60000): s_ = slice(i0, i0 + 60000); lado[s_] = fino[usa][((xx[s_, None] - L[usa, 0]) ** 2 + (yy[s_, None] - L[usa, 1]) ** 2).argmin(1)] > k
        R[d > k] = 2; R[yy, xx] = 1 + lado; i = min(N - 1, int(k * N)); junta.append((1, 2, ms[i], .55 * float(np.median(lg[max(0, i - 1):i + 2]))))
    elif todas[1] in partes and todas[0] not in partes: R[:] = 2
    if todas[2] in partes and ponta is not None and ponta.any(): R[ponta & m] = 3; i = min(N - 1, int(pulso * N)); junta.append((2 if (R == 2).any() else 1, 3, ms[i], .5 * float(np.median(lg[max(0, i - 1):i + 2]))))
    R[~m] = 0; return R, junta, grau
def emenda(a, R, tras, frente, centro, raio):
    """Peca de tras com a junta redonda: os pixels do proprio desenho que ficam embaixo da peca da frente."""
    yy, xx = np.ogrid[:R.shape[0], :R.shape[1]]; o = a.copy(); fica = (R == tras) | (R == frente) & (np.hypot(yy - centro[1], xx - centro[0]) <= raio) & (a[..., 3] > 250); o[~fica] = 0; return o
def pele(a, rosto):
    """Onde a peca e pele, pela cor do rosto do proprio personagem. Linha e sombra pequena ficam com o vizinho."""
    lab = lambda x: cv2.cvtColor((x[..., :3].astype(np.float32) / 255), cv2.COLOR_RGB2LAB); s = rosto[..., 3] > 250; m = a[..., 3] > 60
    if s.sum() < 200 or not m.any(): return np.zeros_like(m)
    v = lab(rosto)[s][::max(1, int(s.sum()) // 6000)]; v = v[v[:, 0] >= np.percentile(v[:, 0], 8)]; _, k, c = cv2.kmeans(v, 5, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS); c = c[np.bincount(k.ravel(), minlength=5) > .06 * len(v)]
    L = lab(a); w = np.array([.35, 1, 1], np.float32); d = np.min([np.linalg.norm((L - x) * w, axis=2) for x in c], 0); lado = max(np.ptp(q) for q in np.nonzero(m)); g = max(1, round(lado / 220))
    p = ni.binary_opening(m & (d < 6.5), E8, g); q = ni.binary_opening(m & (d > 8.5), E8, g)
    if not p.any() or not q.any(): return m & p.any()
    p = m & (ni.distance_transform_edt(~p) < ni.distance_transform_edt(~q))
    for z in (p, m & ~p):                                      # ilhota pequena muda de lado
        l, n = ni.label(z, E8); t = np.bincount(l.ravel()); t[0] = 0; p ^= (t < .004 * m.sum())[l] & (l > 0)
    return p
def qual_mao(m, achadas, corpo, pele_=None):
    """A mao e a que fica na ponta de longe do ombro. Pele do ombro que a busca chamou de mao nao passa."""
    r = eixo(m, None, corpo)
    if r is None: return None
    d = r[0]; tot = m.sum(); c = [z & m for z in achadas]
    if pele_ is not None:
        l, n = ni.label(ni.binary_dilation(pele_, E8, 3) & m, E8); c2 = [(l == i) & pele_ for i in range(1, n + 1)]
        c2 = [z for z in c2 if z.sum() > 40 and np.percentile(d[z], 95) > .7 and z.sum() < .22 * tot]
    else: c2 = []
    for g in (c, c2):
        g = [z for z in g if 40 < z.sum() < .4 * tot and np.median(d[z]) > .62]
        if g:                                                  # os dedos podem vir soltos: junta os que estao ao lado
            z = max(g, key=lambda z: np.percentile(d[z], 90)); perto = ni.distance_transform_edt(~z) < .14 * max(np.ptp(x) for x in np.nonzero(m)); return np.logical_or.reduce([k for k in g if (k & perto).sum() > .5 * k.sum()] + [k for k in c2 if (k & perto).sum() > .5 * k.sum() and np.median(d[k]) > .5])
    return None
def pulso(m, corpo, dobra_=.5):
    """No membro nu, onde ele e mais fino entre a dobra e a ponta. Devolve a mascara do que vem depois."""
    r = eixo(m, None, corpo)
    if r is None: return None
    d, ms, lg, _ = r; N = len(lg); w = ni.gaussian_filter1d(lg, .8); a, b = int(N * (dobra_ + (1 - dobra_) * .25)), int(N * .9)
    if b - a < 2: return None
    i = a + int(np.argmin(w[a:b])); return m & (d > (i + .5) / N)
def tecido(a, pano, m, g):
    """Acerta a manga: marca pequena longe dela e da pele (tatuagem); linha escura encostada nela e contorno da manga."""
    o = ni.binary_opening(pano, E8, 2 * g); l, n = ni.label(o, E8)
    if n: q = np.bincount(l.ravel()); q[0] = 0; pano = pano & (ni.distance_transform_edt(~(q > .1 * q.max())[l]) < 2.2 * g)
    L = a[..., :3].astype(int).max(2) < 95; return pano | m & L & (ni.distance_transform_edt(~pano) < g)
