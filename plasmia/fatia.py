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
    if re.search(r'\b(tecido|manga|mangas|pano|roupa|luva|meia|meias|calça|legging)\b', o):
        manga = 'junto' if re.search(r'\bjunt[oa]s?\b|(faz|faça|fazendo|fazer) parte|não (separ|divid)|sem separar|grudad', o) else 'separa' if re.search(r'separ|divid|à parte|solt[oa]|outra camada|tir[ae]', o) else None
    if 'manga' in ps: ps.remove('manga'); manga = 'separa'
    if not ps and membro: ps = list(MEMBRO[membro])
    if membro is None and any(p in MEMBRO['braço'] for p in ps): membro = 'braço'
    if membro is None and any(p in MEMBRO['perna'] for p in ps): membro = 'perna'
    inteira = [k for k in dict.fromkeys(SIN.get(w) for w in re.findall(r'[\wçãé-]+', o)) if k and k != 'manga'] if re.search(r'inteir|complet|embaixo|em baixo|escondid|por baixo|tampad|cobert', o) else []
    return dict(membro=membro if membro and set(ps) <= set(MEMBRO[membro]) else None, partes=ps, manga=manga, inteira=inteira)

def _geo(m, ini, muro=None, custo=False):
    """Distancia andando por dentro da peca, a partir de ini. muro = linhas do desenho: o caminho so atravessa se nao tiver volta (o braco dobrado encosta nele mesmo)."""
    import heapq; H, W = m.shape; c0 = np.full((H, W), np.inf); d = np.full((H, W), np.inf); q = []; p = np.ones((H, W)) if muro is None else 1 + 40. * muro
    for y, x in zip(*np.nonzero(ini & m)): c0[y, x] = d[y, x] = 0; q.append((0., y, x))
    heapq.heapify(q); V = [(a, b, (a * a + b * b) ** .5) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while q:
        v, y, x = heapq.heappop(q)
        if v > c0[y, x]: continue
        for a, b, c in V:
            i, j = y + a, x + b
            if 0 <= i < H and 0 <= j < W and m[i, j] and v + c * p[i, j] < c0[i, j]: c0[i, j] = v + c * p[i, j]; d[i, j] = d[y, x] + c; heapq.heappush(q, (c0[i, j], i, j))
    return c0 if custo else d
def linhas(a):
    """Traco escuro e fino por dentro da peca (contorno de uma parte na frente da outra)."""
    y = a[..., :3].astype(np.float32).max(2); m = a[..., 3] > 60; g = max(3, round(max(np.ptp(q) for q in np.nonzero(m)) / 45)) | 1
    f = cv2.morphologyEx(np.where(m, y, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, np.ones((g, g), np.uint8)); return m & (f > 45) & (y < 120) & ni.binary_erosion(m, E8, 2)
def beira_pele(pl, m):
    """Divisa entre a pele e o tecido: tambem separa a manga do antebraco dobrado por cima dela."""
    p = ni.binary_opening(ni.binary_closing(pl, E8, 2), E8, 2); return ni.binary_dilation(p, E8, 2) & ~p & m
def eixo(m, ponta=None, corpo=None, lado=170, muro=None):
    """Linha do meio do membro, da raiz ate a ponta: (dist por pixel a partir da raiz, pontos do meio, larguras, escala). ponta = mascara da mao; corpo = (x, y) do tronco."""
    e = min(1, lado / max(m.shape)); t = (max(2, round(m.shape[1] * e)), max(2, round(m.shape[0] * e))); p = cv2.resize(m.astype(np.float32), t, interpolation=cv2.INTER_AREA) > .4; l, n = ni.label(p, E8)
    if not n: return None
    k = 1                                                      # pedacos soltos entram na mesma linha
    while n > 1 and k < 12: q = ni.binary_closing(np.pad(p, k), E8, k)[k:-k, k:-k] | p; n = ni.label(q, E8)[1]; k += 2
    p = q if k > 1 else p; l, n = ni.label(p, E8); p = l == 1 + np.argmax(np.bincount(l.ravel())[1:]); g0 = np.zeros_like(p); ys, xs = np.nonzero(p); g0[ys[0], xs[0]] = True
    def fim(d): z = np.where(np.isfinite(d), d, -1); return np.unravel_index(z.argmax(), z.shape)
    v = dobrado(m, ponta, corpo, muro) if muro is not None else None
    if v is not None: return v
    mu = None
    a = fim(_geo(p, g0, mu)); g = np.zeros_like(p); g[a] = True; b = fim(_geo(p, g, mu)); longe = lambda c, z: np.hypot(c[0] - z[0], c[1] - z[1])
    if corpo is not None: c = (corpo[1] * e, corpo[0] * e); a, b = (a, b) if longe(a, c) < longe(b, c) else (b, a)
    elif ponta is not None and ponta.any(): c = np.argwhere(ponta).mean(0) * e; a, b = (a, b) if longe(a, c) > longe(b, c) else (b, a)
    elif a[0] > b[0]: a, b = b, a
    g[:] = False; g[a] = True; d = _geo(p, ni.binary_dilation(g, E8, 2) & p, mu); tot = d[np.isfinite(d)].max(); N = 24; f = tot / N; ms, lg = [], []
    for i in range(N):
        z = p & (d >= i * f) & (d < (i + 1) * f)
        if z.any(): ms.append(np.argwhere(z).mean(0)); lg.append(z.sum() / f)
    ms = ni.gaussian_filter1d(np.array(ms), 1.2, axis=0); d[~np.isfinite(d)] = 0; dist = ni.distance_transform_edt(~p, return_distances=False, return_indices=True); d = d[tuple(dist)]
    return cv2.resize(d.astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR) / tot, ms[:, ::-1] / e, np.array(lg) / e, e
def dobrado(m, ponta, corpo, muro, lado=170):
    """Membro dobrado e encostado nele mesmo (mao na cintura): andar por dentro pega atalho. Aqui valem tres pontos, ombro, cotovelo e mao. None = nao e o caso."""
    if corpo is None or not m.any(): return None
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(0, ys.min() - 4), ys.max() + 5, max(0, xs.min() - 4), xs.max() + 5
    if max(y1 - y0, x1 - x0) < .8 * max(m.shape):              # so o recorte da peca: na tela inteira a barra da manga sumia na reducao
        k = np.s_[y0:y1, x0:x1]; r = dobrado(m[k], None if ponta is None else ponta[k], (corpo[0] - x0, corpo[1] - y0), muro[k], lado)
        if r is None: return None
        G = np.zeros(m.shape, np.float32); G[k] = r[0]; return G, r[1] + [x0, y0], r[2], r[3]
    r = eixo(m, ponta, corpo, lado)
    if r is None: return None
    d, _, _, e = r; tam = (max(2, round(m.shape[1] * e)), max(2, round(m.shape[0] * e))); red = lambda z: cv2.resize(z.astype(np.float32), tam, interpolation=cv2.INTER_AREA); p = red(m) > .4; D = cv2.resize(d, tam); ys, xs = np.nonzero(p); P = np.stack([xs, ys], 1).astype(float); v = D[ys, xs]
    if len(P) < 80: return None
    A = P[v <= max(.1, np.sort(v)[20])].mean(0); B = P[v >= min(.97, np.sort(v)[-12])].mean(0); u = (B - A) / (np.linalg.norm(B - A) + 1e-6); h = np.abs((P - A) @ np.array([-u[1], u[0]]))
    if ponta is not None and (ponta & m).any(): C = np.argwhere(ponta & m).mean(0)[::-1] * e
    else: C = P[h >= np.percentile(h, 98.5)].mean(0)
    def perto(X): z = np.zeros_like(p); i = np.argmin(((P - X) ** 2).sum(1)); z[ys[i], xs[i]] = True; return z
    ga, gb = _geo(p, perto(A)), _geo(p, perto(B)); q3 = perto(P[np.argmin(((P - P[h >= np.percentile(h, 98.5)].mean(0)) ** 2).sum(1))])
    if ga[q3][0] + gb[q3][0] < 1.2 * ga[perto(B)][0]: return None      # o canto fica no caminho entre as pontas: e so um cotovelo comum
    co = np.array(corpo, float) * e; mao_em_A = np.linalg.norm(C - A) and (np.linalg.norm(np.argwhere(ponta & m).mean(0)[::-1] * e - A) < .2 * np.linalg.norm(B - A) if ponta is not None and (ponta & m).any() else np.linalg.norm(C - co) < .8 * np.linalg.norm(A - co))
    if mao_em_A: A, C = (P[h >= np.percentile(h, 98.5)].mean(0) if ponta is not None and (ponta & m).any() else C), A      # o fim do caminho era o pulso: o ombro e o que fica mais perto do corpo
    cx = corpo[0] * e
    if np.linalg.norm(C - B) < .25 * np.linalg.norm(B - A) or abs(B[0] - cx) < abs(C[0] - cx) + .15 * np.linalg.norm(B - A): return None      # a ponta mais longe e a propria mao: o caminho normal serve
    a1, a2 = A - B, C - B; n1, n2 = np.linalg.norm(a1), np.linalg.norm(a2); ang = np.degrees(np.arccos(np.clip(a1 @ a2 / (n1 * n2 + 1e-6), -1, 1)))
    if ang > 75 or min(n1, n2) < .42 * max(n1, n2): return None
    g = max(2, round(.05 * n1)); mu = red(muro) > .22; k0 = lambda X, f: np.array([B + (X - B) * q for q in np.linspace(f, .9, 40)]); se = []
    for X in (A, C):
        z = np.zeros_like(p)
        for x, y in k0(X, .35): z[int(np.clip(round(y), 0, tam[1] - 1)), int(np.clip(round(x), 0, tam[0] - 1))] = True
        se.append(ni.binary_dilation(z, E8, g) & p)
    c1, c2 = (_geo(p, z, mu, True) for z in se)
    if not np.isfinite(c1[p]).any() or not np.isfinite(c2[p]).any(): return None
    baixo = c2 < c1; Y, X = np.mgrid[:tam[1], :tam[0]]; Q = np.stack([X, Y], 2) - B; t1 = np.clip((Q @ a1) / n1 ** 2, 0, 1); t2 = np.clip((Q @ a2) / n2 ** 2, 0, 1); k = n1 / (n1 + n2); f = np.where(baixo, k + (1 - k) * t2 + 1e-3, k * (1 - t1)); f[~p] = 0; iy, ix = ni.distance_transform_edt(~p, return_distances=False, return_indices=True); f = f[iy, ix]; N = 24; ms, lg = [], []
    for i in range(N):
        q = (i + .5) / N; ms.append(B + a1 * (1 - q / k) if q < k else B + a2 * (q - k) / (1 - k)); z = p & (f >= i / N) & (f < (i + 1) / N); lg.append(z.sum() / ((n1 + n2) / N))
    G = cv2.resize(f.astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR); Bx = cv2.resize(ni.gaussian_filter(baixo[iy, ix].astype(np.float32), .7), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_CUBIC) > .5; G = np.where(Bx, np.maximum(G, k + 1e-3), np.minimum(G, k)); return G, np.array(ms) / e, np.array(lg) / e, e
def dobra(ms, de=.25, ate=.75):
    """Onde o membro dobra (cotovelo, joelho), de 0 a 1. Esticado = no meio."""
    N = len(ms); r = max(2, N // 5); v = []
    for i in range(N):
        if not de * N <= i <= ate * N or i < r or i + r >= N: v.append(0.); continue
        a, b = ms[i] - ms[i - r], ms[i + r] - ms[i]; v.append(float(np.degrees(np.arccos(np.clip((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6), -1, 1)))))
    i = int(np.argmax(v)); return ((i + .5) / N, v[i]) if v[i] > 22 else ((de + ate) / 2, v[i])
def corta(m, membro, partes, ponta=None, corpo=None, muro=None):
    """Rotulos por pixel (1 = da raiz) na ordem do membro, e as juntas [(centro, raio)]. Sem a mao achada, ela nao e chutada."""
    r = eixo(m, ponta, corpo, muro=muro)
    if r is None: return None
    d, ms, lg, _ = r; todas = MEMBRO[membro]; N = len(ms); pulso = 1.
    if ponta is not None and ponta.any(): pulso = float(np.percentile(d[ponta & m], 8)) if (ponta & m).any() else 1.
    curva = dobrado(m, ponta, corpo, muro) if muro is not None else None
    if curva is not None: n1, n2 = (np.linalg.norm(ms[i] - ms[j]) for i, j in ((0, 1), (-1, -2))); f = 1 / N; q = int(np.argmax([np.linalg.norm(ms[i] - ms[0]) + np.linalg.norm(ms[i] - ms[-1]) for i in range(N)])); s_ = np.sort(np.unique(d[m])); j = int(np.argmax(np.diff(s_) * (np.abs((s_[1:] + s_[:-1]) / 2 - (q + .5) / N) < 3 * f))) if len(s_) > 1 else 0; k, grau = float(s_[j]) + 1e-4 if len(s_) else .5, 90.
    else: k, grau = dobra(ms[:max(6, int(round(N * pulso)))]); k *= pulso
    R = np.ones(m.shape, int); junta = []
    if {todas[0], todas[1]} <= set(partes):                   # perto da dobra o corte segue a bissetriz: cada pixel vai pro lado da linha do meio mais perto dele
        ks = (np.arange(N) + .5) / N; fino = np.linspace(ks[0], ks[-1], 6 * N); L = np.stack([np.interp(fino, ks, ms[:, j]) for j in (0, 1)], 1); yy, xx = np.nonzero(m & (np.abs(d - k) < .2)); lado = np.zeros(len(yy), bool); usa = np.abs(fino - k) < .3
        for i0 in range(0, len(yy), 60000): s_ = slice(i0, i0 + 60000); lado[s_] = fino[usa][((xx[s_, None] - L[usa, 0]) ** 2 + (yy[s_, None] - L[usa, 1]) ** 2).argmin(1)] > k
        R[d > k] = 2
        if curva is None: R[yy, xx] = 1 + lado
        i = min(N - 1, int(k * N)); junta.append((1, 2, ms[i], .55 * float(np.median(lg[max(0, i - 1):i + 2]))))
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
def qual_mao(m, achadas, corpo, pele_=None, muro=None):
    """A mao e a que fica na ponta de longe do ombro. Pele do ombro que a busca chamou de mao nao passa."""
    r = eixo(m, None, corpo, muro=muro)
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
def pe_inteiro(m, z, corpo, muro=None):
    """A busca as vezes so ve a sola. O pe comeca no tornozelo, onde a perna e mais fina."""
    if z is not None and z.sum() > .06 * m.sum(): return z
    r = eixo(m, None, corpo, muro=muro)
    if r is None: return z
    d, _, lg, _ = r; N = len(lg); w = ni.gaussian_filter1d(lg, .8); a, b = int(N * .6), int(N * .92); i = a + int(np.argmin(w[a:b])); depois = w[i + 1:]
    if not len(depois) or depois.max() < 1.06 * w[i]: return z      # nao alarga depois: a perna acaba antes do pe
    p = m & (d > (i + .5) / N); return p if .02 * m.sum() < p.sum() < .4 * m.sum() else z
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
def cor_media(a, z): return np.median(cv2.cvtColor(a[z][:, :3][None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0], 0)
