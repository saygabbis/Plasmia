"""Iris inteira: o See-through entrega so a parte que aparece, cortada pela palpebra. Aqui ela vira a bolinha toda, e fica presa ao branco do olho (mascara de recorte)."""
import numpy as np, cv2
import scipy.ndimage as ni
E8 = np.ones((3, 3), bool)

def bolinha(m, branco):
    """Elipse (cx, cy, rx, ry) da iris inteira. m = iris que aparece; branco = branco do olho a vista, onde ela nao pode entrar."""
    from scipy.optimize import minimize
    ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; w, h = x1 - x0, y1 - y0; g = max(w, h); k = max(1, g / 56); p = int(.6 * g)
    sl = np.s_[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]; oy, ox = sl[0].start, sl[1].start; M = m[sl].astype(np.float32); B = branco[sl].astype(np.float32); d = (max(2, round(M.shape[1] / k)), max(2, round(M.shape[0] / k))); M, B = (cv2.resize(v, d, interpolation=cv2.INTER_AREA) for v in (M, B)); Y, X = np.mgrid[:d[1], :d[0]]; n = M.sum()
    def custo(v):
        cx, cy, rx, r = v
        if rx < 3 or not .5 < r < 2.2: return 1e6
        e = 1 / (1 + np.exp(np.clip((np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / (rx * r)) ** 2) - 1) * rx / .6, -40, 40))); return (4 * (M * (1 - e)).sum() + 3 * (B * e * (1 - M)).sum() + .3 * (e * (1 - M) * (1 - B)).sum()) / n + 1.2 * max(0, 1.02 - r) ** 2 * 10 + 1.2 * max(0, r - 1.35) ** 2 * 4
    cx, cy = (np.array([x0 + x1, y0 + y1]) / 2 - [ox, oy]) / k; best = min((minimize(custo, (cx + a * w / k, cy + b * h / k, max(w, h / 1.25) / 2 / k * s, 1.15), method='Nelder-Mead', options=dict(maxiter=400)) for a in (-.15, 0, .15) for b in (-.3, 0, .2) for s in (1., 1.15)), key=lambda r: r.fun)
    cx, cy, rx, r = best.x; return (cx + .5) * k + ox - .5, (cy + .5) * k + oy - .5, rx * k, rx * r * k, best.fun

def inteira(iris, branco_im, tampa):
    """(iris completa, branco do olho com a parte de tras da iris, area nova) ou None. tampa = o que esta na frente da iris."""
    a = iris[..., 3]; m = a > 100; l, n = ni.label(m, E8)
    if n > 1: u = np.bincount(l.ravel()); u[0] = 0; m = (u > .15 * u.max())[l]
    if m.sum() < 40: return None
    b = branco_im[..., 3] > 100; vista = b & ~m & ~tampa; cx, cy, rx, ry, nota = bolinha(m & ~tampa if (m & ~tampa).sum() > .5 * m.sum() else m, vista)
    H, W = m.shape; Y, X = np.mgrid[:H, :W]; ro = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2); bola = ro <= 1
    if nota > 1.2 or bola.sum() > 3.2 * m.sum() or (bola & m).sum() < .85 * m.sum(): return None
    z = bola & ~m & ~vista; z &= ni.binary_dilation(ni.binary_opening(z, E8, 1), E8, 2)
    if z.sum() < .03 * m.sum(): return None
    # cor: a media do que esta perto, bem difusa (sem esticar brilho nem reflexo); na beirada, o contorno escuro que ela ja tem
    im = iris.copy(); nu = ni.binary_erosion(m, E8, max(1, round(rx * .06))); nu = nu if nu.sum() > 20 else m; t = iris[..., :3].astype(np.float32); lum = t.sum(2); alto = lum > np.percentile(lum[nu], 80); nu2 = nu & ~alto if (nu & ~alto).sum() > 20 else nu
    cor = np.zeros_like(t); peso = np.zeros(m.shape, np.float32)
    for s, f in ((rx * .22, 1.), (rx * .6, 1e-2), (rx * 2, 1e-4)): g = cv2.GaussianBlur(nu2.astype(np.float32), (0, 0), s) * f; cor += cv2.GaussianBlur(t * nu2[..., None], (0, 0), s) * f; peso += g
    cor /= np.maximum(peso, 1e-9)[..., None]; an = m & (ro > .86) & (ro < 1.02)
    if an.sum() > 15: c = t[an]; esc = c[np.argsort(c.sum(1))[:max(5, len(c) // 3)]].mean(0); f = np.clip((ro - .82) / .12, 0, 1)[..., None]; cor = cor * (1 - f) + np.minimum(esc, cor) * f
    perto = bola | (ro < 1 + 1.5 / min(rx, ry)); perto &= ~vista & (z | ni.binary_dilation(z, E8, 3)); al = np.clip((1 - ro) * min(rx, ry) + .5, 0, 1) * perto; af = a / 255.; novo = af + (1 - af) * al; k = perto & (a < 255) & (novo > 0)      # a iris que ja existe por cima, a parte nova por baixo: sem risco na emenda
    im[k, :3] = np.clip((t[k] * af[k, None] + cor[k] * ((1 - af[k]) * al[k])[:, None]) / novo[k, None], 0, 255); im[..., 3] = np.where(k, novo * 255, a).astype(np.uint8)
    fundo = branco_im.copy(); v = (a > 8) & (branco_im[..., 3] < 255)       # a parte a mostra tem que ter branco por tras, senao a mascara come a iris
    if b.any(): iy, ix = ni.distance_transform_edt(~ni.binary_erosion(b, E8, 1) if ni.binary_erosion(b, E8, 1).any() else ~b, return_distances=False, return_indices=True); fundo[v, :3] = branco_im[iy, ix, :3][v]; fundo[v, 3] = np.where(a[v] > 100, 255, np.maximum(fundo[v, 3], a[v]))
    s_ = max(1., rx * .05); liso = np.clip(cv2.GaussianBlur((ni.binary_closing(np.pad(fundo[..., 3] > 100, 9), E8, 4)[9:-9, 9:-9]).astype(np.float32), (0, 0), s_) * 3 - .6, 0, 1) * 255; soma = (liso > fundo[..., 3]) & ~(b & (branco_im[..., 3] > 250))      # beirada lisa em vez de escadinha
    if b.any(): fundo[soma, :3] = np.where((fundo[soma, 3] > 100)[:, None], fundo[soma, :3], branco_im[iy, ix, :3][soma]); fundo[soma & (tampa | v), 3] = liso[soma & (tampa | v)].astype(np.uint8)
    pinga = (a > 0) & (ro > 1.03) & tampa; im[pinga, 3] = np.minimum(im[pinga, 3], np.clip((1.06 - ro[pinga]) * min(rx, ry) + .5, 0, 1) * 255).astype(np.uint8)      # ponta fora da bolinha, embaixo do cilio
    return im, fundo, z
