"""Junta varias rodadas do See-through (768, 1024, 1280): o modelo e o mesmo, mas em cada tamanho ele acerta coisas diferentes. Fica a melhor passada do corpo e a melhor da cabeca, e uma peca so vem de outra rodada quando isso explica melhor o desenho."""
import os, json, numpy as np, cv2
from PIL import Image
import scipy.ndimage as ni
CORPO = ('front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear', 'footwear', 'tail', 'wings', 'objects')
CABECA = ('headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose', 'mouth')
T = 640
def _le(p, t=T):
    a = np.array(Image.open(p).convert('RGBA')).astype(np.float32); al = a[..., 3:] / 255; q = cv2.resize(np.concatenate([a[..., :3] * al, al], 2), (t, t), interpolation=cv2.INTER_AREA); return q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]

def nota(pasta, tags, onde=None):
    """Quanto do desenho as pecas explicam, em quantas pecas diferentes, e quanto elas inventam."""
    S, F = _le(pasta + '/src_img.png'); F = F > .5; F = F if onde is None else F & onde; px = max(1, F.sum()); melhor = np.full((T, T), 1e3, np.float32); dono = np.full((T, T), -1); inv = 0.; borrado = np.zeros((T, T), np.float32); cheio = 0.
    for i, t in enumerate(tags):
        if t == 'head' or not os.path.exists(f'{pasta}/{t}.png'): continue
        c, a = _le(f'{pasta}/{t}.png'); m = a > .5
        if m.sum() < 12: continue
        d = np.where(m, np.abs(c - S).mean(2), 1e3); bate = (d < 26) & F; borrado += bate
        if t in ('headwear', 'objects', 'wings', 'tail', 'neckwear', 'eyewear', 'earwear') and bate.sum() < .3 * m.sum(): inv += m.sum() / px; continue
        cheio += (m & ~bate).sum() / px                          # o que ela completou por tras das outras
        z = d < melhor; melhor[z] = d[z]; dono[z] = i
    ok = F & (melhor < 26); q = np.bincount(dono[ok], minlength=len(tags)) if ok.any() else np.zeros(len(tags)); n = int((q > .004 * px).sum())
    return dict(explica=round(float(ok.sum() / px), 4), pecas=n, inventa=round(float(min(1, inv)), 3), repete=round(float((borrado > 1.5).sum() / px), 3), escondido=round(float(cheio), 3))
valor = lambda r: r['explica'] + .02 * r['pecas'] - .05 * r['inventa'] - .1 * r['repete']

def troca(pastas, b, log=print):
    """Parte da rodada b e troca uma peca (ou um par que divide a mesma area) quando o conjunto fica melhor. Devolve {peca: rodada}."""
    S, F = _le(pastas[b] + '/src_img.png'); F = F > .5; px = max(1, F.sum()); D = {}
    for k, p in pastas.items():
        for t in CORPO:
            if t == 'head' or not os.path.exists(f'{p}/{t}.png'): continue
            c, a = _le(f'{p}/{t}.png'); m = a > .5
            if m.sum() < 12: continue
            d = np.where(m & F, np.abs(c - S).mean(2), 1e3); q = d < 26
            if t in ('objects', 'wings', 'tail', 'neckwear') and q.sum() < .3 * m.sum(): continue
            D[k, t] = d, m, q
    def acordo(k, t):                                                # as rodadas concordam sobre esta peca? a que destoa costuma ser a errada
        v = [(D[k, t][1] & D[j, t][1]).sum() / max(1, (D[k, t][1] | D[j, t][1]).sum()) for j in pastas if j != k and (j, t) in D]; return float(np.mean(v)) if v else 0.
    A = {x: acordo(*x) for x in D}
    def vale(e):
        ts = [t for t in CORPO if (e[t], t) in D]
        if not ts: return 0.
        d = np.stack([D[e[t], t][0] for t in ts]); i = d.argmin(0); ok = F & (d.min(0) < 26); n = np.bincount(i[ok], minlength=len(ts)); w = n / px
        rep = ((d < 26).sum(0) > 1).sum() / px; return ok.sum() / px + .02 * (w > .004).sum() - .25 * rep + .04 * float(np.mean([A[e[t], t] for t in ts]))
    e = {t: b for t in CORPO}; at = vale(e); pares = [('topwear', 'bottomwear'), ('legwear', 'footwear'), ('front hair', 'back hair'), ('handwear', 'topwear'), ('topwear', 'bottomwear', 'handwear')]
    for _ in range(6):
        op = [(vale(dict(e, **{t: k for t in g})), g, k) for g in [(t,) for t in CORPO if t != 'head'] + pares for k in pastas if any(e[t] != k for t in g)]; v, g, k = max(op, key=lambda x: x[0] - .004 * len(x[1]))
        if v < at + .03 + .004 * len(g): break
        log(f'  {" + ".join(g)}: da rodada {k} ({at:.3f} -> {v:.3f})'); e.update({t: k for t in g}); at = v
    return e

def junta(pastas, destino, res, ampliar, log=print):
    """pastas = {tamanho: pasta}. Escreve em destino as pecas escolhidas, todas em res x res. ampliar = funcao que aumenta uma imagem RGB com nitidez."""
    os.makedirs(destino, exist_ok=True); nc = {k: nota(p, CORPO) for k, p in pastas.items()}; b = max(pastas, key=lambda k: valor(nc[k])); _, h = _le(pastas[b] + '/head.png'); _, f = _le(pastas[b] + '/front hair.png'); onde = (h > .5) & ~(f > .5)
    nh = {k: nota(p, CABECA, onde if onde.sum() > 50 else None) for k, p in pastas.items()}; c = max(pastas, key=lambda k: valor(nh[k]) + .03 * k / 1280)             # empate vai pro maior: olho e boca tem mais detalhe
    for k in pastas: log(f'  {k}: corpo {nc[k]} = {valor(nc[k]):.3f} | cabeca {nh[k]} = {valor(nh[k]):.3f}')
    log(f'  corpo da rodada {b}, cabeca da rodada {c}'); de = troca(pastas, b, log); g = max(pastas); src = Image.open(pastas[g] + '/src_img.png').convert('RGBA'); (src if src.width == res else src.resize((res, res), Image.LANCZOS)).save(destino + '/src_img.png')
    for k, tags in ((b, CORPO), (c, CABECA)):
        for t in tags:
            p = f'{pastas[de.get(t, k)]}/{t}.png'
            if not os.path.exists(p): continue
            im = Image.open(p).convert('RGBA')
            if im.width != res:
                a = np.array(im); m = a[..., 3] > 200
                if not (a[..., 3] > 15).any(): im = im.resize((res, res))
                else:
                    if m.any() and not m.all(): iy, ix = ni.distance_transform_edt(~m, return_distances=False, return_indices=True); a[~m, :3] = a[iy, ix][~m][:, :3]
                    ys, xs = np.nonzero(a[..., 3] > 2); y0, x0, y1, x1 = max(0, ys.min() - 8), max(0, xs.min() - 8), min(a.shape[0], ys.max() + 9), min(a.shape[1], xs.max() + 9); e = res / im.width; X0, Y0, X1, Y1 = (round(v * e) for v in (x0, y0, x1, y1))
                    rgb = ampliar(Image.fromarray(np.ascontiguousarray(a[y0:y1, x0:x1, :3])), (X1 - X0, Y1 - Y0)); al = Image.fromarray(np.ascontiguousarray(a[y0:y1, x0:x1, 3])).resize((X1 - X0, Y1 - Y0), Image.BICUBIC); q = Image.new('RGBA', (res, res)); r = rgb.convert('RGB'); r.putalpha(al); q.paste(r, (X0, Y0)); im = q
            im.save(f'{destino}/{t}.png', compress_level=1)
    return b, c
