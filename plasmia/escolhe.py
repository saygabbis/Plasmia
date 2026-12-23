"""Junta varias rodadas do See-through (768, 1024, 1280): o modelo e o mesmo, mas em cada tamanho ele acerta coisas diferentes. Fica a melhor passada do corpo e a melhor da cabeca, e uma peca so vem de outra rodada quando isso explica melhor o desenho."""
import os, json, numpy as np, cv2
from PIL import Image
import scipy.ndimage as ni
CORPO = ('front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear', 'footwear', 'tail', 'wings', 'objects')
CABECA = ('headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose', 'mouth')
T = 640
def _le(p, t=T):
    a = np.array(Image.open(p).convert('RGBA')).astype(np.float32); al = a[..., 3:] / 255; q = cv2.resize(np.concatenate([a[..., :3] * al, al], 2), (t, t), interpolation=cv2.INTER_AREA); return q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]

DOA = ('neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear', 'footwear', 'tail', 'wings', 'objects', 'headwear')      # o que o modelo do artigo (v0.0.1) pode emprestar; cabelo e olhos ele entrega numa peca so
def sem_repeticao(pasta):
    """O v0.0.1 costuma repetir o sapato na perna: o que e igual ao sapato sai da perna."""
    f, l = f'{pasta}/footwear.png', f'{pasta}/legwear.png'
    if not (os.path.exists(f) and os.path.exists(l)): return False
    F, L = (np.array(Image.open(x).convert('RGBA')) for x in (f, l)); mf, ml = F[..., 3] > 127, L[..., 3] > 127
    igual = mf & ml & (np.abs(F[..., :3].astype(int) - L[..., :3]).mean(2) < 30)
    if mf.sum() < 50 or igual.sum() < .5 * mf.sum(): return False
    g = max(2, L.shape[0] // 250); e = np.ones((3, 3)); L[ni.binary_dilation(ni.binary_closing(igual, e, g) & mf, e, 2)] = 0; m = L[..., 3] > 15; lab, n = ni.label(m, e)
    if n: q = np.bincount(lab.ravel()); q[0] = 0; L[(q < .05 * q.max())[lab]] = 0      # migalha da borda do sapato
    Image.fromarray(L).save(l, compress_level=1); return True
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

def troca(pastas, b, log=print, extra=()):
    """Parte da rodada b e troca uma peca (ou um par que divide a mesma area) quando o conjunto fica melhor. Devolve {peca: rodada}."""
    S, F = _le(pastas[b] + '/src_img.png'); F = F > .5; px = max(1, F.sum()); D = {}
    for k, p in pastas.items():
        for t in CORPO:
            if t == 'head' or k in extra and t not in DOA or not os.path.exists(f'{p}/{t}.png'): continue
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
        op = [(vale(dict(e, **{t: k for t in g})), g, k) for g in [(t,) for t in CORPO if t != 'head'] + pares for k in pastas if any(e[t] != k for t in g) and not (k in extra and any(t not in DOA for t in g))]; v, g, k = max(op, key=lambda x: x[0] - .004 * len(x[1]))
        if v < at + .03 + .004 * len(g): break
        log(f'  {" + ".join(g)}: da rodada {k} ({at:.3f} -> {v:.3f})'); e.update({t: k for t in g}); at = v
    return e

def so_o_chapeu(p):
    """O v0.0.1 poe no chapeu enfeite que esta longe dele (estrela da tranca, laco da vassoura): pedaco pequeno e longe sai."""
    a = np.array(Image.open(p).convert('RGBA')); l, n = ni.label(a[..., 3] > 15, np.ones((3, 3)))
    if n < 2: return
    q = np.bincount(l.ravel()); q[0] = 0; g = q.argmax(); ys, xs = np.nonzero(l == g); tam = max(np.ptp(ys), np.ptp(xs)); perto = ni.distance_transform_edt(l != g); longe = perto > .35 * tam; tira = [i for i in range(1, n + 1) if (q[i] < .25 * q[g] and longe[l == i].all() or q[i] < .1 * q[g] and perto[l == i].min() > .1 * tam)]
    if tira: a[np.isin(l, tira)] = 0; Image.fromarray(a).save(p, compress_level=1)
def so_no_cabelo(p):
    """Drill e coque as vezes saem tambem como chapeu no v0.0.1: o que o cabelo dele mostra igual nao e chapeu."""
    a, b = f'{p}/headwear.png', f'{p}/hair.png'
    if not (os.path.exists(a) and os.path.exists(b)): return
    A, B = (np.array(Image.open(x).convert('RGBA')) for x in (a, b)); e = np.ones((3, 3)); m = A[..., 3] > 15; g = max(1, A.shape[0] // 500); ig = m & (B[..., 3] > 127) & (np.abs(A[..., :3].astype(int) - B[..., :3]).mean(2) < 12)      # copia do mesmo desenho, nao so cor parecida
    if ig.sum() < .1 * max(1, m.sum()): return
    A[ni.binary_dilation(ni.binary_closing(ig, e, 2 * g) & m, e, g)] = 0; l, n = ni.label(A[..., 3] > 15, e); q = np.bincount(l.ravel()); q[0] = 0; par = (B[..., 3] > 127) & (np.abs(A[..., :3].astype(int) - B[..., :3]).mean(2) < 40); q[np.bincount(l.ravel(), par.ravel(), n + 1) > .35 * np.maximum(q, 1)] = 0; fio = ni.binary_opening(l > 0, e, 2 * g); A[~np.isin(l, np.unique(l[fio])) | (q < max(40, .15 * q.max()))[l]] = 0; Image.fromarray(A).save(a, compress_level=1)
def limpa_cabelo(destino, p):
    """O enfeite que veio do v0.0.1 sai do cabelo; no lugar entra o cabelo que ele mesmo desenhou por baixo."""
    H = np.array(Image.open(destino + '/headwear.png').convert('RGBA')); C = np.array(Image.open(p + '/hair.png').convert('RGBA').resize(H.shape[1::-1], Image.LANCZOS)) if os.path.exists(p + '/hair.png') else np.zeros_like(H); e = np.ones((3, 3)); g = max(2, H.shape[0] // 400); m = H[..., 3] > 127
    for t in ('front hair', 'back hair'):
        f = f'{destino}/{t}.png'
        if not os.path.exists(f): continue
        A = np.array(Image.open(f).convert('RGBA')); ig = m & (A[..., 3] > 60) & (np.abs(A[..., :3].astype(int) - H[..., :3]).mean(2) < 32)
        if ig.sum() < .15 * m.sum(): continue
        z = ni.binary_dilation(ni.binary_closing(ig, e, 4 * g) & m, e, 2 * g) & (H[..., 3] > 20); 
        if t == 'front hair': A[z] = np.where(C[..., 3:] > 127, C, 0)[z]
        else:                                                  # atras ninguem ve: so continua a cor do proprio cabelo
            bom = (A[..., 3] > 200) & ~ni.binary_dilation(z, e, g)
            if bom.any(): iy, ix = ni.distance_transform_edt(~bom, return_distances=False, return_indices=True); q = A[iy, ix][..., :3].astype(np.float32); q = np.stack([ni.gaussian_filter(q[..., k], 2 * g) for k in range(3)], 2); A[z, :3] = q[z].round().astype(np.uint8)
        Image.fromarray(A).save(f, compress_level=1)
def perdido(todas, de, b, extra, log=print):
    """Objeto que nenhuma peca escolhida mostra e o v0.0.1 achou (bolsa atras do corpo)."""
    S, F = _le(todas[b] + '/src_img.png'); F = F > .5; tem = np.zeros_like(F)
    for t in CORPO + CABECA:
        f = f'{todas[de.get(t, b)]}/{t}.png'
        if t != 'head' and os.path.exists(f): c, a = _le(f); tem |= (a > .5) & (np.abs(c - S).mean(2) < 26)
    for k, p in extra.items():
        if de.get('objects') == k or not os.path.exists(p + '/objects.png'): continue
        c, a = _le(p + '/objects.png'); m = a > .5; ok = m & F & (np.abs(c - S).mean(2) < 26); f = f'{todas[de.get("objects", b)]}/objects.png'; ja = (_le(f)[1] > .5).sum() if os.path.exists(f) else 0
        if ok.sum() > max(60, .5 * m.sum(), 2 * ja) and (ok & ~tem).sum() > .5 * ok.sum(): log(f'  objects: da rodada {k} ({int(ok.sum())} px que faltavam)'); return {'objects': k}
    return {}
def chapeu(cabeca, extra, log=print):
    """Chapeu que a rodada escolhida perdeu e o v0.0.1 achou."""
    S, F = _le(cabeca + '/src_img.png'); F = F > .5
    def ve(p):
        if not os.path.exists(p + '/headwear.png'): return 0.
        c, a = _le(p + '/headwear.png'); m = a > .5; ok = m & F & (np.abs(c - S).mean(2) < 26); return float(ok.sum()) if ok.sum() > .5 * max(1, m.sum()) else 0.
    v = ve(cabeca); o = {k: ve(p) for k, p in extra.items()}
    if not o: return {}
    k = max(o, key=o.get)
    if o[k] > 60 and v < .35 * o[k]: so_o_chapeu(extra[k] + '/headwear.png'); log(f'  headwear: da rodada {k} ({v:.0f} -> {o[k]:.0f})'); return {'headwear': k}
    return {}
def junta(pastas, destino, res, ampliar, log=print, extra=None):
    """pastas = {tamanho: pasta}. Escreve em destino as pecas escolhidas, todas em res x res. ampliar = funcao que aumenta uma imagem RGB com nitidez."""
    extra = extra or {}; [(sem_repeticao(p), so_no_cabelo(p)) for p in extra.values()]
    os.makedirs(destino, exist_ok=True); nc = {k: nota(p, CORPO) for k, p in pastas.items()}; b = max(pastas, key=lambda k: valor(nc[k])); _, h = _le(pastas[b] + '/head.png'); _, f = _le(pastas[b] + '/front hair.png'); onde = (h > .5) & ~(f > .5)
    nh = {k: nota(p, CABECA, onde if onde.sum() > 50 else None) for k, p in pastas.items()}; c = max(pastas, key=lambda k: valor(nh[k]) + .03 * k / 1280)             # empate vai pro maior: olho e boca tem mais detalhe
    for k in pastas: log(f'  {k}: corpo {nc[k]} = {valor(nc[k]):.3f} | cabeca {nh[k]} = {valor(nh[k]):.3f}')
    log(f'  corpo da rodada {b}, cabeca da rodada {c}'); todas = {**pastas, **extra}; de = troca(todas, b, log, tuple(extra)); de.update(chapeu(pastas[c], extra, log)); de.update(perdido(todas, de, b, extra, log)); g = max(pastas); src = Image.open(pastas[g] + '/src_img.png').convert('RGBA'); (src if src.width == res else src.resize((res, res), Image.LANCZOS)).save(destino + '/src_img.png')
    for k, tags in ((b, CORPO), (c, CABECA)):
        for t in tags:
            p = f'{todas[de.get(t, k)]}/{t}.png'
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
    if de.get('headwear') in extra: limpa_cabelo(destino, extra[de['headwear']])
    return b, c
