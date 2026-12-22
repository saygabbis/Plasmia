"""Conserta a saida do See-through: completa o que ficou vazio, acerta a ordem e separa o cabelo.
Trabalha com camadas do tamanho da tela (H, W, 4), uint8. A lista sai da frente pra tras."""
import numpy as np, cv2
from scipy import ndimage as ni
E8 = np.ones((3, 3), bool); PESO = 5.
CABELO = ('front hair', 'back hair')
# palpite so pra quando o desenho nao mostra quem esta na frente
FRENTE = ['objects', 'headwear', 'eyewear', 'handwear', 'front hair', 'eyebrow', 'eyelash', 'irides', 'eyewhite', 'nose', 'mouth',
          'earwear', 'face', 'ears', 'neckwear', 'topwear', 'neck', 'bottomwear', 'footwear', 'legwear', 'tail', 'back hair', 'wings']
TRACO = ('eyebrow', 'eyelash', 'irides', 'eyewhite', 'nose', 'mouth')
base = lambda n: n[:-2] if n[-2:] in ('-l', '-r') else n

def compoe(cams, H, W):
    """cor premultiplicada, cobertura"""
    c = np.zeros((H, W, 3), np.float32); t = np.ones((H, W), np.float32)
    for l in cams:                                             # da frente pra tras
        a = l['im'][..., 3].astype(np.float32) / 255 * t; c += l['im'][..., :3] * a[..., None]; t -= a
    return c, 1 - t

def _cor(im, m):
    return np.median(im[m][:, :3].astype(np.float32), 0) if m.any() else np.zeros(3)

def preenche(S, F, cams, log=print):
    """Todo pixel da personagem tem que estar em alguma camada."""
    H, W = F.shape; px = F.sum(); A = np.stack([l['im'][..., 3] for l in cams])
    vazio = F & (compoe(cams, H, W)[1] < .6)
    vazio = ni.binary_opening(vazio, E8)
    lab, n = ni.label(vazio, E8); novas = []
    lab8 = lab.astype(np.int32); st = ni.find_objects(lab8)
    dentro = [ni.binary_fill_holes(ni.binary_closing(np.pad(a > 100, 4), E8, 3))[4:-4, 4:-4] for a in A]
    lab_s = cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32)
    cor_c = [np.median(lab_s[a > 200], 0) if (a > 200).any() else None for a in A]
    cab = [i for i, l in enumerate(cams) if l['nome'] in CABELO]
    if cab:                                                    # as duas metades do cabelo dividem a mesma cor
        c = max((a := A[i]).__gt__(200).sum() for i in cab); q = next(i for i in cab if (A[i] > 200).sum() == c)
        for i in cab: cor_c[i] = cor_c[q]
    for k, sl in enumerate(st, 1):
        y0, y1, x0, x1 = max(sl[0].start - 4, 0), sl[0].stop + 4, max(sl[1].start - 4, 0), sl[1].stop + 4
        m = lab8[y0:y1, x0:x1] == k; ar = m.sum()
        if ar < 12: continue
        anel = ni.binary_dilation(m, E8, 3) & ~m; cor = np.median(lab_s[y0:y1, x0:x1][m], 0)
        nota = []
        for i, a in enumerate(A):
            tq = (a[y0:y1, x0:x1][anel] > 60).mean() if anel.any() else 0; dn = dentro[i][y0:y1, x0:x1][m].mean()
            dif = np.linalg.norm(cor - cor_c[i]) if cor_c[i] is not None else 99
            if base(cams[i]['nome']) in TRACO or tq + dn < .05: nota.append((-99, 99, 0, 0)); continue
            nota.append((tq + 1.2 * dn - dif / 60, dif, dn, tq))
        i = max(range(len(nota)), key=lambda i: nota[i][0]); _, dif, dn, tq = nota[i]
        if ar > px * .0012 and dn < .5 and (dif > 38 or tq < .3):           # pedaco grande de outra cor: ganha camada propria
            novas.append((ar, k, (y0, y1, x0, x1))); continue
        if tq + dn < .15 and ar < px * .0012: continue          # sujeira solta
        _poe(S, cams[i]['im'], m, (y0, y1, x0, x1), F)
        if ar > 200: log(f"  completou {cams[i]['nome']}: {ar} px")
    for j, (ar, k, (y0, y1, x0, x1)) in enumerate(sorted(novas, reverse=True), 1):
        im = np.zeros((H, W, 4), np.uint8); _poe(S, im, lab8[y0:y1, x0:x1] == k, (y0, y1, x0, x1), F)
        cams.append(dict(nome=f'extra-{j}', im=im, prof=cams[0]['prof'])); log(f'  camada nova extra-{j}: {ar} px')

def _poe(S, im, m, cx, F):
    y0, y1, x0, x1 = cx; m2 = (cv2.GaussianBlur(ni.binary_dilation(m, E8, 2).astype(np.float32), (0, 0), 3) > .5) | m; m2 = ni.binary_dilation(m2, None, 1) & F[y0:y1, x0:x1]
    r = im[y0:y1, x0:x1]; m2 &= m | (r[..., 3] > 0) | (r[..., 3] == 0)
    r[m2, :3] = S[y0:y1, x0:x1][m2]; r[m2, 3] = 255

def silhueta(S, F, cams):
    """Junta a silhueta com as camadas e tira o fundo liso que sobrou na borda."""
    F = F | (compoe(cams, *F.shape)[1] > .9) if F.mean() < .02 else F.copy()
    b = np.zeros_like(F); b[[0, -1]] = b[:, [0, -1]] = True; b |= ~ni.binary_dilation(F, E8, 6)
    cor = np.median(S[b & ~F].astype(np.float32), 0) if (b & ~F).sum() > 500 else None
    if cor is not None:
        d = np.abs(S.astype(np.float32) - cor).max(2)
        if (d[b & ~F] < 14).mean() > .7:                        # fundo de uma cor so
            liso = d < 16; F |= ~liso & ni.binary_dilation(F, E8, 3)
            F &= ~ni.binary_propagation(~F & liso, mask=liso)
    return F

def perto_de(im, Sf, r=2):
    """Diferenca de cor com o desenho, aceitando que a peca esteja ate r pixels fora do lugar."""
    y = np.nonzero(im[..., 3].max(1) > 127)[0]; x = np.nonzero(im[..., 3].max(0) > 127)[0]; d = np.full(Sf.shape[:2], 1e3, np.float32)
    if not len(y): return d
    y0, y1, x0, x1 = y[0], y[-1] + 1, x[0], x[-1] + 1; p = np.pad(im[y0:y1, x0:x1].astype(np.float32), ((r, r), (r, r), (0, 0))); T = Sf[y0:y1, x0:x1]; h, w = T.shape[:2]; m = np.full((h, w), 1e3, np.float32)
    for a in (0, r, 2 * r):
        for b in (0, r, 2 * r): q = p[a:a + h, b:b + w]; m = np.minimum(m, np.where(q[..., 3] > 127, np.abs(q[..., :3] - T).mean(2), 1e3))
    d[y0:y1, x0:x1] = m; return d

def fantasma(S, F, cams, log=print):
    """Pedaco solto do cabelo quase todo escondido atras do corpo: o modelo chutou."""
    Sf = S.astype(np.float32); al = np.stack([c['im'][..., 3] for c in cams]) > 127; bate = [perto_de(c['im'], Sf) < 26 for c in cams]
    for i, c in enumerate(cams):
        if c['nome'] not in CABELO: continue
        l, n = ni.label(al[i], E8)
        if n < 2: continue
        t = np.bincount(l.ravel()); t[0] = 0; v = al[i] & bate[i] & F & ~np.any([bate[k] for k in range(len(cams)) if k != i and cams[k]['nome'] not in CABELO] or [np.zeros_like(F)], 0)      # so conta onde nenhuma outra peca explica
        for j in np.nonzero((t > 200) & (t < .5 * t.max()))[0]:
            p = l == j
            if (v & p).sum() > .35 * t[j]: continue
            f = ni.binary_dilation(p, E8, 3) & ((l == 0) | p); c['im'][f] = 0; log(f"  {c['nome']}: pedaco escondido inventado, {int(t[j])} px")       # a pontinha que aparece e de outro objeto: volta depois como camada propria

def corrige(S, F, cams, log=print):
    """A base e o See-through puro: a forma das pecas dele nao muda. Onde a montagem mostra a cor errada, em ordem:
    1. a peca de baixo ja explica o desenho -> apara so a beirada da que tampava; 2. e a mesma peca, com outro tom -> acerta a cor no lugar;
    3. ninguem explica (chapeu, oculos, bolsa) -> camada nova, inteira, por cima. Nunca cola uma coisa dentro da outra."""
    H, W = F.shape; Sf = S.astype(np.float32); c, _ = compoe(cams, H, W); px = F.sum(); dif = np.abs(c - Sf); dm = dif.mean(2)
    ruim = ni.binary_opening(F & (dm > 34), E8, 2); perto = F & (ni.uniform_filter(dif.max(2), 3) > 26)
    ruim |= ni.binary_propagation(ruim, mask=ni.binary_opening(perto, E8, 1) | ruim) & ni.binary_dilation(ruim, E8, max(6, round(max(H, W) * .02)))      # vai ate onde o erro acaba, senao sobra mancha da cor errada no meio
    if not ruim.any(): return
    al = np.stack([k['im'][..., 3] for k in cams]) > 127; topo = np.where(al.any(0), al.argmax(0), -1); tr = np.array([base(k['nome']) in TRACO for k in cams])
    # 0. ordem: se quem esta por baixo explica bem mais do que quem tampa, desce quem tampa
    for i in range(len(cams) - 2, -1, -1):
        if tr[i]: continue
        for k in range(i + 1, len(cams)):
            o = al[i] & al[k] & ruim & (topo == i)
            if tr[k] or o.sum() < .02 * al[i].sum() or (cams[i]['nome'], cams[k]['nome']) in (('front hair', 'back hair'), ('face', 'back hair'), ('face', 'neck')) or not (np.abs(cams[k]['im'][o][:, :3].astype(np.float32) - Sf[o]).mean(1) < 24).mean() > .5: continue
            q = cams[:i] + cams[i + 1:k + 1] + [cams[i]] + cams[k + 1:]; e0, e1 = ((F & (np.abs(compoe(z, H, W)[0] - Sf).mean(2) > 30)).sum() for z in (cams, q))
            if e1 < e0 - .3 * o.sum(): log(f"  {cams[i]['nome']} foi pra tras de {cams[k]['nome']}: erro {e0} -> {e1} px"); cams[:] = q; return corrige(S, F, cams, log)
    # 1. aparar: a segunda camada ja tem a cor certa, e o pedaco errado toca a beirada de quem tampa
    cima = []
    for i in range(len(cams) - 1):
        if tr[i]: continue
        z = ruim & (topo == i)
        if not z.any(): continue
        ab = al[i + 1:] & ~tr[i + 1:, None, None]; tem = ab.any(0); q = np.where(tem, ab.argmax(0) + i + 1, -1); ok = np.zeros((H, W), bool)
        for k in np.unique(q[z]):
            if k >= 0: ok |= z & (q == k) & (perto_de(cams[k]['im'], Sf) < 24)
        ok = ni.binary_opening(ok, E8, 1); fora = ~al[i]; l_, n_ = ni.label(ok, E8)
        if not n_: continue
        ar = np.bincount(l_.ravel()); ar[0] = 0; toca = np.zeros(n_ + 1, bool); toca[np.unique(l_[ni.binary_dilation(fora, E8, 2) & ok])] = True; toca[0] = False; lim = max(.02 * al[i].sum(), .0008 * px)      # cada pedaco por si: retalho pequeno na beirada apara; pedaco grande fica inteiro nas duas
        for j in np.nonzero(~toca & (ar > .0008 * px) | toca & (ar > lim))[0]:          # entrelacadas (coxa por baixo da saia, mas na frente do forro): o pedaco da frente vai numa camada propria
            p = l_ == j; k = int(np.bincount(q[p]).argmax()); f = ni.binary_opening(ni.binary_closing(np.pad(p & (q == k), 9), E8, 4)[9:-9, 9:-9] & al[k], E8, 1)
            if f.sum() < .4 * ar[j]: continue
            ja = next((x for x in cima if x[0] == i and x[1]['nome'] == cams[k]['nome'] + '-2'), None); im = np.zeros((H, W, 4), np.uint8) if ja is None else ja[1]['im']; im[f] = cams[k]['im'][f]; d_ = f & (np.abs(im[..., :3].astype(np.float32) - Sf).max(2) < 60); im[d_, :3] = S[d_]
            if ja is None: cima.append((i, dict(cams[k], nome=cams[k]['nome'] + '-2', im=im)))
            ruim &= ~ni.binary_dilation(f, E8, 3); log(f"  {cams[k]['nome']}: a parte da frente de {cams[i]['nome']} em camada propria, {int(f.sum())} px")
        ok = (toca & (ar <= lim))[l_]; a_ = ok.sum()
        if a_ > 20:
            cams[i]['im'][ok, 3] = 0; al[i] &= ~ok; l_, n_ = ni.label(al[i], E8); u = np.bincount(l_.ravel()); mi = np.isin(l_, np.setdiff1d(np.intersect1d(np.nonzero(u < .003 * al[i].sum())[0], l_[ni.binary_dilation(ok, E8, 2)]), [0])); mi |= ni.binary_dilation(ok | mi, E8) & (cams[i]['im'][..., 3] <= 127); cams[i]['im'][mi, 3] = 0; al[i] &= ~mi; ruim &= ~ok; log(f"  aparou {cams[i]['nome']}: {a_} px")
    topo = np.where(al.any(0), al.argmax(0), -1); L = cv2.cvtColor(cv2.GaussianBlur(S, (0, 0), 1), cv2.COLOR_RGB2LAB).astype(np.float32); limpo = F & ~ni.binary_dilation(ruim, E8, 3); prox = np.zeros((H, W), np.float32)
    # 2. mesma peca? compara com as cores que ela ja mostra no desenho
    for i in np.unique(topo[ruim]):
        if i < 0: continue
        z = ruim & (topo == i); v = limpo & (topo == i)
        if v.sum() < 60: prox[z] = 0; continue
        h = np.histogramdd(_cores(L, v, 60000), bins=(16, 24, 24), range=((0, 256),) * 3)[0].astype(np.float32); h = ni.gaussian_filter(h, .7); h /= h.sum(); q = np.clip((L[z] / np.array([16, 256 / 24, 256 / 24])).astype(int), 0, (15, 23, 23)); prox[z] = np.clip(h[q[:, 0], q[:, 1], q[:, 2]] / 1.5e-3, 0, 1)
    sg = max(2., min(H, W) * .004); peso = cv2.GaussianBlur(ruim.astype(np.float32), (0, 0), sg); outro = ruim & (cv2.GaussianBlur(prox * ruim, (0, 0), sg) / np.maximum(peso, 1e-3) < .5)
    lab, n = ni.label(ni.binary_closing(np.pad(outro, 12), E8, 4)[12:-12, 12:-12] & F, E8); novo = np.zeros((H, W), bool); ja = sum(l['nome'].startswith('extra') for l in cams); novas = []
    for k, sl in enumerate(ni.find_objects(lab), 1):
        m = lab[sl] == k; ar = int(m.sum())
        if ar < px * .0015 or ni.distance_transform_edt(np.pad(m, 1)).max() < max(3, min(H, W) * .004): continue       # risco fino e so diferenca de traco
        m = ni.binary_fill_holes(m) & F[sl]; novas.append((int(m.sum()), k, sl, m)); novo[sl] |= m
    z = ruim & ~novo & (topo >= 0)                             # a cor certa, sem mudar a forma
    for i in np.unique(topo[z]):
        if i >= 0 and not tr[i]: q = z & (topo == i); cams[i]['im'][q, :3] = S[q]
    for j, (ar, k, sl, m) in enumerate(sorted(novas, key=lambda x: -x[0]), ja + 1):
        im = np.zeros((H, W, 4), np.uint8); a = cv2.GaussianBlur(np.pad(m, 6).astype(np.float32), (0, 0), 1.2)[6:-6, 6:-6]; m = (a > .5) & F[sl]; im[sl][m, :3] = S[sl][m]; im[sl][..., 3] = m * 255
        cima.append((0, dict(nome=f'extra-{j}', im=im, prof=0))); log(f'  camada nova extra-{j}: {ar} px')
    for i, k in sorted(cima, key=lambda x: -x[0]): cams.insert(i, k)

def ordena(S, cams, log=print):
    """Quem esta na frente e quem explica a cor do desenho onde as duas camadas se cruzam."""
    n = len(cams); Sf = S.astype(np.float32)
    er = [np.abs(l['im'][..., :3].astype(np.float32) - Sf).mean(2) for l in cams]; op = [l['im'][..., 3] > 215 for l in cams]
    P = np.zeros((n, n)); ev = {}                              # P[i,j] > 0: i na frente de j
    for i in range(n):
        for j in range(i + 1, n):
            o = op[i] & op[j]
            if o.sum() < 12: continue
            a, b = er[i][o], er[j][o]; u = (np.minimum(a, b) < 22) & (np.abs(a - b) > 14)
            vi, vj = (u & (a < b)).sum(), (u & (b < a)).sum(); t = vi + vj
            if t >= 12 and abs(vi - vj) / t > .2:
                P[i, j] = (vi - vj) / t * min(1, t / 150) * np.sqrt(t); P[j, i] = -P[i, j]; ev[i, j] = (int(vi), int(vj))
    pos = lambda l: FRENTE.index(base(l['nome']).split('_')[0]) if base(l['nome']).split('_')[0] in FRENTE else -1
    for i in range(n):
        for j in range(n):
            if i != j and P[i, j] == 0: P[i, j] = .02 * np.sign(pos(cams[j]) - pos(cams[i])) + .01 * np.sign(cams[j]['prof'] - cams[i]['prof'])
    nb = [base(l['nome']) for l in cams]                       # traco do rosto nunca fica atras do rosto
    for i in range(n):
        for j in range(n):
            if (nb[i] in TRACO and nb[j] in ('face', 'neck', 'ears', 'back hair', 'topwear')) or \
               (nb[i], nb[j]) in (('irides', 'eyewhite'), ('eyelash', 'irides'), ('eyelash', 'eyewhite'), ('front hair', 'back hair'), ('face', 'back hair'), ('face', 'neck')):
                P[i, j] = 1e4; P[j, i] = -1e4
    ini = sorted(range(n), key=lambda i: cams[i]['prof']); o = ini[:]
    nota = lambda o: sum(P[o[a], o[b]] for a in range(n) for b in range(a + 1, n))
    mudou = True
    while mudou:                                               # muda uma camada de lugar enquanto melhorar
        mudou = False
        for a in range(n):
            x = o[a]; r = o[:a] + o[a+1:]; v = [0]
            for q in r: v.append(v[-1] + P[q, x] - P[x, q])
            b = max(range(n), key=lambda k: v[k])
            if v[b] > v[a] + 1e-6: o = r[:b] + [x] + r[b:]; mudou = True
    log('  ordem antes: ' + ', '.join(cams[i]['nome'] for i in ini)); log('  ordem agora: ' + ', '.join(cams[i]['nome'] for i in o))
    return [cams[i] for i in o]

PARES = ('handwear', 'legwear', 'footwear')
def lados(cams, log=print):
    """Braco, meia/perna e sapato que vieram num pedaco so: separa em esquerda e direita quando sao mesmo dois, soltos ou so encostados."""
    fim = []; pes = []
    for c in sorted(cams, key=lambda c: c['nome'] != 'footwear'):          # os sapatos primeiro: cada um mostra qual perna e a dele
        if c['nome'] not in PARES: fim.append(c); continue
        im = c['im']; m = im[..., 3] > 60; tot = m.sum(); lab, n = ni.label(m, E8); t = np.bincount(lab.ravel(), minlength=2)[1:] if n else np.zeros(1); par = None
        if tot < 200: fim.append(c); continue
        o = np.argsort(-t) + 1
        if n > 1 and t[o[1] - 1] > .15 * tot: par = (lab == o[0], lab == o[1]); via = 'soltos'
        else:                                                  # encostados: vai afinando ate virarem dois, e corta pela menor emenda
            ys, xs = np.nonzero(lab == o[0]); sl = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; g = (lab == o[0])[sl]; e = min(1, 300 / max(g.shape)); w, h = max(2, round(g.shape[1] * e)), max(2, round(g.shape[0] * e)); M = cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5; D = ni.distance_transform_edt(np.pad(M, 1))[1:-1, 1:-1]
            def tenta(l2, sep):
                t2 = np.bincount(l2.ravel(), minlength=3)[1:]; q = np.argsort(-t2)[:2] + 1; a, b = l2 == q[0], l2 == q[1]
                if t2[q[1] - 1] < .06 * M.sum() or max(abs(np.nonzero(a)[1].mean() - np.nonzero(b)[1].mean()) / w, abs(np.nonzero(a)[0].mean() - np.nonzero(b)[0].mean()) / h if c['nome'] == 'footwear' else 0) < sep: return None
                G = cv2.resize(relevo(im[sl]), (w, h), interpolation=cv2.INTER_AREA); z, cp, tr = corte_minimo(M, np.clip(G * 1.3, 0, 1), a, b); sz = min(z.sum(), (M & ~z).sum()); nota = cp / max(1, np.sqrt(sz)) / (.55 + .9 * tr); log(f"  {c['nome']}: {sz / M.sum():.2f} do menor lado, emenda {cp:.0f}, traco {tr:.2f}, nota {nota:.2f}")
                if sz < .15 * M.sum() or nota > 1.3: return None
                Z = np.zeros_like(m); Z[sl] = cv2.resize(cv2.GaussianBlur(z.astype(np.float32), (0, 0), .8), g.shape[::-1], interpolation=cv2.INTER_LINEAR) > .5; return Z & m, m & (lab == o[0]) & ~Z
            via = 'encostados'
            for r in np.arange(1, D.max() * .9, 1):
                l2, k = ni.label(D > r, E8)
                if k > 1 and (np.bincount(l2.ravel())[1:] > .06 * M.sum()).sum() > 1: par = tenta(l2, .15); break
            if par is None and c['nome'] != 'handwear':        # coxas cruzadas: as canelas estao separadas, e dali o corte sobe pelo traco
                for y in range(int(.1 * h), int(.75 * h), max(1, h // 60)):
                    l2 = np.zeros((h, w), int); l2[y:], k = ni.label(M[y:], E8)
                    if k > 1 and (np.bincount(l2.ravel())[1:] > .06 * M.sum()).sum() > 1: par = tenta(l2, .1); break
            if par is None and c['nome'] == 'legwear' and len(pes) == 2:         # pernas cruzadas: cada semente e o pedaco que encosta no proprio sapato
                k = max(5, max(m.shape) // 80); s1, s2 = (cv2.resize((ni.binary_dilation(p, E8, k)[sl] & g).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5 for p in pes); du = s1 & s2; s1, s2 = s1 & ~du & M, s2 & ~du & M; yy = np.nonzero(M.any(1))[0]; alto = np.zeros_like(M); alto[yy[0] + int(.05 * len(yy)):yy[0] + int(.22 * len(yy))] = True; esq = np.zeros_like(M); dirr = np.zeros_like(M)
                def sobe(sm):                                  # do sapato pra cima, pelo meio da canela, ate as pernas se juntarem
                    r = sm.copy(); ys = np.nonzero(sm.any(1))[0]
                    if not len(ys): return r
                    y = ys[len(ys) // 2]; x = np.nonzero(sm[y])[0].mean(); lg = None
                    while y > int(.3 * h):
                        l_, n_ = ni.label(M[y]); k_ = l_[int(np.clip(x, 0, w - 1))]
                        if not k_: break
                        xs_ = np.nonzero(l_ == k_)[0]; lg_ = len(xs_)
                        if lg is not None and lg_ > 1.35 * lg: break
                        lg = lg_ if lg is None else .85 * lg + .15 * lg_; x = xs_.mean(); q_ = max(1, lg_ // 4); r[y, xs_[q_]:xs_[-q_ - 1] + 1] = True; y -= 1
                    return r
                s1, s2 = sobe(s1), sobe(s2); du = s1 & s2; s1 &= ~du; s2 &= ~du
                for y in np.nonzero(alto.any(1))[0]:       # e as coxas: a de fora, de cada lado
                    x = np.nonzero(M[y])[0]
                    if len(x) > 6: esq[y, x[len(x) // 12:len(x) // 3]] = True; dirr[y, x[-(len(x) // 3):-(len(x) // 12) or None]] = True
                s1e = np.nonzero(pes[0])[1].mean() < np.nonzero(pes[1])[1].mean(); s1, s2 = (s1 | esq & M, s2 | dirr & M) if s1e else (s1 | dirr & M, s2 | esq & M)
                if min(s1.sum(), s2.sum()) > 5:
                    G = cv2.resize(relevo(im[sl]), (w, h), interpolation=cv2.INTER_AREA); z, cp, tr = corte_minimo(M, np.clip(G * 1.3, 0, 1), s1, s2); sz = min(z.sum(), (M & ~z).sum()); nota = cp / max(1, np.sqrt(sz)) / (.55 + .9 * tr); log(f"  legwear pelos sapatos: {sz / M.sum():.2f} do menor lado, traco {tr:.2f}, nota {nota:.2f}")
                    inteira = lambda p: (lambda c_: c_[1:].max() > .93 * c_[1:].sum())(np.bincount(ni.label(p, E8)[0].ravel(), minlength=2))      # perna em pedacos: corte errado
                    if sz > .1 * M.sum() and nota < 2.6 and tr > .5 and inteira(z) and inteira(M & ~z): Z = np.zeros_like(m); Z[sl] = cv2.resize(cv2.GaussianBlur(z.astype(np.float32), (0, 0), .8), g.shape[::-1], interpolation=cv2.INTER_LINEAR) > .5; par = (Z & m, m & (lab == o[0]) & ~Z)
        if par is None: fim.append(c); continue
        if c['nome'] == 'footwear': pes = list(par)
        da, db = (ni.distance_transform_edt(~p) for p in par); A_ = da <= db
        for _ in range(2):                                     # raspa solta do outro lado do corte volta pra perna em que encosta
            for z in (A_, ~A_):
                l_, n_ = ni.label(m & z, E8); u = np.bincount(l_.ravel()); u[0] = 0; mi = (u < .01 * u.max())[l_] & m & z; A_ = A_ ^ (mi & ni.binary_propagation(mi & ni.binary_dilation(m & ~z & ~mi, E8), mask=mi))
        xa, xb = (np.nonzero(p)[1].mean() for p in par); log(f"  {c['nome']}: dois lados ({via})")
        for z, s_ in ((A_, '-r' if xa < xb else '-l'), (~A_, '-l' if xa < xb else '-r')): y = im.copy(); y[~z] = 0; fim.append(dict(c, nome=c['nome'] + s_, im=y))
    ordem = {c['nome']: i for i, c in enumerate(cams)}; return sorted(fim, key=lambda c: ordem.get(c['nome'], ordem.get(base(c['nome']), 0)))

OBJETO = ('headwear', 'eyewear', 'earwear', 'neckwear', 'objects', 'wings', 'tail')
def _cores(L, m, n=3000):
    p = L[m]; return p[::max(1, len(p) // n)]

def apura(L, m, esc, px=4):
    """Encosta o contorno na divisa de cor: na faixa da borda, cada pixel vai pro lado com que ele mais parece. O traco escuro fica na peca."""
    g = min(px + 2, max(2, int(ni.distance_transform_edt(m).max() * .5))); fora = ni.distance_transform_edt(~m); den = ni.distance_transform_edt(m)
    faixa = (fora <= px) & (den <= px); nuc, lon = den > g, fora > px + 2
    if not nuc.any() or not lon.any(): return m
    a = ni.distance_transform_edt(~nuc, return_distances=False, return_indices=True); b = ni.distance_transform_edt(~lon, return_distances=False, return_indices=True)
    I, O = L[a[0], a[1]], L[b[0], b[1]]; di = np.linalg.norm(L - I, axis=2); do = np.linalg.norm(L - O, axis=2)
    traco = L[..., 0] < np.minimum(I[..., 0], O[..., 0]) - 25; r = np.where(faixa & ~(traco & m), (di < do) & m, m)
    r = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.2) > .5; k, n = ni.label(r, E8)
    if n > 1: t = np.bincount(k.ravel()); t[0] = 0; r = (t > max(30, .01 * t.max()))[k]
    return r if r.sum() > .5 * m.sum() else m

def devolve(S, F, cams, log=print):
    """Pedaco solto volta pra peca dona. So vira camada propria o que e mesmo outro objeto, e inteiro."""
    from scipy.spatial import cKDTree
    H, W = F.shape; L = cv2.cvtColor(cv2.GaussianBlur(S, (0, 0), 1), cv2.COLOR_RGB2LAB).astype(np.float32); px = F.sum(); esc = max(3, round(max(H, W) / 300))
    ex = [c for c in cams if c['nome'].startswith('extra')]; out = [c for c in cams if not c['nome'].startswith('extra')]
    if not ex: return cams
    fundo = np.median(L[~F], 0) if (~F).sum() > 500 and np.percentile(np.abs(L[~F] - np.median(L[~F], 0)).max(1), 80) < 12 else None
    ps = []
    for c in ex:
        m = c['im'][..., 3] > 127
        if m.any(): ps.append(dict(c=c, m=m))
    if fundo is not None:                                      # vao entre as mechas que mostrava o fundo
        for p in ps[:]:
            nuc = ni.binary_erosion(p['m'], E8, 2 * esc); beira = p['m'] & ~ni.binary_erosion(p['m'], E8, 1)   # liso igual ao fundo e encostado nele; roupa branca tem sombra
            if nuc.sum() > 30 and (np.abs(L[nuc] - fundo).max(1) < 3).mean() > .9 and (ni.distance_transform_edt(F)[beira] < 3 * esc).mean() > .25:
                F[p['m']] = False; ps.remove(p); log(f"  era fundo: {p['c']['nome']}")
                for c in out: c['im'][p['m'], 3] = 0
    hist = lambda m: (lambda h: h / max(1, h.sum()))(np.histogramdd(_cores(L, m), bins=(6, 10, 10), range=((0, 256),) * 3)[0])
    for p in ps: p['h'] = hist(p['m'])
    juntou = True
    while juntou:                                              # partes do mesmo objeto (os dois lados dos oculos) viram uma so
        juntou = False
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                a, b = ps[i], ps[j]; d = ni.distance_transform_edt(~a['m'])[b['m']].min(); ig = np.minimum(a['h'], b['h']).sum()
                if (d < 2 * esc and ig > .3) or (d < .2 * max(H, W) and ig > .5):
                    a['m'] |= b['m']; q = b['c']['im'][..., 3] > a['c']['im'][..., 3]; a['c']['im'][q] = b['c']['im'][q]; a['h'] = hist(a['m']); ps.pop(j); juntou = True; break
            if juntou: break
    ficam = []
    for p in sorted(ps, key=lambda p: -p['m'].sum()):
        m = p['m']; ar = m.sum(); topo = np.full((H, W), -1)
        for i in reversed(range(len(out))): topo[out[i]['im'][..., 3] > 127] = i
        dist, (iy, ix) = ni.distance_transform_edt(~m, return_indices=True); dentro, (jy, jx) = ni.distance_transform_edt(m, return_indices=True)
        anel = (dist > esc) & (dist <= 2 * esc) & F; n = max(1, anel.sum()); best = None; mc = _cores(L, m)
        for i in range(len(out)):
            if base(out[i]['nome']).split('_')[0] in TRACO: continue
            a = anel & (topo == i); k = a.sum()
            if k < 8: continue
            d = float(np.median(np.linalg.norm(L[a] - L[iy[a], ix[a]], axis=1)))        # a cor atravessa a divisa sem mudar?
            v = (topo == i) & ~m; pal = float((cKDTree(_cores(L, v, 6000)).query(mc, distance_upper_bound=9)[0] < 9).mean()) if v.sum() > 60 else 0
            nota = .5 * k / n + pal + .5 * np.exp(-d / 18)
            if best is None or nota > best[0]: best = (nota, i, k / n, d, pal)
        pequeno = ar < .004 * px
        log(f"  {p['c']['nome']} {ar} px -> " + (f"{out[best[1]]['nome']} contato {best[2]:.2f} divisa {best[3]:.0f} paleta {best[4]:.2f}" if best else 'ninguem'))
        tapa = np.zeros((H, W), bool)
        for f in out[:best[1]] if best else (): tapa |= f['im'][..., 3] > 127
        if best and (tapa & m).sum() < .15 * ar and (best[3] < 14 or ar < .0012 * px and best[2] > .6 or ar < .0003 * px) and (best[4] > (.62 if ar < .01 * px else .85) and (best[2] > .4 or pequeno) or (ar < .0012 * px and best[4] > .3)):
            i = best[1]; im = out[i]['im']; g = p['c']['im'][..., 3]; q = g > 0
            novo = q & ((im[..., 3] < 255) | m); im[novo, :3] = S[novo]; im[..., 3] = np.maximum(im[..., 3], g)
            for f in out[:i]:                                  # quem tampava estava errado ali: o desenho mostra a dona
                f['im'][m, 3] = 0
        else: ficam.append(p['c'])
    fino = cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in ficam:
        im = c['im']; m = im[..., 3] > 127; q = apura(fino, m, esc); sai = (im[..., 3] > 0) & ~q; topo = np.full((H, W), -1)
        for i in reversed(range(len(out))): topo[out[i]['im'][..., 3] > 0] = i
        falta = sai & F
        if falta.any():                                        # o que saiu da borda vai pra vizinha, senao abre um risco
            lg, k = ni.distance_transform_edt(topo < 0, return_indices=True); solto = falta & ((lg > 3) | ((np.abs(fino - fundo).max(2) < 40) & ni.binary_dilation(~F, E8, 6) if fundo is not None else False)); F &= ~solto; falta &= ~solto; viz = topo[k[0], k[1]]
            for i in np.unique(viz[falta]):
                z = falta & (viz == i)
                if i >= 0: out[i]['im'][z, :3] = S[z]; out[i]['im'][z, 3] = 255
        im[sai] = 0; a = cv2.GaussianBlur(q.astype(np.float32), (0, 0), .7); im[q, 3] = np.clip(a[q] * 2 * 255, 0, 255).astype(np.uint8)
    for j, c in enumerate(ficam, 1): c['nome'] = f'extra-{j}'
    return ficam + out

def migalhas(S, F, cams, log=print):
    """Pontinho solto longe da peca: se aparece no desenho vai pra vizinha que encosta nele; se esta escondido, some."""
    H, W = F.shape; lim = .0002 * F.sum(); topo = np.full((H, W), -1); feitas = 0
    f = S[~F]; fundo = np.median(f, 0) if len(f) > 500 and np.percentile(np.abs(f - np.median(f, 0)).max(1), 80) < 12 else None
    for i in reversed(range(len(cams))): topo[cams[i]['im'][..., 3] > 60] = i
    for i, c in enumerate(cams):
        if base(c['nome']).split('_')[0] in TRACO + ('earwear',): continue
        a = c['im'][..., 3]; lab, n = ni.label(a > 0, E8)
        if n < 2: continue
        t = np.bincount(lab.ravel(), (a > 60).ravel()); t[0] = 0
        if t.max() < 4 * lim: continue
        for k, sl in enumerate(ni.find_objects(lab), 1):
            if t[k] >= lim: continue
            cx = tuple(slice(max(q.start - 3, 0), q.stop + 3) for q in sl); m = lab[cx] == k; tp = topo[cx]; im = c['im'][cx]; vis = m & (tp == i)
            if vis.any():
                v = tp[ni.binary_dilation(m, E8, 2) & ~m]; v = v[(v >= 0) & (v != i)]
                if len(v) < 3 and t[k] < 12: im[m] = 0; feitas += 1; continue      # ponto de poucos pixels nao e desenho
                if len(v) < 3:                                 # estrela, brilho: esta sozinho no desenho mesmo. Resto de fundo sai
                    if fundo is not None and np.abs(np.median(S[cx][vis].astype(np.float32), 0) - fundo).max() < 45: im[m] = 0; F[cx][m] = False; feitas += 1
                    continue
                j = int(np.bincount(v).argmax()); o = cams[j]['im'][cx]; o[vis, :3] = S[cx][vis]; o[vis, 3] = 255; tp[vis] = j
            im[m] = 0; feitas += 1
    log(f'  migalhas: {feitas}'); return cams

def inventado(S, cams, log=print):
    """Objeto que o modelo sonhou: quase nada dele bate com o desenho. Fica so a parte que bate."""
    Sf = S.astype(np.float32)
    for c in cams:
        if base(c['nome']).split('_')[0] not in OBJETO: continue
        m = c['im'][..., 3] > 60; ok = m & (np.abs(c['im'][..., :3] - Sf).mean(2) < 30)
        if m.sum() and ok.sum() < .3 * m.sum():
            ok = ni.binary_opening(ok, E8, 2); ok &= ok.sum() > .05 * m.sum(); log(f"  inventado: {c['nome']} ({ok.sum() / m.sum():.2f} bate)"); c['im'][~ni.binary_dilation(ok, E8, 2)] = 0
    return [c for c in cams if (c['im'][..., 3] > 60).sum() >= 12]

def erro(S, F, cams):
    c, cob = compoe(cams, *F.shape); d = np.abs(c - S.astype(np.float32)).mean(2)
    return dict(fora=float((F & (cob < .6)).sum() / F.sum()), errado=float((F & (d > 30)).sum() / F.sum()))

def _sangra(im, m, livre, px):
    """Estica a peca por baixo da vizinha (cor da borda), pra nao abrir buraco quando mexer."""
    d, (iy, ix) = ni.distance_transform_edt(~m, return_indices=True); z = (d > 0) & (d <= px) & livre
    out = np.zeros_like(im); out[m] = im[m]
    nuc = ni.binary_erosion(m, E8, 5); nuc = nuc if nuc.any() else m   # pega a cor de dentro, nao a linha
    iy, ix = ni.distance_transform_edt(~nuc, return_distances=False, return_indices=True)
    cor = cv2.blur(im[iy, ix][..., :3], (9, 9)); out[z, :3] = cor[z]; out[z, 3] = 255
    return out

def linhas(S, masc=None):
    """Forca de borda 0..1: linha escura do traco + contorno dos segmentos do SAM."""
    L = cv2.cvtColor(S, cv2.COLOR_RGB2LAB)[..., 0]; k = max(9, max(L.shape) // 90) | 1
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    e = np.clip(bh / 70, 0, 1)
    if masc:
        c = np.zeros(L.shape, np.float32)
        for q in masc: c = np.maximum(c, cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
        e = np.maximum(e, .45 * cv2.dilate(c, np.ones((3, 3))))
    return e

def pedacos(E, m, minimo, maximo, exato=False):
    """Divide a mascara m seguindo as linhas; junta vizinhos enquanto a borda entre eles for fraca. 0 = fora."""
    from skimage.segmentation import watershed
    H, W = m.shape; e = min(1, 900 / max(H, W)); w, h = round(W * e), round(H * e)
    M = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0; G = cv2.resize(E, (w, h), interpolation=cv2.INTER_AREA)
    G = cv2.morphologyEx(G, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); ar = M.sum()
    d = cv2.GaussianBlur(ni.distance_transform_edt(M & (G < .28)).astype(np.float32), (0, 0), 1.5)
    pico = (d == ni.maximum_filter(d, 9)) & (d > 1.5); mk, n = ni.label(pico, E8)
    if n < 2: return m.astype(np.int32)
    R = watershed(-d + 12 * G, mk, mask=M); n = R.max()
    A = np.bincount(R.ravel(), minlength=n + 1).astype(float); viz = [dict() for _ in range(n + 1)]
    for a, b, g in ((R[:-1], R[1:], np.maximum(G[:-1], G[1:])), (R[:, :-1], R[:, 1:], np.maximum(G[:, :-1], G[:, 1:]))):
        q = (a != b) & (a > 0) & (b > 0)
        for x, y, f in zip(a[q], b[q], g[q]):
            for u, v in ((x, y), (y, x)): t = viz[u].setdefault(v, [0, 0.]); t[0] += 1; t[1] += f
    dono = np.arange(n + 1); vivos = {i for i in range(1, n + 1) if A[i]}
    while len(vivos) > 1:
        best = None
        for i in vivos:
            for j, (c, f) in viz[i].items():
                if j <= i: continue
                # solda: borda fraca, contato longo em relacao ao tamanho do menor, peca pequena
                x = min(A[i], A[j]); custo = f / c / (.5 + min(1.5, c / np.sqrt(x))) * min(1, (x / (minimo * ar)) ** .7) * (1 + PESO * (A[i] + A[j]) / ar)
                if best is None or custo < best[0]: best = (custo, i, j)
        if best is None: break
        custo, i, j = best
        if len(vivos) <= maximo and (exato or custo > .34): break
        vivos.discard(j); dono[dono == j] = i; A[i] += A[j]
        for k, (c, f) in viz[j].items():
            viz[k].pop(j, None)
            if k != i: t = viz[i].setdefault(k, [0, 0.]); t[0] += c; t[1] += f; viz[k][i] = t
        viz[i].pop(j, None); viz[j] = {}
    R = dono[R]; iy, ix = ni.distance_transform_edt(R == 0, return_distances=False, return_indices=True); R = R[iy, ix]
    B = np.zeros((H, W), np.int32); mx = np.zeros((H, W), np.float32)       # sobe com contorno liso
    for i in vivos:
        p = cv2.GaussianBlur(cv2.resize((R == i).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), max(1, 1 / e)); q = p > mx; B[q] = i; mx[q] = p[q]
    return np.where(m, B, 0)

def cabelo(S, F, cams, masc=None, minimo=.02, maximo=16, log=print):
    """front/back hair -> lados soltos (drills, marias) + mechas."""
    H, W = F.shape; rosto = next((l for l in cams if l['nome'] == 'face'), None)
    cx = np.nonzero(rosto['im'][..., 3] > 100)[1].mean() if rosto is not None else np.nonzero(F)[1].mean()
    E = linhas(S, masc); cob = np.zeros((H, W), bool); sai = []; px = max(10, round(max(H, W) * .012))
    tot = sum((l['im'][..., 3] > 60).sum() for l in cams if l['nome'] in CABELO)
    for l in cams:
        if l['nome'] not in CABELO: sai.append(l); cob |= l['im'][..., 3] > 127; continue
        m = l['im'][..., 3] > 60; lab, n = ni.label(ni.binary_opening(m, E8, 1), E8)
        if not n: sai.append(l); continue
        t = np.bincount(lab.ravel())[1:]; gr = [i + 1 for i in np.argsort(-t) if t[i] > .06 * m.sum()][:6]
        f = np.isin(lab, gr); iy, ix = ni.distance_transform_edt(~f, return_distances=False, return_indices=True); dono = lab[iy, ix]
        for g in gr:
            q = m & (dono == g); im = l['im'].copy(); im[dono != g] = 0
            xs = np.nonzero(q)[1]; nome = l['nome']
            if len(gr) > 1: nome += '-' + ('esq' if xs.mean() < cx else 'dir')
            vis = q & ~cob; R = np.zeros((H, W), np.int32)
            if maximo > 1 and vis.sum() > .002 * F.sum():
                R = pedacos(E, vis, minimo, max(3, round(maximo * q.sum() / tot))); iy, ix = ni.distance_transform_edt(R == 0, return_distances=False, return_indices=True); R = np.where(q, R[iy, ix], 0)
            ids = [i for i in np.unique(R) if i]
            pc = []
            for i in ids + [0]:
                z = q & (R == i)
                if not z.any(): continue
                pc.append(dict(nome=nome + ('_mecha' if len(ids) > 1 else ''), im=im, z=z, prof=l['prof'], a=z.sum()))
            pc.sort(key=lambda p: p['a'])                      # a mecha pequena fica na frente
            frente = np.zeros((H, W), bool)
            for k, p in enumerate(pc):
                z = p.pop('z'); p.pop('a'); p['im'] = _sangra(im, z, frente, px); borda = (im[..., 3] > 0) & ~q & ni.binary_dilation(z, E8, 3)
                p['im'][borda] = im[borda]; frente |= z; sai.append(p)
            log(f"  {nome}: {len(ids)} mechas")
        cob |= m
    vistos = {}
    for l in sai: vistos.setdefault(l['nome'], []).append(l)
    for n, ls in vistos.items():
        if len(ls) > 1:
            for i, l in enumerate(ls, 1): l['nome'] = f'{n}-{i}'
    return sai

def divide(im, n):
    """Uma camada -> n camadas, seguindo as linhas do desenho. Sem linha que chegue, corta no comprido."""
    m = im[..., 3] > 60; H, W = m.shape; n = int(max(2, min(40, n)))
    if m.sum() < 40 * n: raise ValueError('essa camada e pequena demais pra dividir')
    a = im[..., 3:] / 255.; med = np.median(im[m][:, :3], 0); S = (im[..., :3] * a + med * (1 - a)).astype(np.uint8)
    R = pedacos(linhas(S), m, .02, n, True); R[~m] = 0
    ids = [i for i in np.unique(R) if i]
    while len(ids) > n:                                        # fio solto nao conta como parte: vai com a mais perto
        p = min(ids, key=lambda i: (R == i).sum()); z = R == p; o = (R > 0) & ~z; d, k = ni.distance_transform_edt(~o, return_indices=True)
        q = np.argmin(np.where(z, d, np.inf)); y, c = np.unravel_index(q, z.shape); R[z] = R[k[0][y, c], k[1][y, c]]; ids.remove(p)
    while len(ids) < n:                                        # corta o maior pedaco no eixo mais comprido
        g = max(ids, key=lambda i: (R == i).sum()); ys, xs = np.nonzero(R == g); p = np.stack([xs, ys], 1).astype(np.float32); p -= p.mean(0)
        e = p @ np.linalg.eigh(np.cov(p[::max(1, len(p) // 5000)].T))[1][:, 1]; novo = max(ids) + 1
        q = e > np.median(e); R[ys[q], xs[q]] = novo; ids.append(novo)
    iy, ix = ni.distance_transform_edt(R == 0, return_distances=False, return_indices=True); R = np.where(im[..., 3] > 0, R[iy, ix], 0)
    out = []; px = max(6, round(max(H, W) * .008)); frente = np.zeros((H, W), bool)
    for i in sorted(ids, key=lambda i: (R == i).sum()):
        z = R == i; q = _sangra(im, z, frente, px); q[z] = im[z]; frente |= z & m; out.append(q)
    return out

def linhas_de(im):
    a = im[..., 3:] / 255.; m = im[..., 3] > 60; med = np.median(im[m][:, :3], 0); return linhas((im[..., :3] * a + med * (1 - a)).astype(np.uint8))

def mechas(im, maximo=16, minimo=.02, E=None):
    """Cabelo ja separado e completo -> [(lado, camada)], da frente pra tras. As linhas vem da propria peca, sem rosto nem roupa no meio."""
    H, W = im.shape[:2]; m = im[..., 3] > 60; tudo = m.sum(); lab, n = ni.label(ni.binary_opening(m, E8, 1), E8)
    if not n or tudo < 400 or maximo < 2: return [('', im)]
    if E is None: E = linhas_de(im)                            # E = mapa de divisoes da rede de mechas, quando ela esta ligada
    t = np.bincount(lab.ravel())[1:]; gr = [i + 1 for i in np.argsort(-t) if t[i] > .06 * tudo][:6]
    iy, ix = ni.distance_transform_edt(~np.isin(lab, gr), return_distances=False, return_indices=True); dono = lab[iy, ix]
    cx = np.nonzero(m.any(0))[0][[0, -1]].mean(); px = max(10, round(max(H, W) * .012)); out = []
    for g in gr:                                               # pedacos soltos (drills, marias) nunca se misturam
        q = m & (dono == g); parte = im.copy(); parte[dono != g] = 0; lado = '' if len(gr) < 2 else ' esquerda' if np.nonzero(q)[1].mean() < cx else ' direita'
        R = pedacos(E, q, minimo, max(2, round(maximo * q.sum() / tudo)))
        iy, ix = ni.distance_transform_edt(R == 0, return_distances=False, return_indices=True); R = np.where(parte[..., 3] > 0, R[iy, ix], 0)
        frente = np.zeros((H, W), bool)
        for i in sorted((i for i in np.unique(R) if i), key=lambda i: (R == i).sum()):
            z = R == i; p = _sangra(parte, z, frente, px); p[z] = parte[z]; frente |= z & m; out.append((lado, p))
    return out

GANHO = 7.; LIMITE = 1.3
def relevo(im, E=None):
    """0..1 por pixel: onde o desenho muda (traco escuro, degrau de cor, divisao vista pela rede). O corte prefere passar por ai."""
    a = im[..., 3:] / 255.; m = im[..., 3] > 60; med = np.median(im[m][:, :3], 0); S = (im[..., :3] * a + med * (1 - a)).astype(np.uint8); e = linhas(S)
    L = cv2.GaussianBlur(cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.2); g = np.sqrt(sum(cv2.Sobel(L[..., k], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L[..., k], cv2.CV_32F, 0, 1) ** 2 for k in range(3))) / 8
    e = np.maximum(e, .8 * np.clip(g / GANHO, 0, 1)); return np.maximum(e, .8 * E) if E is not None else e

def corte_minimo(M, G, solta, fica):
    """Menor corte (em comprimento, com desconto em cima do traco) que separa as sementes `solta` e `fica` dentro de M. Devolve (mascara do que solta, comprimento, traco medio no corte)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n = int(M.sum()); I = np.full(M.shape, -1, np.int64); I[M] = np.arange(n); ii, jj, cc, gg = [], [], [], []
    for a, b, p in ((np.s_[:, :-1], np.s_[:, 1:], 1.), (np.s_[:-1], np.s_[1:], 1.), (np.s_[:-1, :-1], np.s_[1:, 1:], .7), (np.s_[:-1, 1:], np.s_[1:, :-1], .7)):
        q = (I[a] >= 0) & (I[b] >= 0); g = np.maximum(G[a][q], G[b][q]); ii.append(I[a][q]); jj.append(I[b][q]); gg.append(g); cc.append(np.maximum(1, np.round(p * 100 * np.exp(-3.2 * g))))
    i, j, c, g = map(np.concatenate, (ii, jj, cc, gg)); s, t = I[solta & M], I[fica & M]
    if not len(s) or not len(t): return np.zeros_like(M), 0, 0
    o = np.ones(len(s), int); u = np.ones(len(t), int); R = 10 ** 6
    A = coo_matrix((np.concatenate([c, c, o * R, u * R]).astype(np.int32), (np.concatenate([i, j, o * n, t]), np.concatenate([j, i, s, u * (n + 1)]))), shape=(n + 2, n + 2)).tocsr()
    f = maximum_flow(A, n, n + 1).flow; r = (A - f).tocsr(); r.data = np.maximum(r.data, 0); r.eliminate_zeros(); v = np.zeros(n + 2, bool); v[breadth_first_order(r, n, return_predecessors=False)] = True
    k = v[i] != v[j]; z = np.zeros_like(M); z[M] = v[:n]; return z, k.sum() / 3., float(g[k].mean()) if k.any() else 1.

def solta_penteado(im, rosto, par, achados=(), E=None, log=print, so_busca=False):
    """Cabelo de tras inteiro -> (partes grandes que saem, da esquerda pra direita, cabelo que fica). So corta onde ha emenda: pescoco estreito ou traco.
    rosto = (x, y, w, h); par = um de cada lado; achados = mascaras que a busca por texto encontrou (podem vir erradas)."""
    H, W = im.shape[:2]; m = im[..., 3] > 60; ys, xs = np.nonzero(m); nada = ([], im)
    if len(ys) < 400: return nada
    X0, Y0, X1, Y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; sl = np.s_[Y0:Y1, X0:X1]; e = min(1, 380 / max(Y1 - Y0, X1 - X0)); w, h = max(2, round((X1 - X0) * e)), max(2, round((Y1 - Y0) * e)); peq = lambda a, q=cv2.INTER_AREA: cv2.resize(a, (w, h), interpolation=q)
    M = peq(m[sl].astype(np.float32)) > .5; G = peq(relevo(im[sl], E[sl] if E is not None else None), cv2.INTER_AREA); G = np.clip(cv2.dilate(G, np.ones((2, 2))) * 1.15, 0, 1); tot = M.sum()
    cx, cy, a, b = (rosto[0] + rosto[2] / 2 - X0) * e, (rosto[1] + rosto[3] / 2 - Y0) * e, rosto[2] / 2 * e, rosto[3] / 2 * e; yy, xx = np.mgrid[:h, :w] + .5; ro = np.hypot((xx - cx) / a, (yy - cy) / b)
    dentro = M & (ro < .6); A = [z & M for z in (peq(q[sl].astype(np.float32)) > .5 for q in achados)]; out = []
    if dentro.sum() < .005 * tot: return nada
    maior = lambda q: (lambda l: l == np.argmax(np.bincount(l.ravel())[1:]) + 1 if l.any() else l > 0)(ni.label(q, E8)[0])
    for lado in ((-1, 1) if par else (0,)):
        do = np.ones_like(M) if not lado else (xx - cx) * lado > 0; boas = []; tenta = []
        for q in A:                                            # o que a busca achou deste lado
            if (q & do).sum() > .85 * q.sum() and q.sum() > .05 * tot: tenta.append((q & (ro > 1.05), 'busca'))
        if not so_busca:
            for t in (1.25, 1.45, 1.7, 2., 2.4):                # quanto mais longe da cabeca, mais certeza de que e penteado; ate onde vai pra dentro, o corte decide
                q = M & do & (ro > t); q = q & (np.abs(xx - cx) > .4 * a) if lado else q
                if lado: ab = np.abs(xx - cx) * q; q &= ab > .5 * ab.max(1, keepdims=True)
                if q.any() and t < 2: D = ni.distance_transform_edt(np.pad(q, 1))[1:-1, 1:-1]; r = .55 * D.max(); q &= ni.distance_transform_edt(D <= r) < r        # so o miolo grosso: a casca do alto da cabeca nao e penteado
                tenta.append((maior(q), f'forma {t}'))
        for S, via in tenta:
            S = ni.binary_erosion(S, E8, 1)
            if S.sum() < .04 * tot: continue
            z, n, g = corte_minimo(M, G, S, (dentro | (M & (ro > 1.3) & (~do | (np.abs(xx - cx) < .3 * a))) if lado else dentro) & ~S)
            l, k = ni.label(M & ~z, E8)                        # ponta que ficou solta do outro lado do corte e dele
            for i in range(1, k + 1):
                y = l == i
                if not (y & dentro).any() and y.sum() < .15 * tot and (y & do).any(): z |= y & (ni.binary_dilation(z, E8, 2) | y) if (ni.binary_dilation(y, E8, 2) & z).any() else False
            rel = n / max(1, np.sqrt(z.sum())); nota = rel / (.55 + .9 * g); log(f'  penteado {lado:+d} por {via}: {z.sum() / tot:.2f} do cabelo, emenda {rel:.2f}, traco {g:.2f}, nota {nota:.2f}')
            if .04 * tot < z.sum() < .9 * tot and nota < LIMITE: boas.append((nota, z))
        if boas: k = max(.3, min(boas, key=lambda x: x[0])[0]); out.append(max((x for x in boas if x[0] <= k), key=lambda x: x[1].sum()))      # entre os cortes bons, o que leva o penteado mais inteiro
    if par and len(out) == 1 and out[0][0] > .8: out = []       # um par em que so um lado aparece, e com emenda fraca: e cabelo solto, fica inteiro
    out = [z for _, z in out]
    if not out: return nada
    R = np.zeros((h, w), np.int32)
    for k, z in enumerate(out, 1): R[z & (R == 0)] = k
    iy, ix = ni.distance_transform_edt(~M, return_distances=False, return_indices=True); R = R[iy, ix]; sig = max(1., .6 / e); P = [cv2.GaussianBlur(cv2.resize((R == k).astype(np.float32), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR), (0, 0), sig) for k in range(len(out) + 1)]; Q = np.argmax(P, 0)
    q = im[sl]; al = q[..., 3]; fica = q.copy(); saiu = Q > 0; partes = []
    for k in range(1, len(P)):
        lab, n = ni.label((Q == k) & (al > 60), E8)            # farelo fica com o cabelo
        if n > 1: t = np.bincount(lab.ravel()); t[0] = 0; saiu &= ~((Q == k) & np.isin(lab, np.nonzero(t < .02 * t.max())[0][1:]))
    d = ni.distance_transform_edt(~saiu)
    for k in range(1, len(P)):
        z = saiu & (Q == k); x = np.zeros_like(q); sua = np.clip(ni.gaussian_filter(z.astype(np.float32), .8) * 2, 0, 1); sua[~z & (Q > 0) & (al > 0)] = 0      # beirada macia; por baixo dela o cabelo que fica tem a mesma cor
        g_ = (sua > 0) & (al > 0); x[g_] = q[g_]; x[..., 3] = np.round(al * np.where(g_, sua, 0)); y = np.zeros_like(im); y[sl] = x; partes.append(y)
    # o cabelo que fica continua por baixo do que saiu, arredondado como a cabeca
    yy, xx = np.mgrid[:Y1 - Y0, :X1 - X0] + .5; ro = np.hypot((xx - cx / e) / (a / e), (yy - cy / e) / (b / e)); base_ = ~saiu & (al > 200); nuc = ni.binary_erosion(base_, E8, max(2, round(rosto[2] * .03))); nuc = nuc if nuc.any() else base_
    if base_.any():
        lb = cv2.cvtColor(q[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32); dc = np.abs(lb - np.median(lb[nuc], 0)).max(2) < 32; nuc = nuc & dc if (nuc & dc).sum() > .3 * nuc.sum() else nuc        # so cor de cabelo: laco e traco nao escorrem pra baixo
        D = ni.distance_transform_edt(~base_); iy, ix = ni.distance_transform_edt(~nuc, return_distances=False, return_indices=True); cor = cv2.GaussianBlur(q[iy, ix][..., :3], (0, 0), max(2, rosto[2] * .03))
        cheio = saiu & (al == 255) & (((ro < 1.12) & (D < .45 * rosto[2])) | (D < .05 * rosto[2])); fica[saiu] = 0; fica[cheio, :3] = cor[cheio]; fica[cheio, 3] = 255; junto = saiu & (D <= 2.5); fica[junto] = q[junto]
    y = np.zeros_like(im); y[sl] = fica; return partes, y

def laterais(im, rosto, log=print):
    """Cabelo da frente -> rotulos: 0 franja (inteira), 1 mecha lateral de quem olha a esquerda, 2 a da direita. O corte sobe da bochecha ate o alto por entre os fios, nunca atravessa a franja."""
    H, W = im.shape[:2]; m = im[..., 3] > 60; R = np.zeros((H, W), int); e = min(1, 420 / max(H, W)); w, h = max(2, round(W * e)), max(2, round(H * e)); M = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5
    if M.sum() < 200: return R
    G = np.clip(cv2.dilate(cv2.resize(relevo(im), (w, h), interpolation=cv2.INTER_AREA), np.ones((2, 2))) * 1.15, 0, 1); tot = M.sum(); cx, cy, a, b = (rosto[0] + rosto[2] / 2) * e, (rosto[1] + rosto[3] / 2) * e, rosto[2] / 2 * e, rosto[3] / 2 * e; yy, xx = np.mgrid[:h, :w] + .5; u, v = (xx - cx) / a, (yy - cy) / b
    franja = M & (np.abs(u) < .55) & (v < .15); q = np.zeros((h, w), int)
    if franja.sum() < .03 * tot: return R                      # nao ha franja: o cabelo da frente ja e so lateral
    for k, lado in ((1, -1), (2, 1)):
        d = u * lado
        for v0, v1 in ((.3, .55), (0., .25)):                  # tem que descer pela bochecha; cabeca inclinada ou mecha curta: olha mais em cima
            baixo = M & (d > (.35 if v0 else .55)) & (v > v0); l, n = ni.label(baixo, E8)
            if n and baixo.sum() > .03 * tot and np.percentile(v[baixo], 97) > v1: break
        else: continue
        t = np.bincount(l.ravel()); t[0] = 0; grossa = (t > .25 * t.max())[l]; fora = np.zeros_like(M)
        for y in np.nonzero(((v[:, 0] > -.45) & (v[:, 0] < .5)))[0]:                 # faixa de fora do cabelo, da tempora ate a bochecha: e sempre da lateral, senao o corte escolhe o ponto mais fino la embaixo
            x = np.nonzero(M[y] & (d[y] > .3))[0]
            if len(x): e_ = d[y, x].max(); fora[y] = M[y] & (d[y] > max(.62, e_ - .45 * max(.1, e_ - .55)))
        semente = ni.binary_erosion(grossa | fora | (M & (d > 1.02) & (v > -.9)), E8, 1); z, c, g = corte_minimo(M, G, semente, (franja | (M & (d < .3)) | (M & (v < -1) & (d < .7))) & ~semente)
        l, n = ni.label(M & ~z, E8); t = np.bincount(l.ravel()); t[0] = 0
        for i in range(1, n + 1):
            if not ((l == i) & franja).any() and ((l == i) & (d > .3)).sum() > .8 * t[i]: z |= l == i
        nota = c / max(1, np.sqrt(z.sum())) / (.4 + 1.1 * g); log(f'  lateral {lado:+d}: {z.sum() / tot:.2f} da frente, emenda {c:.0f}, traco {g:.2f}, nota {nota:.2f}')
        if .03 * tot < z.sum() < .6 * tot and nota < 1.7: q[z & (q == 0)] = k
    if not q.any(): return R
    iy, ix = ni.distance_transform_edt(~M, return_distances=False, return_indices=True); return cv2.resize(q[iy, ix].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(int)

def limpa(im):
    """Borda de imagem que ja vem recortada: tira pixel solto, serrilhado e cor de fundo na beirada."""
    im = im.copy(); a = im[..., 3]; l, n = ni.label(a > 20, E8)
    if n:
        t = np.bincount(l.ravel()); t[0] = 0; a[(t < max(16, t.max() * .0004))[l]] = 0
    c = a > 127
    if not c.any(): return im
    b = ni.binary_dilation(c, E8, 1) & ~ni.binary_erosion(c, E8, 1)
    if ((a > 20) & (a < 235) & b).sum() < .3 * b.sum():         # borda dura: suaviza so o contorno
        s = np.clip((cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.1) - .5) * 1.5 + .5, 0, 1); g = ni.binary_dilation(b, E8, 2)
        a[g] = np.round(s[g] * 255).astype(np.uint8)
    d = ni.binary_erosion(c, E8, 1); d = d if d.any() else c; beira = (a > 0) & ~d
    iy, ix = ni.distance_transform_edt(~(d & (im[..., 3] > 250)), return_distances=False, return_indices=True) if (d & (a > 250)).any() else (None, None)
    if iy is not None: im[beira, :3] = im[iy, ix][beira][:, :3]
    im[a == 0] = 0; return im

seg = None
def personagem(S):
    """Silhueta pela rede de personagem de anime que ja vem no projeto oficial."""
    global seg
    import torch
    if seg is None:
        from annotators.animeinsseg.animeseg_refine_model import load_refinenet
        seg = load_refinenet('animeseg', device='cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.from_numpy(cv2.resize(S, (1024, 1024), interpolation=cv2.INTER_AREA) / 255.).permute(2, 0, 1)[None].float().to(next(seg.parameters()).device)
    with torch.inference_mode(): p = seg(x)[0][0].sigmoid()[0, 0].float().cpu().numpy()
    return cv2.resize(p, S.shape[1::-1]) > .5

ULTIMO = {}                                                    # quanto o modelo errou nesta tentativa, antes dos consertos
def monta(sd, psd, mechas=16, log=print, transparente=False):
    """Le o PSD oficial, conserta e grava por cima."""
    import json
    from PIL import Image
    from psd_tools import PSDImage
    from utils.io_utils import save_psd
    im = np.array(Image.open(sd + '/src_img.png').convert('RGBA')); a = im[..., 3:] / 255.
    S = (im[..., :3] * a + 255 * (1 - a)).round().astype(np.uint8); H, W = S.shape[:2]
    info = json.load(open(psd + '.json'))['parts']; cams = []
    for l in PSDImage.open(psd):
        if not l.width or not l.height: continue
        t = Image.new('RGBA', (W, H)); t.paste(l.topil().convert('RGBA'), (l.left, l.top))
        cams.append(dict(nome=l.name, im=np.array(t), prof=float(info.get(l.name, {}).get('depth_median', .5))))
    cams.sort(key=lambda c: c['prof'])
    r = next((c for c in cams if c['nome'] == 'face'), None)
    if r is not None:                                          # sujeira do modelo longe do rosto
        ys, xs = np.nonzero(r['im'][..., 3] > 100); g = max(np.ptp(xs), np.ptp(ys)) // 8 if len(xs) else 0
        for c in cams:
            if len(xs) and base(c['nome']) in TRACO:
                k = np.zeros((H, W), bool); k[max(ys.min()-g, 0):ys.max()+g, max(xs.min()-g, 0):xs.max()+g] = True; c['im'][~k] = 0
        cams = [c for c in cams if (c['im'][..., 3] > 8).sum() >= 12]
    op = a[..., 0] > .5; ys, xs = np.nonzero(op)               # fora do retangulo da imagem e so margem
    F = op if transparente else personagem(S)
    F = F if transparente else silhueta(S, F, cams)
    cams = inventado(S, cams, log); fantasma(S, F, cams, log); cams = lados(cams, log)      # cada braco e cada perna tem a sua ordem: um pode estar atras da roupa e o outro na frente
    ULTIMO.clear(); ULTIMO.update(erro(S, F, cams), pecas=len(cams)); log('antes', ULTIMO)
    preenche(S, F, cams, log); cams = ordena(S, cams, log); corrige(S, F, cams, log); cams = migalhas(S, F, devolve(S, F, cams, log), log); cams = lados(cams, log)
    if mechas > 1: cams = cabelo(S, F, cams, maximo=mechas, log=log)
    if transparente:                                           # nada pode vazar da silhueta original
        for c in cams: c['im'][..., 3] = np.minimum(c['im'][..., 3], im[..., 3])
    log('depois', erro(S, F, cams)); out = []
    for c in reversed(cams):                                   # o PSD vai do fundo pra frente
        ys, xs = np.nonzero(c['im'][..., 3] > 8)
        if len(ys) < 12: continue
        b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        out.append(dict(img=np.ascontiguousarray(c['im'][b[1]:b[3], b[0]:b[2]]), xyxy=b, tag=c['nome']))
    save_psd(psd, out, H, W); return S, F, cams
