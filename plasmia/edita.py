"""Pedidos da pessoa: marcas e texto que instruem o recorte, e o balaozinho de escrever em cima das camadas."""
import os, re, sys
import cv2, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
import guia, nomes, pedido
from pedido import Falha
E8 = np.ones((3, 3))
def tracos_bons(l):
    """[{r, p, n, f}]: raio e pontos em fracao da largura e da altura; n = borracha, f = contorno fechado (enche por dentro)."""
    r = []
    for t in (l or [])[:80]: r.append(dict(r=max(.0005, min(.3, float(t['r']))), n=int(bool(t.get('n'))), f=int(bool(t.get('f'))), p=[[max(-.1, min(1.1, float(x))), max(-.1, min(1.1, float(y)))] for x, y in t['p'][:1500]]))
    return [t for t in r if t['p']]
def riscado(tr, W, H):
    m = Image.new('L', (W, H)); d = ImageDraw.Draw(m)
    for t in tr or []:
        ps = [(x * W, y * H) for x, y in t['p']]; r = max(.7, t['r'] * W); v = 0 if t['n'] else 255
        if t['f'] and len(ps) > 2: d.polygon(ps, fill=v)
        if len(ps) > 1: d.line(ps, fill=v, width=max(1, round(2 * r)), joint='curve')
        for x, y in ps if len(ps) < 3 or r > 2 else (): d.ellipse((x - r, y - r, x + r, y + r), fill=v)
    return np.array(m) > 127
def costura_meio(a):
    """Divide a peca em esquerda e direita: pedacos soltos vao pro seu lado; grudados, o corte desce pelo vao ou pela linha do desenho. Devolve a mascara da esquerda."""
    m = a[..., 3] > 60; H, W = m.shape; l, n = ni.label(m, E8)
    if not n: return m
    q = np.bincount(l.ravel(), minlength=n + 1); q[0] = 0; cx = np.array([0] + [c[1] for c in ni.center_of_mass(m, l, range(1, n + 1))]); gr = np.nonzero(q > .12 * q.sum())[0]; larg = np.ptp(np.nonzero(m)[1]) + 1
    if len(gr) > 1 and np.ptp(cx[gr]) > .25 * larg: g = np.sort(cx[gr]); k = np.argmax(np.diff(g)); return (cx < (g[k] + g[k + 1]) / 2)[l] & m
    e = min(1, 420 / max(H, W)); w, h = max(8, round(W * e)), max(8, round(H * e)); p = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); y = cv2.resize(np.where(m, a[..., :3].max(2), 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    esc = cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32) / 255; xs = np.arange(w); meio = np.full(h, np.nan)
    for i in range(h):
        u = np.nonzero(p[i] > .4)[0]
        if len(u): meio[i] = (u[0] + u[-1]) / 2
    ok = ~np.isnan(meio); meio = np.interp(np.arange(h), np.nonzero(ok)[0], meio[ok]); meio = .5 * ni.gaussian_filter1d(meio, h / 12, mode='nearest') + .5 * np.median(meio); lm = np.ptp(np.nonzero(p > .4)[1]) + 1
    C = p * np.clip(1 - 2.2 * esc, .06, 1) + .02 + 1.2 * (np.abs(xs[None] - meio[:, None]) / lm) ** 2 + 50 * (np.abs(xs[None] - meio[:, None]) > .2 * lm); D = C.copy(); B = np.zeros((h, w), int)
    for i in range(1, h): v = np.stack([np.pad(D[i - 1], 2, constant_values=1e9)[2 + k:2 + k + w] + .02 * abs(k) for k in (-2, -1, 0, 1, 2)]); B[i] = v.argmin(0) - 2; D[i] += v.min(0)
    x = np.zeros(h, int); x[-1] = D[-1].argmin()
    for i in range(h - 1, 0, -1): x[i - 1] = np.clip(x[i] + B[i, x[i]], 0, w - 1)
    return m & (np.arange(W)[None] < np.interp((np.arange(H) + .5) * h / H - .5, np.arange(h), (x + .5) / w * W)[:, None])
class Pedidos:
    motor = None                                               # o Plasmia poe aqui quem pede uma peca de novo ao See-through
    def fonte(s): return (s.v or {}).get('entrada') or s.m['entrada']
    # ---- o que foi marcado, como regiao
    def regiao(s, ia, g, outros, arq, W, H):
        """Mascara de uma marca: o que foi desenhado a mao, encostado nas linhas, mais o que os pontos apontam."""
        m = np.zeros((H, W), bool); q = [(x * W, y * H, 1 if l else 0) for x, y, l in g['pts']]; sai = f'{s.dir}/tmp_m.png'
        if g.get('tr'):
            m = riscado(g['tr'], W, H)
            if ia and m.any():
                try: ia('encosta', img=arq, area=s.temp(m, 'ar'), sai=sai); m = np.array(Image.open(sai).convert('L')) > 127
                except Falha as e: print('encosta', e, file=sys.stderr)
        if any(l for *_, l in q) and ia:
            q += [(x * W, y * H, 0) for o in outros for x, y, l in o['pts'] if l][:8]; ia('contorno', img=arq, pts=[x[:2] for x in q], labs=[x[2] for x in q], sai=sai); m |= np.array(Image.open(sai).convert('L')) > 127
        return m
    def achado(s, ia, arq, nome, busca, W, H):
        """Procura uma peca pelo nome; o lado vem da posicao."""
        l = pedido.lado(nome); b = re.sub(r' (esquerd|direit)[ao]$', '', nome)
        if b not in busca:
            fig = W * H; r = ia('acha', img=arq, texto=b, corte=.35, sai=f'{s.dir}/tmp_a')['r'][:6]; ms = [np.array(Image.open(x['m']).convert('L')) > 127 for x in r]; busca[b] = [x for x in ms if 60 < x.sum() < .4 * fig]
        ms = busca[b]
        if not ms: return None
        if not l: return np.logical_or.reduce(ms) if pedido.tag(b) in pedido.PAR else ms[0]
        u = np.logical_or.reduce(ms); e = costura_meio(np.dstack([np.array(Image.open(arq).convert('RGB')), (u * 255).astype(np.uint8)])); z = e if l == 'esquerda' else u & ~e; return z if z.sum() > 60 else None
    def instrucoes(s, ia, diz=lambda x: None):
        """[(nome, peca, mascara)] na imagem de entrada: as marcas e o que o texto cita. Devolve tambem os avisos."""
        arq = f'{s.dir}/img/{s.fonte()}'; im = Image.open(arq); W, H = im.size; r = []; av = []; gs = [g for g in s.m.get('marcas', []) if g.get('tr') or any(p[2] for p in g['pts'])]; ja = set()
        for g in gs:
            diz(f"lendo a marca “{g['nome']}”"); m = s.regiao(ia, g, [o for o in gs if o is not g], arq, W, H)
            if m.sum() < 30: av.append(f"a marca “{g['nome']}” ficou vazia"); continue
            r.append((g['nome'], pedido.tag(g['nome']), m)); ja.add(g['nome'].lower())
        tx = s.m['ajustes'].get('texto') or ''; ps = pedido.partes(tx); busca = {}
        if tx.strip() and not ps: av.append('não reconheci nenhuma peça no texto; use nomes como perna, orelha, saia')
        escrito = len(r); achou = lambda m: m is not None and m.sum() >= 30
        for p in ps:
            if p in ja or not pedido.tag(p): continue
            m = None
            if ia:
                diz(f'procurando “{p}”')
                try: m = s.achado(ia, arq, p, busca, W, H)
                except Falha as e: print('texto', e, file=sys.stderr)
            r.append((p, pedido.tag(p), m if achou(m) else np.zeros((H, W), bool)))
        inteiras = [x[2].sum() for x in r]
        for i, (n, t, m) in enumerate(r):                      # dois pedidos no mesmo lugar: fica com o menor, que e o mais especifico
            for j, (_, _, o) in enumerate(r):
                if j != i and 0 < o.sum() < m.sum(): m = m & ~o
            if i >= escrito and m.sum() < max(30, .3 * inteiras[i]): m = np.zeros((H, W), bool)      # so um resto, ou nao achou: nao vira peca, mas o nome vai pra peca que o modelo fizer
            r[i] = (n, t, m)
        return [x for i, x in enumerate(r) if x[2].sum() >= 30 or i >= escrito], av
    def aplica(s, ia, cams, ins, diz=lambda x: None):
        """Depois do recorte: cada instrucao ganha a sua camada, com o nome escrito. O modelo ja foi guiado; aqui so se da o nome e se reparte o que ele junta (as duas pernas)."""
        W, H = s.v['W'], s.v['H']; av = []; por = {}; so_nome = [(n, t) for n, t, m in ins if not m.any()]; ins = [x for x in ins if x[2].any()]
        for n, t, m in ins: por.setdefault(t, []).append((n, cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA if m.shape[0] > H else cv2.INTER_LINEAR) > 0))
        for t, l in por.items():
            meus = [c for c in cams if t and s.mesma(c['nome'], t)]; cheias = {c['id']: s.cheia(c) for c in meus}; tudo = np.zeros((H, W), bool)
            for c in meus: tudo |= cheias[c['id']][..., 3] > 60
            tem = [(n, m) for n, m in l if t and (m & tudo).sum() > .3 * m.sum()]; falta = [(n, m) for n, m in l if not any(n == x for x, _ in tem)]
            if tem:
                k = np.stack([ni.distance_transform_edt(~m) for _, m in tem]).argmin(0); usadas = {}
                for c in meus:
                    a = cheias[c['id']]; z = a[..., 3] > 60; q = [int((z & (k == i) & tem[i][1]).sum()) for i in range(len(tem))]
                    if not any(q) and len(meus) > len(tem): continue        # peca do mesmo tipo que ninguem marcou: fica como veio
                    i0 = int(np.argmax(np.bincount(k[z], minlength=len(tem)))) if z.any() else 0; novas = []
                    for i, (n, _) in enumerate(tem):
                        x = a.copy(); x[k != i] = 0
                        if (x[..., 3] > 60).sum() < max(30, .02 * z.sum()): continue
                        novas.append((i, x))
                    if len(novas) <= 1: i = novas[0][0] if novas else i0; novas = [(i, a)]
                    ls = []
                    for i, x in novas: usadas[i] = usadas.get(i, 0) + 1; ls.append(s.camada(x, tem[i][0] + (f' {usadas[i]}' if usadas[i] > 1 else ''), ver=c['ver'], **({} if len(novas) > 1 else dict(id=c['id']))))
                    j = next(j for j, x in enumerate(cams) if x['id'] == c['id']); cams = cams[:j] + [x for x in ls if x] + cams[j + 1:]
            for n, m in falta:                                 # peca que o modelo nao conhece, ou que ele nao fez: sai do proprio desenho
                diz(f'separando “{n}”')
                try: cams, _, _ = s.criar(ia, cams, m, n, True)
                except Falha as e: av.append(str(e))
        # a mesma peca em dois tipos (a saia na roupa de cima, como foi dito, e outra igual na roupa de baixo): fica a que foi marcada
        area = {t: np.any([m for _, m in l], 0) for t, l in por.items() if t}; dono = {t: [c for c in cams if c['nome'] in {n for n, _ in por[t]} or s.mesma(c['nome'], t)] for t in area}; ids = {c['id'] for l in dono.values() for c in l}
        for t, m in area.items():
            z = np.zeros((H, W), bool)
            for c in dono[t]: z |= s.cheia(c)[..., 3] > 60
            z &= m
            if z.sum() < 200: continue
            for c in [c for c in cams if c['id'] not in ids]:
                q = s.cheia(c)[..., 3] > 60
                if (q & z).sum() > .8 * (q | z).sum(): cams = [x for x in cams if x['id'] != c['id']]
        dados = {n for n, _, _ in ins}
        for n, t in so_nome:
            q = [c for c in cams if s.mesma(c['nome'], t) and c['nome'] not in dados and not any(c['nome'].startswith(x + ' ') for x in dados)]
            if len(q) == 1: cams = [dict(c, nome=n) if c is q[0] else c for c in cams]; dados.add(n)
            else: av.append(f'não achei “{n}” pelo texto; marque com o lápis')
        return cams, av
    @staticmethod
    def mesma(nome, t):
        x = pedido.tag(nome); return x == t or t == 'hair' and x in ('front hair', 'back hair') or x == 'hair' and t in ('front hair', 'back hair') or x == 'eyes' and t in ('irides', 'eyewhite', 'eyelash', 'eyebrow')
    # ---- o balaozinho
    def pedir(s, ia, cams, d, diz):
        """Texto livre e/ou area desenhada, com ou sem camada selecionada. Devolve (acao, camadas, recado)."""
        ids = [i for i in d.get('ids') or []]; tx = str(d.get('texto') or '').strip()[:500]; comp = bool(d.get('completar', True)); W, H = s.v['W'], s.v['H']; tr = tracos_bons(d.get('tr')); area = riscado(tr, W, H) if tr else None; por = {c['id']: c for c in cams}
        if area is not None and area.sum() < 20: area = None
        if d.get('acao'): acts = [dict(acao=str(d['acao']), texto=tx, partes=pedido.partes(tx), parte=tx)]
        else:
            if not tx: raise Falha('escreva o que você quer')
            acts = pedido.entende(tx, len(ids), area is not None)
            if not acts and ia: diz('entendendo o pedido'); acts = ia('entende', texto=tx, camadas=[por[i]['nome'] for i in ids], area=area is not None).get('r') or []
        if not acts: raise Falha('não entendi o pedido. Tente assim: “faltou a orelha esquerda”, “separa em quadril, perna esquerda e perna direita”, “tira o excesso”')
        fez = []; av = []
        for a in acts:
            diz(pedido.resumo(a)); vivos = [i for i in ids if any(c['id'] == i for c in cams)]; f = getattr(s, 'p_' + a['acao'], None)
            if not f: continue
            try:
                cams, x, novos = f(ia, cams, vivos, area, a, comp, diz, int(d.get('semente') or 0)); fez.append(pedido.resumo(a)); ids = novos or vivos
                if x: av.append(x)
            except Falha as e:
                if len(acts) == 1: raise
                av.append(str(e))
        if not fez: raise Falha('; '.join(av) or 'não consegui fazer')
        return '; '.join(fez)[:70], cams, 'Fiz: ' + '; '.join(fez) + '.' + (' Aviso: ' + '; '.join(av) + '.' if av else '')
    def uma(s, cams, ids, area=None, tag=None):
        """Camada de que se fala: a selecionada; sem selecao, a que mais aparece na area desenhada, ou a que tem o nome."""
        if ids: return next(c for c in cams if c['id'] == ids[0])
        if tag:
            l = [c for c in cams if s.mesma(c['nome'], tag)]
            if l: return max(l, key=lambda c: c['w'] * c['h'])
        if area is not None:
            t = s.topo(cams); z = t[area & (t >= 0)]
            if z.size: return cams[int(np.bincount(z).argmax())]
        raise Falha('selecione a camada, ou desenhe em cima dela com o lápis')
    def encosta(s, ia, a, area):
        """A forma foi feita por alto: encosta nas linhas da propria peca."""
        m = a[..., 3] > 40; z = area & m
        if not z.any() or not ia: return z
        al = a[..., 3:] / 255.; S = (a[..., :3] * al + 255 * (1 - al)).astype(np.uint8); sai = f'{s.dir}/tmp_e.png'
        try: ia('encosta', img=s.temp(S, 'cam'), area=s.temp(area, 'area'), so=s.temp(m, 'so'), sai=sai); r = (np.array(Image.open(sai).convert('L')) > 127) & m; return r if r.sum() > .3 * z.sum() else z
        except Falha as e: print('encosta', e, file=sys.stderr); return z
    def p_tirar(s, ia, cams, ids, area, a, comp, diz, sem):
        ps = a.get('partes') or []; c = s.uma(cams, ids, area, None if area is not None or not ps else pedido.tag(ps[0])); x = s.cheia(c)
        if area is not None: z = s.encosta(ia, x, area)
        elif ps and ia:
            z = s.achado(ia, s.temp(x, 'peca'), ps[0], {}, s.v['W'], s.v['H'])
            if z is None: raise Falha(f'não achei “{ps[0]}” nessa camada; desenhe em cima do excesso com o lápis')
        else: raise Falha('desenhe em cima do que sobrou com o lápis e mande de novo')
        m = x[..., 3] > 60; z &= x[..., 3] > 0
        if z.sum() < 10: raise Falha(f"a área desenhada não pega nada de “{c['nome']}”")
        if (m & ~z).sum() < 30: raise Falha('isso tiraria a camada inteira; se for isso, use Apagar')
        fundo = ni.binary_dilation(ni.binary_fill_holes(m) & ~m | ~ni.binary_fill_holes(m), E8, 2); beira = (z & fundo).sum(); x[z] = 0; al = x[..., 3].astype(np.float32); f = ni.binary_dilation(z, E8, 1) & (al > 0); x[f, 3] = al[f] * .6
        n = s.camada(x, c['nome'], id=c['id'], ver=c['ver']); r = [n if y['id'] == c['id'] else y for y in cams]
        if comp and ia and not beira: diz(f"refazendo o buraco em “{c['nome']}”"); q = s.completar(ia, r, n, area=ni.binary_dilation(z, E8, 2)); r = [q if y['id'] == c['id'] else y for y in r]      # buraco no meio da peca: ela continua por cima
        return r, '', [c['id']]
    def p_lados(s, ia, cams, ids, area, a, comp, diz, sem):
        t = pedido.tag(a.get('parte') or ''); alvo = ids or [s.uma(cams, ids, area, t)['id']]; novos = []; av = []
        for i in alvo:
            c = next(c for c in cams if c['id'] == i); x = s.cheia(c); m = x[..., 3] > 60; e = costura_meio(x); b = re.sub(r' (esquerd|direit)[ao]$', '', nomes.base(c['nome']))
            if min(e.sum(), (m & ~e).sum()) < max(30, .03 * m.sum()): av.append(f"“{c['nome']}” já é um lado só"); continue
            iy, ix = ni.distance_transform_edt(~m, return_distances=False, return_indices=True); e = e[iy, ix]; ls = []
            for l, z in (('esquerda', e), ('direita', ~e)): y = x.copy(); y[~z] = 0; ls.append(s.camada(y, pedido.com_lado(b, l), ver=c['ver']))
            j = next(j for j, y in enumerate(cams) if y['id'] == i); cams = cams[:j] + ls + cams[j + 1:]; novos += [y['id'] for y in ls]
        if not novos: raise Falha('; '.join(av))
        return cams, '; '.join(av), novos
    def p_separar(s, ia, cams, ids, area, a, comp, diz, sem):
        ps = a.get('partes') or []
        if area is not None:                                   # "isso aqui e o quadril": a area vira a camada; o resto do pedido segue no que sobrou
            if not ps: raise Falha('escreva o nome do que você desenhou')
            c = s.uma(cams, ids, area); x = s.cheia(c); z = s.encosta(ia, x, area)
            if z.sum() < 30: raise Falha('a área desenhada não pega nada dessa camada')
            y = x.copy(); y[~z] = 0; x[z] = 0; n = s.camada(y, ps[0], ver=c['ver']); r = s.camada(x, c['nome'], id=c['id'], ver=c['ver']); j = next(j for j, y in enumerate(cams) if y['id'] == c['id']); cams = cams[:j] + [n] + ([r] if r else []) + cams[j + 1:]
            if len(ps) < 2 or not r: return cams, '', [n['id']]
            cams, av, novos = s.p_separar(ia, cams, [r['id']], None, dict(partes=ps[1:]), comp, diz, sem); return cams, av, [n['id'], *novos]
        c = s.uma(cams, ids, None, pedido.tag(ps[0]) if ps else None); base = [re.sub(r' (esquerd|direit)[ao]$', '', p) for p in ps]
        if len(set(base)) == 1 and len(ps) == 2 and s.mesma(c['nome'], pedido.tag(base[0])): return s.p_lados(ia, cams, [c['id']], None, {}, comp, diz, sem)
        if not ia: raise Falha('as outras IAs não estão ligadas nessa sessão')
        if not any(pedido.lado(p) for p in ps):
            ac, r, _, av = s.fatiar(ia, cams, c, ', '.join(ps), '', comp, diz); velhos = {x['id'] for x in cams}; return r, av, [x['id'] for x in r if x['id'] not in velhos]
        x = s.cheia(c); m = x[..., 3] > 60; arq = s.temp(x, 'peca'); busca = {}; R = np.zeros(m.shape, int); falta = []
        for k, p in enumerate(ps, 1):
            diz(f'procurando “{p}”'); z = s.achado(ia, arq, p, busca, m.shape[1], m.shape[0])
            if z is None or (z & m).sum() < 60 or (z & m).sum() > .92 * m.sum(): falta.append(k)
            else: R[z & m & (R == 0)] = k
        if len(falta) >= len(ps): raise Falha('não achei essas partes na camada. Desenhe cada uma com o lápis e escreva o nome')
        resto = m & (R == 0); qs = [k for k in range(1, len(ps) + 1) if (R == k).any()]; T = dict(enumerate(ps, 1))
        if falta: R[resto] = falta[0]; qs.append(falta[0])      # a parte que nao foi achada e o que sobrou (o quadril, depois das pernas)
        elif resto.sum() > .12 * m.sum(): T[99] = c['nome']; R[resto] = 99; qs.append(99)
        R = s.espalha(x, R, qs); ls = []
        for k in qs:
            y = x.copy(); y[R != k] = 0; n = s.camada(y, T[k], ver=c['ver'])
            if n: ls.append(n)
        return s.troca(cams, c, ls), '; '.join(f'não achei “{T[k]}”' for k in falta[1:]), [n['id'] for n in ls]
    def p_refazer(s, ia, cams, ids, area, a, comp, diz, sem):
        c = s.uma(cams, ids, area); return s.refaz(ia, cams, c, a.get('texto') or '', area, sem), '', [c['id']]
    def p_completar(s, ia, cams, ids, area, a, comp, diz, sem):
        c = s.uma(cams, ids, area); tx = (a.get('texto') or '').strip(); tx = f"{nomes.base(c['nome'])} ({tx})"[:200] if tx else ''
        if not ia: raise Falha('as outras IAs não estão ligadas nessa sessão')
        if area is not None:                                   # a forma e um guia: a IA pode passar um pouco dela pra fechar o desenho
            g = max(2, int(ni.distance_transform_edt(area).max() * .25)); n = s.completar(ia, cams, c, area=ni.binary_dilation(area, E8, g), texto=tx)
            if n is c: raise Falha('a área desenhada tem que encostar na camada e passar pra fora dela')
        else:
            n = s.completar(ia, cams, c, texto=tx)
            if n is c: raise Falha('não tem nada na frente dessa camada pra completar por baixo. Pra ela crescer pra fora, desenhe a forma com o lápis')
        return [n if y['id'] == c['id'] else y for y in cams], '', [c['id']]
    def p_unir(s, ia, cams, ids, area, a, comp, diz, sem):
        if len(ids) < 2: raise Falha('selecione duas camadas ou mais')
        sel = [c for c in cams if c['id'] in ids]; n = s.camada(np.array(s.monta(sel)), sel[0]['nome']); j = next(j for j, c in enumerate(cams) if c['id'] in ids); return [c for c in cams[:j] if c['id'] not in ids] + [n] + [c for c in cams[j:] if c['id'] not in ids], '', [n['id']]
    def p_renomear(s, ia, cams, ids, area, a, comp, diz, sem):
        c = s.uma(cams, ids, area); return [dict(x, nome=a['nome'][:80]) if x['id'] == c['id'] else x for x in cams], '', [c['id']]
    def p_faltou(s, ia, cams, ids, area, a, comp, diz, sem):
        """Peca que nao saiu: pede de novo so ela ao See-through, com a area como certeza quando ela foi desenhada."""
        nome = re.sub(r'^(a|o|as|os|uma?) ', '', (a.get('parte') or a.get('texto') or '').strip())[:60]; ps = pedido.partes(nome); nome = ps[0] if ps else nome; t = pedido.tag(nome); W, H = s.v['W'], s.v['H']; o = f"{s.dir}/img/{s.v['original']}"; l = pedido.lado(nome); av = ''
        if not nome: raise Falha('escreva o que faltou')
        peca = {'hair': 'front hair', 'eyes': 'eyewhite'}.get(t, t); m = None; S = s.tela()
        if area is not None: m = s.encosta(ia, np.dstack([S, np.full((H, W), 255, np.uint8)]), area)
        elif ia and t:
            try: m = s.achado(ia, o, nome, {}, W, H)
            except Falha as e: print('faltou', e, file=sys.stderr)
        R = None
        if peca and s.motor:
            q = None
            if peca in guia.CABECA:                            # de perto, na cabeca
                b = [c for c in cams if pedido.tag(c['nome']) in guia.CABECA + ['front hair', 'hair', 'eyes'] and c['h'] < .6 * H] or [c for c in cams if pedido.tag(c['nome']) in ('front hair', 'hair')]
                if b: rosto = [c for c in b if pedido.tag(c['nome']) == 'face'] or b; x0, y0, x1, y1 = min(c['x'] for c in rosto), min(c['y'] for c in rosto), max(c['x'] + c['w'] for c in rosto), max(c['y'] + c['h'] for c in rosto); f = .55 * max(x1 - x0, y1 - y0); q = [x0 - f, y0 - f, x1 + f, y1 + f]
                elif m is not None: ys, xs = np.nonzero(m); f = 1.5 * max(np.ptp(xs), np.ptp(ys)); q = [xs.min() - f, ys.min() - f, xs.max() + f, ys.max() + f]
                if q and m is not None and m.any(): ys, xs = np.nonzero(m); q = [min(q[0], xs.min() - 9), min(q[1], ys.min() - 9), max(q[2], xs.max() + 9), max(q[3], ys.max() + 9)]
                if q: q = [max(0, q[0] / W), max(0, q[1] / H), min(1, q[2] / W), min(1, q[3] / H)]
            sai = f'{s.dir}/tmp_parte'; aj = s.m['ajustes']; gs = [(peca, s.temp(m, 'guia'))] if m is not None and m.any() else []
            try: s.motor(dict(fn='parte', img=o, saida=sai, peca=peca, W=W, H=H, caixa=q, guias=gs, forca=aj['forca'], res=aj['res'], passos=aj['passos'], semente=aj['semente'] + 1 + sem), diz); R = np.array(Image.open(sai + '.png').convert('RGBA'))
            except Falha as e: print('parte', e, file=sys.stderr); av = str(e)
        if R is not None:
            z = R[..., 3] > 60
            if l and peca in pedido.PAR and z.any() and area is None: e = costura_meio(R) if z.sum() > 200 else z; z &= e if l == 'esquerda' else ~e; R[~ni.binary_dilation(z, E8, 2)] = 0
            if area is not None:                               # so o que tem a ver com a forma desenhada
                g = max(3, int(ni.distance_transform_edt(area).max() * .5)); perto = ni.binary_dilation(area, E8, g); lb, n = ni.label(z, E8); z &= np.isin(lb, np.unique(lb[area & z])) & (lb > 0) & perto; R[~ni.binary_dilation(z, E8, 1)] = 0
            if z.sum() < 40: R = None
        if R is None:
            if m is None or m.sum() < 30: raise Falha(f'o modelo não achou “{nome}” nessa imagem. Desenhe a forma com o lápis em cima do lugar e mande de novo')
            r, i, _ = s.criar(ia, cams, m, nome, comp); return r, 'recortei do desenho, porque o modelo não gerou essa peça', [i]
        z = R[..., 3] > 127; topo = s.topo(cams); igual = z & (np.abs(cv2.GaussianBlur(R[..., :3], (0, 0), 1.2).astype(int) - cv2.GaussianBlur(S, (0, 0), 1.2).astype(int)).max(2) < 48); igual = ni.binary_opening(igual, E8, 1); nova = s.camada(R, nome)
        if igual.sum() < .15 * z.sum():                        # quase toda escondida: entra atras de quem a cobre
            dona = np.bincount(topo[z & (topo >= 0)], minlength=len(cams)) if (z & (topo >= 0)).any() else np.zeros(len(cams)); p = 1 + max([i for i in range(len(cams)) if dona[i] > .05 * z.sum()], default=-1); return cams[:p] + [nova] + cams[p:], av, [nova['id']]
        r, i, _ = s.criar(ia, cams, igual, nome, comp, pronta=nova); return r, av, [i]
    # ---- expandir antes de recortar
    def expande_entrada(s, ia, d, diz):
        im = Image.open(f"{s.dir}/img/{s.m['entrada']}"); f = Image.new('RGBA', im.size, 'white'); f.alpha_composite(im.convert('RGBA')); S = np.array(f.convert('RGB')); R, (e, c), _ = s.estica(ia, S, d, diz); H, W = S.shape[:2]
        s.m.setdefault('antes', []).append({k: s.m.get(k) for k in ('entrada', 'tam', 'tem_alfa')} | dict(desl=[e, c, W, H])); s.m['antes'] = s.m['antes'][-20:]; s.m.update(entrada=s.guarda(Image.fromarray(R)), tam=[R.shape[1], R.shape[0]], tem_alfa=False); s.m['ajustes']['transparente'] = False; s.move_marcas(e, c, W, H, R.shape[1], R.shape[0]); s.grava()
    def estica(s, ia, S, d, diz):
        H, W = S.shape[:2]; e, c, di, b = (int(max(0, min(100, float(d.get(k, 0)))) / 100 * (W if k in 'ed' else H)) for k in ('e', 'c', 'd', 'b')); W2, H2 = W + e + di, H + c + b
        if W2 == W and H2 == H: raise Falha('escolha pelo menos um lado')
        if W2 * H2 > 30e6: raise Falha('ficaria grande demais')
        diz('expandindo a imagem'); N = np.pad(S, ((c, b), (e, di), (0, 0)), mode='edge'); m = np.ones((H2, W2), bool); m[c + 4 * (c > 0):c + H - 4 * (b > 0), e + 4 * (e > 0):e + W - 4 * (di > 0)] = False; sai = f'{s.dir}/tmp_sai.png'
        ia('pinta', img=s.temp(N, 'cam'), area=s.temp(m, 'area'), sai=sai, **(dict(texto=d['texto']) if d.get('texto') else dict(en='Extend this anime illustration beyond its borders. Continue the character, hair, clothes, line art, colors, shading and the same background seamlessly.')))
        return np.array(Image.open(sai).convert('RGB')), (e, c), m
    def move_marcas(s, e, c, W, H, W2, H2):
        """As marcas acompanham o desenho quando a tela muda de tamanho."""
        fx, fy = (lambda x: round((x * W + e) / W2, 5)), (lambda y: round((y * H + c) / H2, 5))
        for g in s.m.get('marcas', []):
            g['pts'] = [[fx(x), fy(y), l] for x, y, l in g['pts'] if 0 <= fx(x) <= 1 and 0 <= fy(y) <= 1]
            for t in g.get('tr', []): t['r'] = round(t['r'] * W / W2, 6); t['p'] = [[fx(x), fy(y)] for x, y in t['p']]
