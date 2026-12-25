"""Servidor do Plasmia: abas, fila de recortes e edicao de camadas. O Gradio cuida do link e do login; a tela e o editor.html.

Cada aba e uma pasta com img/ (PNGs que nunca mudam de conteudo) e aba.json. Uma versao e so uma lista de camadas apontando
pros PNGs; por isso desfazer e refazer e trocar de versao, e nada que ela fez se perde.
"""
import io, json, os, re, secrets, shutil, subprocess, sys, threading, time, zipfile
import cv2, numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import arruma, fatia, nomes, pedido
from pedido import Falha
from edita import Pedidos, tracos_bons
from scipy import ndimage as ni
AQUI = os.path.dirname(os.path.abspath(__file__)); LIMITE = 80 * 2**20
Image.MAX_IMAGE_PIXELS = 120_000_000
# o recorte entrega as pecas do See-through como sairam; completar, conferir, nomes e partes so se alguem pedir
PADRAO = dict(modelo='dois', res=1024, passos=30, mechas=1, partes=False, fundo=False, lados=True, amplia=True, semente=42, transparente=False, completar=False, conferir=False, nomes=False, rascunho=False, por_baixo=25, forca=2, prof=768, texto='')
MODELOS = dict(atual='modelo atual', artigo='modelo do artigo')
FAIXA = dict(res=(512, 2048), passos=(5, 80), mechas=(1, 40), semente=(0, 2**31 - 1), por_baixo=(5, 100), forca=(1, 3), prof=(512, 1024))

def limpa_nome(s, reserva='camada'): return re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]+', ' ', str(s)).strip(' .')[:80] or reserva
def ajusta(v):
    r = dict(PADRAO)
    for k in PADRAO:
        if k == 'modelo': r[k] = v[k] if (v or {}).get(k) in ('atual', 'artigo', 'dois') else PADRAO[k]
        elif k == 'texto': r[k] = str((v or {}).get(k) or '')[:1000]
        elif k in (v or {}): r[k] = bool(v[k]) if isinstance(PADRAO[k], bool) else int(max(FAIXA[k][0], min(FAIXA[k][1], int(v[k]))))
    r['res'] = r['res'] // 64 * 64; r['prof'] = r['prof'] // 64 * 64; return r
NOMES = {'front hair': 'cabelo da frente', 'back hair': 'cabelo de trás', 'hair': 'cabelo', 'headwear': 'chapéu ou enfeite', 'face': 'rosto', 'head': 'cabeça', 'irides': 'íris', 'eyebrow': 'sobrancelha', 'eyewhite': 'branco do olho',
    'eyelash': 'cílios', 'eyewear': 'óculos', 'ears': 'orelha', 'earwear': 'brinco ou fone', 'nose': 'nariz', 'mouth': 'boca', 'neck': 'pescoço', 'neckwear': 'gola ou laço', 'topwear': 'roupa de cima', 'handwear': 'braço e mão',
    'bottomwear': 'roupa de baixo', 'legwear': 'perna', 'footwear': 'pé', 'tail': 'rabo', 'wings': 'asa', 'objects': 'objeto', 'extra': 'pedaço solto', 'eyes': 'olhos',
    'eyel': 'olho direito', 'eyer': 'olho esquerdo', 'browl': 'sobrancelha direita', 'browr': 'sobrancelha esquerda', 'hairf': 'cabelo da frente', 'hairb': 'cabelo de trás'}
def portugues(n):
    """'front hair_mecha-3' -> 'franja mecha 3'; o -l do modelo e a esquerda do personagem, ou seja, a direita de quem olha."""
    m = re.fullmatch(r'([a-z ]+?)(_mecha-\d+)?(-[lr])?(-\d+)?(_mecha-\d+)?', n)
    if not m or m[1] not in NOMES: return n
    return NOMES[m[1]] + ({'-r': ' esquerda', '-l': ' direita'}.get(m[3], '')) + (' ' + m[4][1:] if m[4] else '') + ((m[2] or m[5] or '').replace('_mecha-', ' mecha '))
def marcas_boas(l):
    r = []
    for g in l[:24]:
        c = str(g['cor']); 
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', c): raise ValueError
        r.append(dict(cor=c, nome=limpa_nome(g.get('nome') or 'objeto', 'objeto'), pts=[[max(0., min(1., float(x))), max(0., min(1., float(y))), int(bool(l))] for x, y, l in g['pts'][:60]], tr=tracos_bons(g.get('tr'))))
    return r

class Ajudante:
    """Processo com as IAs de contorno, nomes e preenchimento. Um pedido por vez; se cair, liga de novo."""
    def __init__(s, cmd, env=None, log=None): s.cmd, s.env, s.log, s.p, s.t = cmd, env, log, None, threading.Lock()
    def __call__(s, fn, **d):
        with s.t:
            if s.p is None or s.p.poll() is not None:
                s.p = subprocess.Popen(s.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(s.log, 'a') if s.log else None, text=True, encoding='utf-8', env=s.env, start_new_session=True); s.le()
            s.p.stdin.write(json.dumps(dict(fn=fn, **d)) + '\n'); s.p.stdin.flush(); r = s.le()
        if 'erro' in r: raise Falha('a IA deu erro: ' + r['erro'][:200])
        return r
    def le(s):
        while True:
            l = s.p.stdout.readline()
            if not l: s.p = None; raise Falha('a IA parou no meio; tente de novo')
            if l.startswith('@@'): return json.loads(l[2:])
IA = ('fatiar', 'partes', 'marcas_vira', 'contorno', 'achar', 'completar', 'refazer_parte', 'expandir', 'pedir')

class Aba(Pedidos):
    CABELO_ = ('franja', 'mecha', 'ahoge', 'drill', 'maria', 'trança', 'coque', 'argola', 'rabo de cavalo')
    def __init__(s, raiz, id=None):
        s.ped = None; s.id = id or secrets.token_hex(6); s.dir = f'{raiz}/{s.id}'; s.t = threading.RLock()
        if id:
            s.m = json.load(open(s.dir + '/aba.json', encoding='utf-8')); s.m.update(tarefa='', ajustes=ajusta(s.m['ajustes']))
            if s.m['sit'] in ('fila', 'recortando'): s.m.update(sit='interrompida', k=0, etapa='')
        else:
            os.makedirs(s.dir + '/img'); s.m = dict(id=s.id, nome='', criada=time.time(), sit='nova', k=0, etapa='', msg='', ajustes=dict(PADRAO), entrada='', tem_alfa=False, vers=[], pos=-1, rev=0)
    def grava(s):
        s.m['rev'] += 1; p = s.dir + '/aba.json'; json.dump(s.m, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False); os.replace(p + '.tmp', p)
    @property
    def v(s): return s.m['vers'][s.m['pos']] if s.m['pos'] >= 0 else None
    def resumo(s): return {k: s.m[k] for k in ('id', 'nome', 'sit', 'k', 'etapa', 'msg', 'rev')} | {k: s.m.get(k) for k in ('tarefa', 'recado')}
    def tudo(s):
        m = {k: x for k, x in s.m.items() if k != 'vers'}; m.update(versao=s.v, desfaz=s.m['vers'][s.m['pos']]['acao'] if s.m['pos'] > 0 else '', refaz=s.m['vers'][s.m['pos'] + 1]['acao'] if s.m['pos'] + 1 < len(s.m['vers']) else ''); m['antes'] = len(s.m.get('antes', []))
        if not s.v and m['antes']: m['desfaz'] = 'expandir'
        return m
    def guarda(s, im, comp=1):
        n = secrets.token_hex(8) + '.png'; im.save(f'{s.dir}/img/{n}', compress_level=comp); return n
    def nova(s, acao, camadas, **mais):
        pr = {c['id']: c['presa'] for c in (s.v or {}).get('camadas', []) if c.get('presa')}; ids = {c['id'] for c in camadas}
        for c in camadas:
            if c['id'] in pr and pr[c['id']] in ids: c.setdefault('presa', pr[c['id']])
        b = s.v or {}; v = dict(W=b.get('W'), H=b.get('H'), original=b.get('original')); v.update({'entrada': b['entrada']} if b.get('entrada') else {}); v.update(mais); v.update(acao=acao, camadas=camadas, ped=s.ped)
        s.m['vers'] = s.m['vers'][:s.m['pos'] + 1] + [v]; s.m['vers'] = s.m['vers'][-150:]; s.m['pos'] = len(s.m['vers']) - 1; s.grava()
    # ---- pixels
    def cheia(s, c):
        t = Image.new('RGBA', (s.v['W'], s.v['H'])); t.paste(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'), (c['x'], c['y'])); return np.array(t)
    def molde(s, c, cams):
        """Camada presa na de baixo (iris no branco do olho): transparencia da outra, no tamanho dela. None = solta."""
        o = next((x for x in cams if x['id'] == c.get('presa')), None)
        if not o: return None
        t = Image.new('L', (c['w'], c['h'])); t.paste(Image.open(f"{s.dir}/img/{o['arq']}").convert('RGBA').getchannel('A'), (o['x'] - c['x'], o['y'] - c['y'])); return t
    def aberta(s, c, cams):
        """Imagem da camada como ela aparece, ja com o molde."""
        im = Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'); g = s.molde(c, cams)
        if g: im.putalpha(ImageChops.multiply(im.getchannel('A'), g))
        return im
    def vista(s, c, cams): t = Image.new('RGBA', (s.v['W'], s.v['H'])); t.paste(s.aberta(c, cams), (c['x'], c['y'])); return np.array(t)
    def camada(s, a, nome, **mais):
        b = Image.fromarray(a[..., 3]).point(lambda v: 255 if v > 2 else 0).getbbox()
        if not b: return None
        im = Image.fromarray(np.ascontiguousarray(a)).crop(b); return dict(dict(id=secrets.token_hex(5), nome=limpa_nome(nome), ver=True), **mais, arq=s.guarda(im), x=b[0], y=b[1], w=im.width, h=im.height)
    def monta(s, cams, esc=1.):
        W, H = round(s.v['W'] * esc), round(s.v['H'] * esc); t = Image.new('RGBA', (W, H))
        for c in reversed(cams):
            im = s.aberta(c, cams); x, y = round(c['x'] * esc), round(c['y'] * esc)
            if esc != 1: im = im.resize((max(1, round(im.width * esc)), max(1, round(im.height * esc))), Image.BILINEAR)
            t.alpha_composite(im.crop((0, 0, min(im.width, W - x), min(im.height, H - y))), (x, y))
        return t
    # ---- edicoes
    def op(s, d):
        with s.t:
            tipo = d.get('op')
            if tipo in ('desfazer', 'refazer'):
                if s.m.get('tarefa'): raise Falha('espere terminar: ' + s.m['tarefa'])
                p = s.m['pos'] + (1 if tipo == 'refazer' else -1)
                if tipo == 'desfazer' and not s.v and s.m.get('antes'):      # expandir antes do recorte
                    a = s.m['antes'].pop(); e, c, W, H = a.pop('desl'); W2, H2 = s.m['tam']; s.m.update(a); s.move_marcas(-e, -c, W2, H2, W, H); s.grava(); return ''
                if not 0 <= p < len(s.m['vers']): raise Falha('não tem mais o que ' + tipo)
                x, y = s.v, s.m['vers'][p]; k = y if tipo == 'refazer' else x; s.m['pos'] = p
                if k.get('desl'): e, c, W, H = k['desl']; W2, H2 = k['W'], k['H']; s.move_marcas(*((e, c, W, H, W2, H2) if tipo == 'refazer' else (-e, -c, W2, H2, W, H)))
                s.grava(); return ''
            if tipo == 'marcas': s.m['marcas'] = marcas_boas(d['marcas']); s.grava(); return ''
            if s.m.get('tarefa') and tipo not in ('ver', 'ajustes', 'nome_aba'): raise Falha('espere terminar: ' + s.m['tarefa'])
            s.ped = {k: x for k, x in d.items() if k != 'laco'}
            if tipo == 'nome_aba': s.m['nome'] = limpa_nome(d['nome'], 'imagem'); s.grava(); return ''
            if tipo == 'ajustes': s.m['ajustes'] = ajusta(d['ajustes']); s.grava(); return ''
            if tipo == 'peca':                                 # a imagem ja e uma peca recortada: vira camada sem passar pelo See-through
                if s.v: raise Falha('essa aba já tem camadas')
                im = Image.open(f"{s.dir}/img/{s.m['entrada']}")
                if not s.m.get('tem_alfa'): raise Falha('essa imagem não tem fundo transparente, então não dá pra saber o que é a peça')
                im = im.convert('RGBA'); im.thumbnail((2560, 2560), Image.LANCZOS); f = Image.new('RGBA', im.size, 'white'); f.alpha_composite(im); s.m['vers'] = [dict(W=im.width, H=im.height, original=s.guarda(f.convert('RGB')), acao='abrir peça', camadas=[])]; s.m['pos'] = 0
                s.v['camadas'] = [s.camada(np.array(im), d.get('nome') or s.m['nome'])]; s.m['sit'] = 'pronta'; s.grava(); return ''
            if not s.v: raise Falha('essa aba ainda não tem camadas')
            if d.get('pos') is not None and d['pos'] != s.m['pos']: raise Falha('a aba mudou enquanto isso; tente de novo')
            cams = [dict(c) for c in s.v['camadas']]; por = {c['id']: c for c in cams}
            def pega(i):
                if i not in por: raise Falha('essa camada não existe mais')
                return por[i]
            if tipo == 'ver':                                  # esconder nao entra no desfazer
                for i in d['ids']: pega(i)['ver'] = bool(d['ver'])
                s.v['camadas'] = cams; s.grava(); return ''
            if tipo == 'ordem':
                if sorted(d['ids']) != sorted(por): raise Falha('a lista mudou; tente de novo')
                if d['ids'] == [c['id'] for c in cams]: return ''
                s.nova('mudar a ordem', [por[i] for i in d['ids']]); return ''
            if tipo == 'renomear': c = pega(d['id']); c['nome'] = limpa_nome(d['nome']); s.nova('renomear', cams); return ''
            if tipo == 'apagar':
                ids = {pega(i)['id'] for i in d['ids']}; s.nova('apagar camada', [c for c in cams if c['id'] not in ids]); return ''
            if tipo == 'erro':                                 # a correcao fica guardada como exemplo pro treino
                ids = [pega(i)['id'] for i in d['ids']]; s.m.setdefault('erros', []).append(dict(pos=s.m['pos'], quando=time.time(), ids=ids, nomes=[por[i]['nome'] for i in ids], motivo=str(d.get('motivo', ''))[:500], certo=str(d.get('nome', ''))[:80]))
                if d.get('nome') and str(d['nome']).strip():
                    for k, i in enumerate(ids, 1): por[i]['nome'] = limpa_nome(d['nome']) + (f' {k}' if len(ids) > 1 else '')
                    s.nova('corrigir o nome', cams)
                else: s.grava()
                return ''
            if tipo == 'unir': return s.unir(cams, [pega(i) for i in dict.fromkeys(d['ids'])], d.get('nome'))
            if tipo == 'dividir': return s.dividir(cams, pega(d['id']), int(d['n']))
            if tipo == 'mechas': return s.mechas(cams, {pega(i)['id'] for i in d.get('ids') or [c['id'] for c in cams if c['nome'].startswith('cabelo')]}, int(d['n']))
            if tipo == 'mover': return s.mover(cams, pega(d['de']), por.get(d.get('para')), d)
            raise Falha('edição desconhecida')
    def unir(s, cams, quais, nome):
        ids = {c['id'] for c in quais}
        if len(ids) < 2: raise Falha('selecione duas camadas ou mais')
        sel = [c for c in cams if c['id'] in ids]; uma = s.camada(np.array(s.monta(sel)), nome or sel[0]['nome'])
        # onde a camada unida entra: a altura em que o desenho muda menos
        esc = min(1, 500 / max(s.v['W'], s.v['H'])); antes = np.array(s.monta(cams, esc)).astype(int); idx = [i for i, c in enumerate(cams) if c['id'] in ids]; melhor = None
        for corte in range(idx[0], idx[-1] + 1):
            if melhor and cams[corte]['id'] in ids and corte != idx[-1]: continue
            r = [c for c in cams[:corte] if c['id'] not in ids] + [uma] + [c for c in cams[corte:] if c['id'] not in ids]
            m = (np.abs(np.array(s.monta(r, esc)).astype(int) - antes).max(2) > 40).sum() / max(1, (antes[..., 3] > 40).sum())
            if melhor is None or m < melhor[0] - 1e-6: melhor = (m, r)
        s.nova(f'unir {len(sel)} camadas', melhor[1])
        return f'Uni, mas {melhor[0] * 100:.1f}% do desenho mudou porque havia outra camada no meio. Se não gostar, é só desfazer.' if melhor[0] > .004 else ''
    def dividir(s, cams, c, n):
        if not 2 <= n <= 40: raise Falha('escolha de 2 a 40 partes')
        try: ps = arruma.divide(np.array(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA')), n)
        except ValueError as e: raise Falha(str(e))
        novas = []
        for p in ps:
            q = s.camada(p, c['nome'])
            if q: q['x'] += c['x']; q['y'] += c['y']; q['ver'] = c['ver']; novas.append(q)
        for i, q in enumerate(sorted(novas, key=lambda q: q['x'] + q['w'] / 2), 1): q['nome'] = f"{c['nome']} {i}"
        i = next(i for i, x in enumerate(cams) if x['id'] == c['id']); s.nova(f'dividir em {len(novas)}', cams[:i] + novas + cams[i + 1:]); return ''
    ia = None                                                  # o Plasmia poe aqui o ajudante
    def divisoes(s, c, e=1): return None                        # as divisoes vem so das linhas do desenho
    def cachos(s, c, n):
        """[(lado, camada)] das mechas. Peca grande e analisada em tamanho medio, que e o que a rede conhece, e cortada no tamanho cheio."""
        im = Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'); E = s.divisoes(c, 1300 / max(im.size))
        if max(im.size) <= 1300: return arruma.mechas(np.array(im), n, E=E)
        e = 1300 / max(im.size); q = im.resize((max(1, round(im.width * e)), max(1, round(im.height * e))), Image.BILINEAR); ps = arruma.mechas(np.array(q), n, E=E); a = np.array(im)
        if len(ps) < 2: return ps
        R = np.full((q.height, q.width), -1)
        for k in reversed(range(len(ps))): R[ps[k][1][..., 3] > 60] = k
        iy, ix = ni.distance_transform_edt(R < 0, return_distances=False, return_indices=True); R = cv2.resize(R[iy, ix].astype(np.uint8), im.size, interpolation=cv2.INTER_NEAREST); o = []
        for k, (l, _) in enumerate(ps): x = a.copy(); x[R != k] = 0; o.append((l, x))
        return o
    def mechas(s, cams, ids, n):
        if not ids: raise Falha('não achei camada de cabelo; selecione qual é')
        if not 2 <= n <= 40: raise Falha('escolha de 2 a 40 mechas')
        area = {c['id']: int((np.array(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'))[..., 3] > 60).sum()) for c in cams if c['id'] in ids}; tot = max(1, sum(area.values())); out = []; fez = 0
        for c in cams:
            if c['id'] not in ids: out.append(c); continue
            im = np.array(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA')); ps = [(l, q) for l, p in s.cachos(c, max(2, round(n * area[c['id']] / tot))) if (q := s.camada(p, c['nome'], ver=c['ver']))]
            if len(ps) < 2: out.append(c); continue
            for l, q in ps: q['x'] += c['x']; q['y'] += c['y']
            for l in {l for l, _ in ps}:
                g = sorted((q for k, q in ps if k == l), key=lambda q: q['x'] + q['w'] / 2)
                for i, q in enumerate(g, 1): q['nome'] = c['nome'] + l + (f' mecha {i}' if len(g) > 1 else '')
            out += [q for _, q in ps]; fez += len(ps)
        if not fez: return 'Não achei linhas de mecha nesse cabelo. Dá pra usar o Dividir ou o laço.'
        s.nova(f'separar {fez} mechas', out); return ''
    def mover(s, cams, de, para, d):
        if para is de: raise Falha('escolha uma camada de destino diferente')
        W, H = s.v['W'], s.v['H']; ps = [(float(x) * 4, float(y) * 4) for x, y in d['laco'][:4000]]
        if len(ps) < 3: raise Falha('contorne o pedaço com o laço')
        m = Image.new('L', (W * 4, H * 4)) if W * H < 4e6 else None
        if m is None: m = Image.new('L', (W, H)); ps = [(x / 4, y / 4) for x, y in ps]
        ImageDraw.Draw(m).polygon(ps, fill=255); m = np.array(m.resize((W, H), Image.BOX) if m.width != W else m) > 127
        a = s.cheia(de); z = m & (a[..., 3] > 0)
        if (a[z][:, 3] > 20).sum() < 4: raise Falha(f"não tem nada de “{de['nome']}” dentro do laço")
        ped = a.copy(); ped[~z] = 0; a[z] = 0
        i = next(k for k, c in enumerate(cams) if c['id'] == de['id']); resto = s.camada(a, de['nome'], id=de['id'], ver=de['ver'])
        if para is None:
            nova = s.camada(ped, d.get('nome') or de['nome'] + ' (pedaço)'); cams[i:i + 1] = [nova] + ([resto] if resto else []); s.nova('separar um pedaço', cams); return ''
        j = next(k for k, c in enumerate(cams) if c['id'] == para['id']); b = Image.fromarray(s.cheia(para)); p = Image.fromarray(ped)
        if i < j: b.alpha_composite(p)                         # quem estava na frente continua na frente
        else: p.alpha_composite(b); b = p
        cams[j] = s.camada(np.array(b), para['nome'], id=para['id'], ver=para['ver'])
        if resto: cams[i] = resto
        else: del cams[i]
        s.nova(f"mover um pedaço pra “{para['nome']}”", cams); return ''
    # ---- edicoes com IA (rodam no fundo; ia = o ajudante)
    def tela(s): return np.array(Image.open(f"{s.dir}/img/{s.v['original']}").convert('RGB'))
    def do_fundo(s):
        """Mascara do que e fundo no desenho: o que foi tirado, ou a cor da borda quando ele e liso."""
        im = Image.open(f"{s.dir}/img/{s.v['original']}")
        if 'A' in im.getbands():
            al = np.array(im.getchannel('A'))
            if (al < 30).mean() > .02: return al < 30
        S = np.array(im.convert('RGB')); return np.abs(S.astype(int) - np.median(s.borda(S), 0)).max(2) < 60
    def borda(s, S): return np.concatenate([S[:6].reshape(-1, 3), S[-6:].reshape(-1, 3), S[:, :6].reshape(-1, 3), S[:, -6:].reshape(-1, 3)]).astype(int)
    def temp(s, a, nome):
        p = f'{s.dir}/tmp_{nome}.png'; Image.fromarray(a if a.ndim == 3 else (a * 255).astype(np.uint8)).save(p, compress_level=1); return p
    def topo(s, cams):
        t = np.full((s.v['H'], s.v['W']), -1)
        for i in reversed(range(len(cams))):
            c = cams[i]; a = np.array(s.aberta(c, cams))[..., 3] > 127; t[c['y']:c['y'] + c['h'], c['x']:c['x'] + c['w']][a] = i
        return t
    def poligono(s, laco):
        m = Image.new('L', (s.v['W'], s.v['H'])); ps = [(float(x), float(y)) for x, y in laco[:4000]]
        if len(ps) < 3: raise Falha('contorne o pedaço com o laço')
        ImageDraw.Draw(m).polygon(ps, fill=255); return np.array(m) > 127
    def folga(s, nome):
        """Ate onde completar sozinho, em % do tamanho da peca. Rosto e tronco ja saem quase inteiros: longe deles a IA so inventa."""
        n = nomes.base(nome); teto = next((v for k, v in dict(rosto=5, camis=10, jaqueta=10, blusa=10, casaco=10, vestido=10, uniforme=10, colete=10, saia=12, bra=12, perna=12, meia=12, pesco=22).items() if n.startswith(k)), 100)
        return min(teto, s.m['ajustes']['por_baixo'])
    def alcance(s, m, pct):
        ys, xs = np.nonzero(m); return max(12, max(np.ptp(ys), np.ptp(xs)) * pct / 100) if len(ys) else 12
    def cortada(s, cams, c, topo=None):
        """Quanto da divisa com quem esta na frente e corte seco, sem nada por baixo. O See-through ja completa quase tudo: so quem esta mesmo cortada precisa de mais."""
        i = next(k for k, x in enumerate(cams) if x['id'] == c['id']); topo = s.topo(cams) if topo is None else topo; m = s.cheia(c)[..., 3] > 127; v = m & (topo == i); fr = (topo >= 0) & (topo < i); e8 = np.ones((3, 3))
        linha = v & ni.binary_dilation(fr, e8, 2); por = ni.distance_transform_edt(~(m & fr)) if (m & fr).any() else np.full(m.shape, 1e3)
        if linha.sum() < 25: return 0.
        fundo_ = ni.maximum_filter(ni.distance_transform_edt(m & (fr | v)) * (m & fr), 9); return float((linha & ((por > 4) | (fundo_ < max(2, .004 * max(m.shape))))).sum() / linha.sum())
    def completar(s, ia, cams, c, atras=None, texto='', pct=None, area=None):
        """Faz crescer a camada por baixo de quem esta na frente dela."""
        a = s.cheia(c); m = a[..., 3] > 60; i = next(k for k, x in enumerate(cams) if x['id'] == c['id'])
        if not m.any(): return c
        frente = [x for x in cams[:i] if x['ver'] and (atras is None or x['id'] in atras)] if atras is None else [x for x in cams if x['id'] in atras]
        livre = area is not None
        if area is None:
            area = np.zeros_like(m)
            for x in frente: area |= s.vista(x, cams)[..., 3] > 127
            area &= ni.distance_transform_edt(~m) <= s.alcance(m, pct or s.folga(c['nome']))
        area &= ~(a[..., 3] > 250)
        lab, n = ni.label(area | m, np.ones((3, 3))); area &= np.isin(lab, np.unique(lab[m]))       # tem que encostar na peca
        if area.sum() < max(40, .004 * m.sum()): return c
        sai = f'{s.dir}/tmp_sai.png'; ia('completa', camada=s.temp(a, 'cam'), area=s.temp(area, 'area'), nome=texto or nomes.base(c['nome']), ref=f"{s.dir}/img/{s.v['original']}", sai=sai)
        R = np.array(Image.open(sai).convert('RGBA'))
        if not livre:                                          # o desenho visivel nunca muda: o que e novo so fica onde quem esta na frente tampa por inteiro
            ate = i if atras is None else 1 + max(k for k, x in enumerate(cams) if x['id'] in atras); v = np.ones(m.shape, np.float32)
            for x in cams[:ate]:
                if x['ver'] and x['id'] != c['id']: v *= 1 - s.vista(x, cams)[..., 3] / 255.
            R = np.where((v > .015)[..., None], a, R)
        r = s.camada(R, c['nome'], id=c['id'], ver=c['ver']); return r or c
    COM_FORRO = ('chapéu', 'boina', 'boné', 'cartola', 'gorro', 'capuz')
    def forro(s, ia, cams, diz=lambda x: None):
        """Parte de dentro do chapeu: fica atras da cabeca, entao vira camada propria, la no fundo. O desenho nao muda."""
        for c in [c for c in cams if nomes.base(c['nome']).startswith(s.COM_FORRO)]:
            if any(x['nome'] == c['nome'] + ' por dentro' for x in cams): continue
            a = s.cheia(c); m = a[..., 3] > 127; pt = cv2.findNonZero(m.astype(np.uint8)); topo = s.topo(cams); z = np.zeros(m.shape, np.uint8)
            if pt is None: continue
            cv2.fillConvexPoly(z, cv2.convexHull(pt), 1); cab = np.isin(topo, [i for i, x in enumerate(cams) if x['nome'].startswith(('cabelo', 'rosto', 'franja', 'mecha', 'sobrancelha', 'olho', 'íris', 'branco', 'cílios', 'orelha', *s.CABELO_))])
            ys = np.where(m.any(0), m.shape[0] - 1 - m[::-1].argmax(0), m.shape[0]); z = (z > 0) & ~m & (np.arange(m.shape[0])[:, None] > ys) & cab; l, n = ni.label(ni.binary_opening(z, np.ones((3, 3)), 2)); q = np.bincount(l.ravel()); q[0] = 0      # so embaixo da aba, e so onde a cabeca tampa
            if not n or q.max() < .04 * m.sum(): continue
            z = np.isin(l, np.nonzero(q > .1 * q.max())[0]); diz(f"fazendo a parte de dentro de “{c['nome']}”"); area = ni.binary_dilation(z, np.ones((3, 3)), 6) & (cab | m) ; sai = f'{s.dir}/tmp_sai.png'; b = a.copy(); b[ni.binary_dilation(z, np.ones((3, 3)), 5) & m] = 0
            ia('completa', camada=s.temp(b, 'cam'), area=s.temp(area, 'area'), nome=nomes.base(c['nome']), en='underside and inner lining of the hat brim, seen from below, dark shaded fabric inside the hat', sai=sai); R = np.array(Image.open(sai).convert('RGBA')); R[~area] = 0
            bom = (R[..., 3] > 200) & area
            if bom.sum() < .4 * z.sum(): continue
            falta = area & ~bom; k = ni.distance_transform_edt(~bom, return_distances=False, return_indices=True); liso = cv2.GaussianBlur(R[k[0], k[1]][..., :3], (0, 0), max(3, m.shape[0] / 160)); R[falta, :3] = liso[falta]      # onde a pintura falhou, continua a cor do lado
            al = cv2.GaussianBlur(ni.binary_closing(area, np.ones((3, 3)), 3).astype(np.float32), (0, 0), 1.5); R[..., 3] = np.where(cab | m, np.clip(al * 2 - .5, 0, 1) * 255, 0)
            d = s.camada(R, c['nome'] + ' por dentro'); fim = 1 + max(i for i, x in enumerate(cams) if x['nome'].startswith(('cabelo', 'rosto', *s.CABELO_))); q = cams[:fim] + [d] + cams[fim:]
            if (np.abs(np.array(s.monta(q)).astype(int) - np.array(s.monta(cams))).max(2) > 40).sum() < 60: cams = q
        return cams
    def limpa_cilios(s, cams):
        """Pontinho colorido que nao e do cilio (mecha que passou por cima): volta pro cabelo da frente, ou sai se nao aparece."""
        e8 = np.ones((3, 3)); f = list(cams); S = s.tela()
        for i, c in enumerate(cams):
            if not c['nome'].startswith(('cílios', 'sobrancelha')): continue
            a = s.cheia(c); m = a[..., 3] > 8; l, n = ni.label(m, e8)
            if (a[..., 3] > 120).sum() < 60: continue
            lab = cv2.cvtColor(a[..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB); med = np.median(lab[a[..., 3] > 120], 0); longe = m & (np.linalg.norm(lab[..., 1:] - med[1:], axis=2) > 12) & (lab[..., 0] > med[0] + 15) & (lab[..., 1] < med[1] + 2); l, n = ni.label(longe, e8); q = np.bincount(l.ravel()); q[0] = 0; z = (q >= 3)[l] & (l > 0)      # tom quente e a pele na borda do cilio: fica
            if not z.any() or z.sum() > .08 * m.sum(): continue
            z = ni.binary_dilation(z, e8, 1) & m; v = z & (s.topo(f) == i); k = next((j for j, x in enumerate(f) if x['nome'].startswith(('cabelo da frente', 'franja'))), None); a[z] = 0; g = list(f); g[i] = s.camada(a, c['nome'], id=c['id'], ver=c['ver'])
            if v.any() and k is not None: b = s.cheia(f[k]); b[v, :3] = S[v]; b[v, 3] = 255; g[k] = s.camada(b, f[k]['nome'], id=f[k]['id'], ver=f[k]['ver'])
            if all(g) and s.muda(f, g) <= 12 + .6 * z.sum(): f = g
        return f
    def cor_fiel(s, cams):
        """Onde a peca aparece, a cor e a do desenho. O modelo e o aumento mudam o tom do traco (marrom virava vermelho) e salpicam o contorno.
        Na divisa de duas pecas, cada pixel vai pra peca com que ele combina."""
        S = s.tela(); topo = s.topo(cams); dt = ni.distance_transform_edt; e8 = np.ones((3, 3)); v = np.ones(topo.shape, np.float32); livre = np.zeros(topo.shape, bool); A = {}; miolo = np.zeros(topo.shape, bool); olho = ('íris', 'cílios', 'branco', 'sobrancelha', 'boca', 'nariz')
        cx = lambda c, g=6: np.s_[max(0, c['y'] - g):c['y'] + c['h'] + g, max(0, c['x'] - g):c['x'] + c['w'] + g]
        for i, c in enumerate(cams):
            if not c['ver']: continue
            x = s.vista(c, cams)[..., 3]; livre |= (topo == i) & (v > .985); v *= 1 - x / 255.; A[i] = s.cheia(c)
        for i, a in A.items():
            k = cx(cams[i]); meu = (topo[k] == i) & livre[k]; miolo[k] |= meu & (a[k][..., 3] >= 250) & (dt(np.pad(meu, 1))[1:-1, 1:-1] >= 2)
        mexeu = set()
        for i, a in A.items():
            k = cx(cams[i]); t_, m_, S_ = topo[k], miolo[k], S[k]; M = m_ & (t_ == i); n = a[k]
            lisa = cams[i]['nome'].startswith(('rosto', 'branco', 'pescoço'))      # peca lisa: linha de outra peca (cilio, mecha, boca) nao pode ficar carimbada nela
            if lisa:                                           # traco do desenho que ninguem tem (a boca fininha, a ponta do cilio): vai pra peca da frente mais perto
                dif = np.abs(S_.astype(int) - n[..., :3]).max(2); L = (t_ == i) & livre[k] & (n[..., 3] >= 250) & (dif > 40); M = M & (dif <= 40); F = np.full(L.shape, -1)
                for h in sorted((h for h in A if h < i), reverse=True): F[A[h][k][..., 3] > 127] = h
                if L.any() and (F >= 0).any():
                    ds, ix = dt(F < 0, return_indices=True); don = F[tuple(ix)]; l, nl = ni.label(L, e8)
                    for h in [h for h in A if h < i and cams[h]['nome'].startswith(('boca', 'nariz'))]:
                        o = cams[h]; y0, x0 = k[0].start, k[1].start; z = np.zeros_like(L); z[max(0, o['y'] - y0 - 8):o['y'] - y0 + o['h'] + 8, max(0, o['x'] - x0 - 8):o['x'] - x0 + o['w'] + 8] = True; q_ = np.bincount(l[z], minlength=nl + 1) > .8 * np.bincount(l.ravel(), minlength=nl + 1); q_[0] = False; don[q_[l]] = h; ds[q_[l]] = 0
                    for h in np.unique(don[L & (ds <= 5)]):
                        z = L & (ds <= 5) & (don == h); b = A[h][k]; b[z, :3] = S_[z]; b[z, 3] = 255; mexeu.add(int(h))
            if M.sum() < 20: continue
            if lisa: n[M, :3] = S_[M]; mexeu.add(i); continue
            n[M, :3] = S_[M]; mexeu.add(i); ve = (t_ == i) & livre[k] & (n[..., 3] > 0) & ~M; q = S_[tuple(dt(~M, return_distances=False, return_indices=True))].astype(int); d = np.abs(S_.astype(int) - q).max(2)
            O = m_ & (t_ != i); perto = np.zeros_like(ve); dv = np.full(d.shape, 999); dono = np.full(d.shape, -1)
            if O.any(): dist, ix = dt(~O, return_indices=True); perto = dist <= 4.5; dv = np.abs(S_.astype(int) - S_[tuple(ix)]).max(2); dono = t_[tuple(ix)]
            meia = ve & (n[..., 3] < 250); cheio = ve & ~meia; ruim = cheio & perto & (d > 40) & (dv + 15 < d)
            if cams[i]['nome'].startswith(olho): ruim[:] = False
            else: ruim &= ~np.isin(dono, [j for j in A if cams[j]['nome'].startswith(olho)])
            certo = cheio & ~ruim & (perto | (d < np.abs(n[..., :3].astype(int) - q).max(2))); n[certo, :3] = S_[certo]; n[meia & (d > 25), :3] = q[meia & (d > 25)]; n[meia & (d <= 25), :3] = S_[meia & (d <= 25)]
            dela = meia & perto & (d > 40) & (dv + 15 < d) & (dono > i) & (not cams[i]['nome'].startswith(olho)); n[dela] = 0
            for j in np.unique(dono[dela]): z = dela & (dono == j); b = A[j][k]; b[z, :3] = S_[z]; b[z, 3] = 255; mexeu.add(int(j))
            raso = (t_ == i) & ~livre[k] & (n[..., 3] >= 250)  # aparece por baixo da beirada meio transparente de quem esta na frente
            n[raso, :3] = np.where((d <= 40)[..., None], S_, q)[raso]
            for h in [h for h in A if h < i]:
                b = A[h][k]; z = raso & (b[..., 3] > 0)
                if not z.any(): continue
                mexeu.add(h)
                if cams[h]['nome'].startswith(olho): b[z, :3] = S_[z]
                else: b[z & (d <= 40)] = 0; b[z & (d > 40), :3] = S_[z & (d > 40)]; b[z & (d > 40), 3] = 255
            for j in np.unique(dono[ruim]):                    # quem esta na frente fica com o pixel; quem esta atras continua por baixo
                z = ruim & (dono == j); b = A[j][k]; b[z, :3] = S_[z]; b[z, 3] = 255; mexeu.add(int(j)); n[z, :3] = q[z]
                if j > i: n[z, 3] = 0
        f = []
        for i, c in enumerate(cams): y = s.camada(A[i], c['nome'], **{k: z for k, z in c.items() if k not in ('nome', 'arq', 'x', 'y', 'w', 'h')}) if i in mexeu else None; f.append(y or c)
        return f
    def costura(s, cams):
        """Linha fina e pontilhada onde o que se ve encontra o que foi inventado por baixo. Some quando ela corre junto da divisa; traco de verdade, que atravessa, fica."""
        topo = s.topo(cams); e8 = np.ones((3, 3)); f = []; dt = ni.distance_transform_edt
        for i, c in enumerate(cams):
            f.append(c); g = 12; k = np.s_[max(0, c['y'] - g):c['y'] + c['h'] + g, max(0, c['x'] - g):c['x'] + c['w'] + g]
            if not c['ver'] or c['nome'].startswith(('cílios', 'sobrancelha', 'boca', 'nariz', 'sobra', 'enfeites')): continue
            A = s.cheia(c); a = A[k]; m = a[..., 3] > 200; v = (topo[k] == i) & m; h = m & ~v
            if v.sum() < 60 or h.sum() < 60: continue
            dv, dh = dt(~v), dt(~h); faixa = m & (dv < 4) & (dh < 4) & (dt(np.pad(m, 1))[1:-1, 1:-1] > 3); q = a[..., :3].copy(); q[~m] = a[tuple(dt(~m, return_distances=False, return_indices=True))][~m][:, :3]
            med = np.stack([cv2.medianBlur(q[..., j].copy(), 9) for j in range(3)], 2); fino = m & (np.abs(q.astype(int) - med).max(2) > 10); l, n = ni.label(fino, e8)
            if not n: continue
            tot = np.bincount(l.ravel(), minlength=n + 1); den = np.bincount(l[faixa], minlength=n + 1); z = fino & (den >= .6 * tot)[l] & (l > 0); z = ni.binary_dilation(z, e8) & faixa & (np.abs(q.astype(int) - med).max(2) > 5)
            if not c['nome'].startswith(('rosto', 'branco', 'pescoço', 'íris')): z &= dh < 1.5
            if z.sum() < 6: continue
            a[z, :3] = med[z]; x = s.camada(A, c['nome'], **{w: y for w, y in c.items() if w not in ('nome', 'arq', 'x', 'y', 'w', 'h')}); f[-1] = x or c
        return f
    def fecha_borda(s, cams):
        """Dentinhos no contorno do braco e da perna: o traco que ficou com o cabelo de tras volta pra peca. O desenho e o mesmo."""
        S = s.tela(); e8 = np.ones((3, 3)); g = max(3, round(max(s.v['W'], s.v['H']) / 420)); fundo = s.do_fundo()
        for c in [c for c in cams if c['nome'].startswith(('braço', 'perna'))]:
            i = next(k for k, x in enumerate(cams) if x['id'] == c['id']); a = s.cheia(c); m = a[..., 3] > 127; t = s.topo(cams); z = ni.binary_closing(np.pad(m, g + 1), e8, g)[g + 1:-g - 1, g + 1:-g - 1] & ~m & ((t > i) & (S.max(2) < 150) | (t < 0) & ~fundo) & ni.binary_dilation(m, e8, g)
            if z.sum() < 12: continue
            a[z, :3] = S[z]; a[z, 3] = 255; n = s.camada(a, c['nome'], id=c['id'], ver=c['ver']); f = [n if x['id'] == c['id'] else x for x in cams]
            if s.muda(cams, f) <= .1 * z.sum() + 12 + (z & (t < 0)).sum(): cams = f
        return cams
    def fundo_preso(s, cams):
        """Resto do fundo liso e colorido que ficou no braco ou na perna (o vao entre a manga e o antebraco)."""
        ent = s.m.get('entrada'); ent = f"{s.dir}/img/{ent}" if ent else ''      # a cor vem da imagem que ela mandou: na de trabalho o fundo ja saiu
        try: b = s.borda(np.array(Image.open(ent).convert('RGB')))
        except OSError: b = s.borda(s.tela())
        lab = lambda x: cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2LAB); q = lab(b[None])[0]; cor = np.median(q, 0); e8 = np.ones((3, 3))
        if np.hypot(*cor[1:]) < 35 or (np.linalg.norm(q - cor, axis=1) < 6).mean() < .7: return cams      # so com fundo liso e de cor forte da pra ter certeza
        for i, c in enumerate(cams):
            if not c['nome'].startswith(('braço', 'mão', 'perna')): continue
            a = s.cheia(c); m = a[..., 3] > 0; D = np.linalg.norm(lab(a[..., :3]) - cor, axis=2); z = m & (D < 11); z = ni.binary_opening(z, e8, 1); borda = ni.binary_dilation(~m | z, e8, 4); z |= m & borda & (D < 26)
            if z.sum() < 20 or z.sum() > .12 * m.sum(): continue
            a[z] = 0; n = s.camada(a, c['nome'], id=c['id'], ver=c['ver']); print(f"fundo preso em {c['nome']}: {int(z.sum())} px", file=sys.stderr); cams = [n if x['id'] == c['id'] and n else x for x in cams]
        return cams
    def mao_escondida(s, ia, cams, c, diz=lambda x: None):
        """Braco que some atras do corpo antes da mao: a mao e desenhada la, conferida (tem dedos? tem a cor certa?), e so onde ninguem ve. None = nao e o caso."""
        import fatia
        e8 = np.ones((3, 3)); a = s.cheia(c); m = a[..., 3] > 60; ro, pe = (next((x for x in cams if x['nome'].startswith(k)), None) for k in ('rosto', 'pescoço')); o = pe or ro
        if not o or m.sum() < 400: return None
        pl = fatia.pele(a, s.cheia(ro)) if ro else None; r = fatia.eixo(m, None, (o['x'] + o['w'] / 2, o['y'] + o['h'] * .8), muro=fatia.linhas(a) | (fatia.beira_pele(pl, m) if pl is not None else False))
        if r is None: return None
        d, _, lg, _ = r; w = float(np.median(lg[-7:-2])); i = next(k for k, x in enumerate(cams) if x['id'] == c['id']); v = np.ones(m.shape, np.float32)
        for x in cams[:i]:
            if x['ver']: v *= 1 - s.vista(x, cams)[..., 3] / 255.
        tampa = v < .015; ponta = m & (d > .93); area = tampa & (a[..., 3] <= 250) & (ni.distance_transform_edt(~ponta) < 3.2 * w); l, n = ni.label(area | m, e8); area &= np.isin(l, np.unique(l[ponta]))
        if area.sum() < 1.6 * w * w or not (ni.binary_dilation(ponta, e8, 5) & tampa).any(): return None
        def tem_mao(b, onde, corte):
            for x in ia('acha', img=s.temp(b, 'mao'), texto='hand', corte=corte, sai=f'{s.dir}/tmp_h')['r'][:4]:
                z = np.array(Image.open(x['m']).convert('L')) > 127; z &= b[..., 3] > 60
                if z.sum() > .5 * w * w and (z & onde).sum() > .35 * z.sum(): return True
            return False
        if tem_mao(a, d > .72, .35): return None
        fim = m & (d > .84); nua = pl is None or pl[fim].mean() > .5
        if not nua and 'manga' in c['nome']: return None       # a manga cobre a mao: isso e o Dividir em partes que resolve, com a manga separada
        diz(f"desenhando a mão escondida de “{c['nome']}”")
        en = 'arm together with its whole hand at the end: a relaxed open hand with a palm, a thumb and four clearly separated fingers, ' + ('bare natural skin, no glove, no mitten' if nua else 'coming out of the cuff, bare natural skin'); print(f"mao escondida: {c['nome']}, largura {w:.0f}, area {int(area.sum())}, pele na ponta {nua}", file=sys.stderr)
        for sem in (0, 7, 23):
            sai = f'{s.dir}/tmp_sai.png'; ia('completa', camada=s.temp(a, 'cam'), area=s.temp(area, 'area'), nome='braço', en=en, semente=sem, livre=True, sai=sai); R = np.array(Image.open(sai).convert('RGBA')); novo = (R[..., 3] > 127) & area & ~m; l, n = ni.label(novo | m, e8); novo &= np.isin(l, np.unique(l[m])); q = novo.sum()
            bom = float(fatia.pele(R, s.cheia(ro))[novo].mean()) if ro and q else float(q > 0); mao = .8 * w * w < q and tem_mao(R, novo, .3); print(f'  tentativa {sem}: {int(q)} px, pele {bom:.2f}, mao {mao}', file=sys.stderr)
            if bom >= .55 and mao: x = np.where((area & (novo | ni.binary_dilation(novo, e8, 2)))[..., None], R, a); return s.camada(x, c['nome'].replace(' com luva', '') if nua else c['nome'], id=c['id'], ver=c['ver'])
        return c                                               # nao saiu mao de verdade: melhor o braco como o modelo deu do que um toco inventado
    def olhos(s, cams):
        import olhos; antes = np.array(s.monta(cams)).astype(int)
        for i in [c['id'] for c in cams if c['nome'].startswith('íris') and not c.get('presa')]:
            k = next(j for j, c in enumerate(cams) if c['id'] == i); c = cams[k]; lado = c['nome'][4:]; o = next((x for x in cams if x['nome'] == 'branco do olho' + lado), None)
            if not o: continue
            frente = np.zeros((s.v['H'], s.v['W']), bool)
            for x in cams[:k]: frente |= s.vista(x, cams)[..., 3] > 127
            r = olhos.inteira(s.cheia(c), s.cheia(o), frente)
            if not r: continue
            q = [dict(x) for x in cams if x['id'] not in (i, o['id'])]; p = sum(x['id'] != o['id'] for x in cams[:k]); q[p:p] = [s.camada(r[0], c['nome'], id=i, ver=c['ver'], presa=o['id']), s.camada(r[1], o['nome'], id=o['id'], ver=o['ver'])]
            if (np.abs(np.array(s.monta(q)).astype(int) - antes).max(2) > 40).sum() > max(12, .06 * (s.cheia(c)[..., 3] > 100).sum()): continue        # mudou o desenho: fica como o modelo deu
            cams = q
        return cams
    def criar(s, ia, cams, m, nome, completar=True, atras=None, pronta=None):
        """Mascara vira camada: tira o objeto de quem o mostrava, preenche o buraco de baixo e completa a parte escondida."""
        if m.sum() < 30: raise Falha(f'não achei nada pra “{nome}” aí')
        S = s.tela(); t = s.topo(cams); k = np.bincount(t[m & (t >= 0)], minlength=len(cams)) if (m & (t >= 0)).any() else np.zeros(len(cams), int)
        for i in np.argsort(-k)[:3]:                           # ja existe quase igual: so da o nome
            if pronta is None and k[i] and (q := s.cheia(cams[i])[..., 3] > 127).sum() and (q & m).sum() / (q | m).sum() > .82:
                cams[i] = dict(cams[i], nome=limpa_nome(nome)); return cams, cams[i]['id'], True
        sf = ni.gaussian_filter(m.astype(np.float32), .8); al = np.where(ni.binary_erosion(m, np.ones((3, 3)), 1), 1, np.clip(sf * 1.15, 0, 1)); nova = pronta or s.camada(np.dstack([S, (al * 255).astype(np.uint8)]), nome)
        donos = [i for i in range(len(cams)) if k[i] > .03 * m.sum()]; pos = min(donos) if donos else 0; larga = ni.binary_dilation(m, np.ones((3, 3)), 2); trocas = {}
        for i in donos:                                        # quem mostrava o objeto perde esses pixels e e refeito por baixo
            a = s.cheia(cams[i]); z = larga & (a[..., 3] > 0); a[z] = 0
            if (a[..., 3] > 60).sum() < 40: trocas[i] = None; continue
            c = s.camada(a, cams[i]['nome'], id=cams[i]['id'], ver=cams[i]['ver'])
            if completar and ia:
                try: c = s.completar(ia, [nova] + [c], c, atras={nova['id']}, area=z.copy())
                except Falha as e: print('preencher por baixo', e, file=sys.stderr)
            trocas[i] = c
        r = [trocas.get(i, c) for i, c in enumerate(cams)]; p = sum(x is not None for x in r[:pos]); r = [x for x in r if x is not None]
        if atras: p = next((j + 1 for j, x in enumerate(r) if x['id'] == atras), p)
        r.insert(p, nova)
        if completar and ia and p and pronta is None: r[p] = s.completar(ia, r, nova, atras={atras} if atras else None)
        return r, nova['id'], False
    def pontos(s, ia, g, outros=()):
        m = s.regiao(ia, g, outros, f"{s.dir}/img/{s.v['original']}", s.v['W'], s.v['H'])
        if not m.any(): raise Falha(f"“{g['nome']}” não tem nenhum ponto nem desenho")
        return m
    def refaz(s, ia, cams, c, tx, z, semente=0):
        a = s.cheia(c); m = a[..., 3] > 60; z = ni.binary_dilation(m, np.ones((3, 3)), int(max(4, s.alcance(m, 6)))) if z is None else z; sai = f'{s.dir}/tmp_sai.png'
        ia('refaz', camada=s.temp(a, 'cam'), area=s.temp(z, 'area'), nome=nomes.base(c['nome']), texto=tx, ref=f"{s.dir}/img/{s.v['original']}", semente=semente, sai=sai); r = s.camada(np.array(Image.open(sai).convert('RGBA')), c['nome'], id=c['id'], ver=c['ver'])
        if not r: raise Falha('a IA devolveu vazio; tente explicar de outro jeito')
        return [r if x['id'] == c['id'] else x for x in cams]
    def com_ia(s, ia, d, diz):
        """Roda uma edicao demorada e devolve (acao, camadas, mais, recado). diz(texto) atualiza o andamento."""
        if d['op'] == 'expandir' and not s.v: s.expande_entrada(ia, d, diz); return 'expandir', None, {}, 'Imagem expandida. Agora é só recortar.'
        cams = [dict(c) for c in s.v['camadas']]; por = {c['id']: c for c in cams}; tipo = d['op']; comp = bool(d.get('completar', True)); mais = {}
        for i in [*d.get('ids', []), *([d['id']] if d.get('id') else []), *([d['atras']] if d.get('atras') else [])]:
            if i not in por: raise Falha('essa camada não existe mais')
        if tipo == 'pedir': ac, r, rec = s.pedir(ia, cams, d, diz); return ac, r, mais, rec
        if tipo == 'marcas_vira':
            gs = [g for g in s.m.get('marcas', []) if g.get('tr') or any(p[2] for p in g['pts'])]; fez = []; falhou = []
            if not gs: raise Falha('marque pelo menos um ponto na imagem')
            for g in gs:
                diz(f"separando “{g['nome']}”")
                try: cams, i, ja = s.criar(ia, cams, s.pontos(ia, g, [o for o in gs if o is not g]), g['nome'], comp); fez.append(g['nome'])
                except Falha as e: falhou.append(str(e))
            if not fez: raise Falha('; '.join(falhou))
            return 'separar ' + ', '.join(fez)[:60], cams, mais, '; '.join(falhou)
        if tipo == 'contorno': diz('separando o contorno'); cams, i, ja = s.criar(ia, cams, s.poligono(d['laco']), d['nome'], comp, d.get('atras')); return f"separar {d['nome']}"[:70], cams, mais, ''
        if tipo == 'partes':
            fino = bool(d.get('fino')); r = s.partes(ia, cams, diz, fino)
            return 'separar franja e laterais' if fino else 'separar o cabelo', r, mais, '' if len(r) > len(cams) else 'Não achei franja e laterais pra separar. Dá pra usar o laço.' if fino else 'Esse cabelo não tem drill, trança, rabo de cavalo nem maria-chiquinha pra separar.'
        if tipo == 'achar':
            tx = str(d['texto']).strip()[:80]
            if not tx: raise Falha('escreva o que procurar')
            diz(f'procurando “{tx}”'); r = ia('acha', img=f"{s.dir}/img/{s.v['original']}", texto=tx, sai=f'{s.dir}/tmp_a'); ms = [np.array(Image.open(x['m']).convert('L')) > 127 for x in r['r'][:8]]; ms = [m for m in ms if m.sum() > 60]
            if not ms: raise Falha(f'não achei “{tx}” nessa imagem. Tente outra palavra ou marque com pontos')
            for k, m in enumerate(sorted(ms, key=lambda m: np.nonzero(m)[1].mean()), 1): diz(f'separando “{tx}” ({k} de {len(ms)})'); cams, i, ja = s.criar(ia, cams, m, tx + (f' {k}' if len(ms) > 1 else ''), comp)
            return f'achar {tx}'[:70], cams, mais, f'Achei {len(ms)}. Se algum veio errado, apague a camada ou desfaça.'
        if tipo == 'fatiar': return s.fatiar(ia, cams, por[d['id']], str(d.get('partes') or '')[:200], str(d.get('obs') or '')[:400], comp, diz)
        if tipo == 'completar':
            n = 0
            for i in d['ids']:
                c = next(x for x in cams if x['id'] == i); diz(f"completando “{c['nome']}”"); r = s.completar(ia, cams, c, {d['atras']} if d.get('atras') else None, str(d.get('texto') or '')[:200], d.get('pct'))
                if d.get('atras'): cams = [x for x in cams if x['id'] != i]; j = next(k for k, x in enumerate(cams) if x['id'] == d['atras']); cams.insert(j + 1, r)
                else: cams = [r if x['id'] == i else x for x in cams]
                n += r is not c
            if not n and not d.get('atras'): raise Falha('não tem nada na frente dessa camada pra completar por baixo')
            return f'completar {n} camada' + 's' * (n > 1), cams, mais, ''
        if tipo == 'refazer_parte':
            c = por[d['id']]; tx = str(d['texto']).strip()[:400]
            if not tx: raise Falha('escreva o que mudar')
            diz(f"refazendo “{c['nome']}”"); return f"refazer {c['nome']}"[:70], s.refaz(ia, cams, c, tx, s.poligono(d['laco']) if d.get('laco') else None, int(d.get('semente', 0))), mais, ''
        if tipo == 'expandir':
            W, H = s.v['W'], s.v['H']; R, (e, cma), m = s.estica(ia, s.tela(), d, diz); H2, W2 = m.shape; di, b = W2 - W - e, H2 - H - cma; n = s.guarda(Image.fromarray(R)); mais = dict(W=W2, H=H2, original=n, entrada=n); velho = s.m['vers'][s.m['pos']]; toca = []
            for c in cams:
                if (e and c['x'] <= 2) or (cma and c['y'] <= 2) or (di and c['x'] + c['w'] >= W - 2) or (b and c['y'] + c['h'] >= H - 2): toca.append(c['id'])
                c['x'] += e; c['y'] += cma
            # as camadas cortadas pela borda continuam na area nova: cada pixel vai pra peca da frente mais proxima
            fg = np.zeros((H2, W2), bool); fundo = np.median(R[m][:: max(1, m.sum() // 5000)], 0); s.m['pos'] += 1; s.m['vers'].insert(s.m['pos'], dict(velho, **mais, camadas=cams))   # provisoria; pode haver versoes desfeitas depois
            try:
                t = s.topo(cams); diz('continuando as camadas na área nova'); ia_m = f'{s.dir}/tmp_m.png'; vis = [i for i, c in enumerate(cams) if c['id'] in toca]; notas = np.zeros((H2, W2), np.int32) - 1; dist = np.full((H2, W2), 1e9)
                for i in vis:
                    q = t == i; borda = q & ni.binary_dilation(m, np.ones((3, 3)), 10)
                    if borda.sum() < 12: continue
                    lb, n = ni.label(borda); pts = [[float(np.nonzero(lb == j)[1].mean()), float(np.nonzero(lb == j)[0].mean())] for j in range(1, min(n, 6) + 1)]
                    ia('contorno', img=f"{s.dir}/img/{mais['original']}", pts=pts, labs=[1] * len(pts), sai=ia_m); k = (np.array(Image.open(ia_m).convert('L')) > 127) & m; lk, n = ni.label(k | borda); k &= np.isin(lk, np.unique(lk[borda]))
                    dd = ni.distance_transform_edt(~borda); g = k & (dd < dist); dist[g] = dd[g]; notas[g] = i
                for i in vis:
                    k = notas == i
                    if k.sum() > 20: a = s.cheia(cams[i]); f = np.clip(ni.gaussian_filter(k.astype(np.float32), .7) * 1.2, 0, 1); a[k, :3] = R[k]; a[..., 3] = np.maximum(a[..., 3], np.where(k, f * 255, 0)); cams[i] = s.camada(a, cams[i]['nome'], id=cams[i]['id'], ver=cams[i]['ver'])
            finally: s.m['vers'].pop(s.m['pos']); s.m['pos'] -= 1
            s.move_marcas(e, cma, W, H, W2, H2); return 'expandir', cams, dict(mais, desl=[e, cma, W, H]), ''
        raise Falha('edição desconhecida')
    def fatiar(s, ia, cams, c, partes, obs, comp, diz):
        """Divide uma peca em partes com nome, seguindo a observacao. O que se ve nunca muda; a IA so desenha o que uma parte tampa da outra."""
        q = fatia.pedido(c['nome'], partes, obs); a = s.cheia(c); m = a[..., 3] > 60; av = []; e8 = np.ones((3, 3)); arq = s.temp(a, 'peca'); base = (re.search(r'(d[ao] |de )?(direit[ao]|esquerd[ao]|frente|trás)( \d+)?$', c['nome']) or [''])[0]
        if not q['partes'] and not q['manga']: raise Falha('escreva em que partes dividir, por exemplo: gola, laço, botões')
        nome = lambda p: (p + ' ' + (re.sub(r'(direit|esquerd)a', r'\1o', base) if p in ('pé', 'antebraço', 'braço') else re.sub(r'(direit|esquerd)o', r'\1a', base) if p in ('mão', 'manga', 'coxa', 'canela', 'meia', 'calça') else base)).strip()
        def busca(tx, corte=.3, junta_=True):
            diz(f'procurando “{tx}”'); r = [np.array(Image.open(x['m']).convert('L')) > 127 for x in ia('acha', img=arq, texto=tx, corte=corte, sai=f'{s.dir}/tmp_f')['r'][:8]]; r = [z & m for z in r if 60 < (z & m).sum() < .9 * m.sum()]
            return (np.logical_or.reduce(r) if junta_ else max(r, key=np.sum)) if r else None
        def peca(z, n):
            x = a.copy(); x[~z] = 0; return s.camada(x, n, ver=c['ver'])
        if q['membro']: return s.membro(ia, cams, c, a, m, q, obs, comp, diz, busca, nome, av)
        R = m.astype(int); T = {1: c['nome']}; ps = list(q['partes']) + (['manga'] if q['manga'] == 'separa' else [])
        for p in ps:
            z = busca(p)
            if z is None: av.append(f'Não achei “{p}” nessa peça.')
            else: k = len(T) + 1; T[k] = p; R[z & (R == 1)] = k
        R[~m] = 0; qs = [k for k in T if (R == k).sum() > 60]
        if len(qs) < 2: raise Falha(' '.join(av) or 'essa peça já está inteira numa parte só')
        R = s.espalha(a, R, qs); novas = {k: peca(R == k, T[k]) for k in qs}; r = s.troca(cams, c, [novas[k] for k in sorted(novas, reverse=True)])
        if comp and 1 in novas:                                # so o que uma parte tampa da outra, e so onde ninguem ve
            x = novas[1]; diz(f"completando “{x['nome']}”"); n = s.completar(ia, r, x, {novas[k]['id'] for k in novas if k != 1}, (nomes.base(x['nome']) + (f' ({obs})' if obs else ''))[:200], 100 if q['inteira'] else 40); p = [n if y['id'] == x['id'] else y for y in r]
            if s.muda(cams, p) <= 20: r = p
        return f"dividir {c['nome']}"[:70], r, {}, ' '.join(av)
    def espalha(s, a, R, qs): v = ni.distance_transform_edt(~np.isin(R, qs), return_distances=False, return_indices=True); return np.where(a[..., 3] > 0, R[tuple(v)], 0)
    def muda(s, antes, depois): return int((np.abs(np.array(s.monta(depois)).astype(int) - np.array(s.monta(antes)).astype(int)).max(2) > 40).sum())
    def troca(s, cams, c, lote):
        i = next(j for j, x in enumerate(cams) if x['id'] == c['id']); r = cams[:i] + [x for x in lote if x] + cams[i + 1:]
        if s.muda(cams, r) > 20: raise Falha('a divisão ia mudar o desenho, então deixei a peça como estava')
        return r
    def membro(s, ia, cams, c, a, m, q, obs, comp, diz, busca, nome, av):
        """Braco ou perna. O tecido e cortado na mesma dobra da pele; o que ele tampa e desenhado uma vez so (o membro nu inteiro) e so vale embaixo dele."""
        P = fatia.MEMBRO[q['membro']]; fim = P[2]; artigo = 'a mão' if fim == 'mão' else 'o pé'; ro = next((x for x in cams if x['nome'].startswith('rosto')), None); pe = next((x for x in cams if x['nome'].startswith('pescoço')), None); tr = next((x for x in cams if nomes.base(x['nome']).startswith(('camis', 'blusa', 'vestido', 'jaqueta', 'casaco', 'uniforme'))), None); sa = next((x for x in cams if nomes.base(x['nome']).startswith(('saia', 'calça', 'short'))), None); o_ = (sa or tr) if fim == 'pé' else (pe or tr)
        corpo = None if not o_ else (o_['x'] + o_['w'] / 2, o_['y'] + (o_['h'] * (.8 if o_ is pe or fim == 'pé' else .1))); pl = fatia.pele(a, s.cheia(ro)) if ro else None
        if pl is not None and not .003 < pl.sum() / m.sum() < .97: pl = None
        def maos_(arq, m_, corte=.3): return [np.array(Image.open(x['m']).convert('L')) > 127 for x in ia('acha', img=arq, texto=fim, corte=corte, sai=f'{s.dir}/tmp_f')['r'][:6]]
        quer = fim in q['partes']; diz(f'procurando {artigo}'); arq = s.temp(a, 'peca'); muro = fatia.linhas(a) | (fatia.beira_pele(pl, m) if pl is not None else False); mao = fatia.qual_mao(m, maos_(arq, m), corpo, pl, muro) if quer else None; pano = None; veste = 'manga' if fim == 'mão' else 'calça' if 'calça' in c['nome'] else 'meia'
        if quer and fim == 'pé': mao = fatia.pe_inteiro(m, mao, corpo, muro)
        if q['manga'] == 'separa':
            pano = m & ~pl if pl is not None else None; z = busca(veste) if ro else None
            if pano is None: pano = z if z is not None else busca(veste)
            elif z is not None and (z & pl).sum() > .3 * z.sum():      # manga clara, quase da cor da pele: vale a da busca, se a cor for mesmo outra
                k = z & pl if mao is None else z & pl & ~mao
                if k.sum() > 60 and (pl & ~z).sum() > 60 and np.linalg.norm((fatia.cor_media(a, k) - fatia.cor_media(a, pl & ~z))[1:]) > 4: pano |= k
            if pano is None: av.append('Não achei o tecido separado da pele nessa peça.')
            else: pano = fatia.tecido(a, pano if mao is None else pano & ~mao, m, max(2, round(.012 * max(np.ptp(x) for x in np.nonzero(m)))))
        r = fatia.corta(m, q['membro'], q['partes'], mao, corpo, muro)
        if r is None: raise Falha('essa peça é pequena demais pra dividir')
        R, junta, grau = r; lado = max(np.ptp(x) for x in np.nonzero(m)); g = max(3, round(.02 * lado)); e8 = np.ones((3, 3)); punho = False
        if mao is not None and pano is None:                   # punho de roupa por cima da mao: ela fica atras e cresce por baixo
            u, v = (R != 3) & m & ni.binary_dilation(R == 3, e8, g), (R == 3) & ni.binary_dilation((R != 3) & m, e8, g); punho = bool(u.any() and v.any() and np.abs(np.median(a[u][:, :3], 0) - np.median(a[v][:, :3], 0)).max() > 40)
            if not punho and pl is not None and mao.sum() < .012 * m.sum() and pl[(R != 3) & m & (ni.distance_transform_edt(~mao) < 4 * g)].mean() < .4: punho = True      # so uma pontinha de dedo de fora: a mao esta embaixo do tecido
        nu = None; tampa = pano if pano is not None else (R != 3) & m if punho else m if mao is None and fim in q['inteira'] else None
        if comp and tampa is not None and (pano is not None or punho or fim in q['inteira']):
            diz(f'desenhando o que o tecido esconde'); sai = f'{s.dir}/tmp_sai.png'; parte = 'o braço nu com a mão inteira e os cinco dedos' if fim == 'mão' else 'a perna nua com o pé inteiro'
            ia('refaz', camada=arq, area=s.temp(ni.binary_dilation(tampa, e8, 2), 'area'), nome=q['membro'], texto=f'remova {"a manga" if fim == "mão" else "a meia, o sapato"} e todo o tecido e mostre {parte}, na mesma posição e com o mesmo traço' + (f'. {obs}' if obs else ''), sai=sai)
            nu = np.array(Image.open(sai).convert('RGBA')); nu[~(tampa & (a[..., 3] > 250))] = 0; ok = nu[..., 3] > 127; bom = fatia.pele(nu, s.cheia(ro))[ok].mean() if ro and ok.sum() > 60 else float(ok.sum() > 60)
            print(f'membro nu: {int(ok.sum())} px, pele {bom:.2f}', file=sys.stderr)
            if bom < .6 or ok.sum() < .1 * tampa.sum(): nu = None; av.append('A IA não conseguiu desenhar bem o que o tecido esconde, então deixei só o que aparece.')
        if nu is not None and quer and grau < 22 and junta:    # esticado: o cotovelo fica no meio entre o ombro e o pulso de verdade
            h = fatia.pulso((nu[..., 3] > 60) | (m & ~pano if pano is not None else m), corpo, .45)
            if h is not None and .05 * m.sum() < h.sum() < .5 * m.sum():
                r2 = fatia.corta(m, q['membro'], q['partes'], h, corpo, muro); R = np.where(R == 3, 3, np.where(r2[0] == 3, 2, r2[0])); junta = [x for x in r2[1] if x[1] == 2] + [x for x in junta if x[1] == 3]
        lote = []; fora = np.zeros_like(a); todas = {1: P[0], 2: P[1], 3: P[2]}
        def fatias(b, Q, nomes_, juntas):
            sai_ = {}
            for k in nomes_:
                z = b.copy(); z[Q != k] = 0
                for tras, frente, cen, raio in juntas:
                    if tras == k and (Q == frente).any(): w = fatia.emenda(b, Q, tras, frente, cen, raio); f = w[..., 3] > z[..., 3]; z[f] = w[f]
                if (z[..., 3] > 60).sum() > 60: sai_[k] = s.camada(z, nomes_[k], ver=c['ver'])
            return sai_
        if pano is None and not (punho or nu is not None):     # sem tecido no caminho: so repartir
            qs = [k for k in (1, 2, 3) if ((R == k) & m).sum() > 60]
            if len(qs) < 2: raise Falha(f'Não vi {artigo} nessa peça.' if quer and mao is None else 'essa peça já está inteira numa parte só')
            R = s.espalha(a, R, qs); n = fatias(a, R, {k: nome(todas[k]) for k in qs}, junta); lote = [n.get(k) for k in (3, 2, 1)]
        else:
            capa = pano if pano is not None else (R != 3) & m; D = s.espalha(a, np.where(capa, 1, np.where(m, 2, 0)), [1, 2]); C, S = a.copy(), a.copy(); C[D != 1] = 0; S[D != 2] = 0
            if nu is not None: f = (nu[..., 3] > 0) & (S[..., 3] == 0); S[f] = nu[f]
            ms = S[..., 3] > 60; Q = np.where(R == 3, 1 + (fatia.eixo(m, None, corpo, muro=muro)[0] > .5), np.where(R > 0, R, 1)); Q = np.where(ms, Q, 0)
            if quer:
                z = mao
                if nu is not None:                             # com o membro nu inteiro, a mao comeca no pulso
                    h = fatia.pulso(ms, corpo, .5 if not junta else float(np.mean(fatia.eixo(m, None, corpo, muro=muro)[0][(R == 2) & ni.binary_dilation(R == 1, e8, 2)] if (R == 1).any() and (R == 2).any() else .5)))
                    if h is not None and 60 < h.sum() < .6 * ms.sum(): z = h if mao is None else h | mao
                if z is not None: Q[z & ms] = 3
            Q = s.espalha(S, Q, [k for k in (1, 2, 3) if ((Q == k) & ms).sum() > 60]) if ms.any() else Q      # a borda suave vai junto com a parte mais perto
            jp = [x for x in junta if x[1] == 2] + [x for x in junta if x[1] == 3]
            if pano is not None:
                tem = [k for k in (1, 2) if ((R == k) & (C[..., 3] > 60)).sum() > 60]; RC = s.espalha(C, np.where(R == 3, 2 if 2 in tem else 1, R), tem) if tem else R; w = fatias(C, RC, {k: nome(veste) + (f' {"de cima" if k == 1 else "de baixo"}' if len(tem) > 1 else '') for k in tem}, [x for x in junta if x[1] == 2]); lote = [w.get(2), w.get(1)]
                n = fatias(S, Q, {k: nome(todas[k]) for k in (1, 2, 3)}, jp); lote += [n.get(k) for k in (3, 2, 1)]
            else:                                              # o tecido faz parte do braco: so a mao cresce por baixo
                RC = np.where(R == 3, 2 if (R == 2).any() else 1, R); RC = s.espalha(C, RC, [k for k in (1, 2) if (RC == k).any()]); Q[(D == 2) & (S[..., 3] > 0)] = 3; w = fatias(C, RC, {k: nome(todas[k]) for k in (1, 2)}, [x for x in junta if x[1] == 2]); n = fatias(S, Q, {3: nome(fim)}, []); lote = [w.get(2), w.get(1), n.get(3)]
            if nu is not None and any(lote): av.append('O que o tecido escondia foi desenhado pela IA: não aparecia no desenho, então confira.')
        lote = [x for x in lote if x]
        if quer and not any(x['nome'].startswith(fim) for x in lote): av.append(f'Não vi {artigo} nessa peça, então não separei.')
        if len(lote) < 2: raise Falha(' '.join(av) or 'essa peça já está inteira numa parte só')
        if grau < 22 and P[0] in q['partes']: av.append('Está esticado, então cortei no meio. Se a dobra for em outro lugar, mova com o laço.')
        return f"dividir {c['nome']}"[:70], s.troca(cams, c, lote), {}, ' '.join(av)
    # ---- depois do recorte
    def reparte(s, c, R, nomes_):
        """Corta a camada pelos rotulos R (0 = o resto). So reparte os pixels que ja existem: nada some, nada e inventado."""
        a = s.cheia(c); m = a[..., 3] > 0; tot = m.sum(); sig = max(1.5, max(m.shape) / 400); vs = [v for v in nomes_ if ((R == v) & m).sum() > 0]
        if not tot: return [c]
        p = np.stack([ni.gaussian_filter(((R == v) & m).astype(np.float32), sig) for v in vs]); Q = np.array(vs)[p.argmax(0)]; ruim = np.zeros_like(m)
        for v in vs:                                           # farelo de um grupo fica com o vizinho
            lab, n = ni.label((Q == v) & m, np.ones((3, 3))); t = np.bincount(lab.ravel(), minlength=n + 1); t[0] = 0
            if v and t.sum() < .04 * tot: ruim |= lab > 0; continue
            ruim |= (t < .015 * tot)[lab] & (lab > 0)
        bom = m & ~ruim
        if not bom.any(): return [c]
        iy, ix = ni.distance_transform_edt(~bom, return_distances=False, return_indices=True); Q = Q[iy, ix]; vs = [v for v in vs if ((Q == v) & m).any()]
        if len(vs) < 2: return [dict(c, nome=nomes_[vs[0]])]
        o = []
        for v in vs: x = a.copy(); x[Q != v] = 0; q = s.camada(x, nomes_[v], ver=c['ver']); o += [q] if q else []
        return o
    def partes(s, ia, cams, diz=lambda x: None, fino=False):
        """Separa so o que e grande: drill, tranca, rabo de cavalo, maria-chiquinha saem do cabelo de tras; o cabelo da frente fica inteiro.
        fino = segundo passo, so quando pedem: cabelo da frente em franja e laterais."""
        W, H = s.v['W'], s.v['H']; o = f"{s.dir}/img/{s.v['original']}"; rosto = next((c for c in cams if c['nome'].startswith('rosto')), None)
        fx, fw = (rosto['x'], rosto['w']) if rosto else (W * .4, W * .2); meio = fx + fw / 2; out = []
        if fino:
            for c in cams:
                if not rosto or not re.fullmatch(r'cabelo da frente( (esquerda|direita))?', c['nome']): out.append(c); continue
                diz(f"separando “{c['nome']}”"); N = {0: 'franja', 1: 'mecha lateral esquerda', 2: 'mecha lateral direita'}; R = np.zeros((H, W), int); a = np.array(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'))
                R[c['y']:c['y'] + c['h'], c['x']:c['x'] + c['w']] = arruma.laterais(a, (rosto['x'] - c['x'], rosto['y'] - c['y'], rosto['w'], rosto['h']), lambda *x: print(*x, file=sys.stderr))
                if not R.any(): out.append(c); continue        # sem emenda natural: melhor inteiro
                out += s.reparte(c, R, N)
        else:
            g = s.m.get('etiquetas') or ia('etiquetas', img=o)['t']; quer = {}
            for t, p in nomes.PENTEADO:                            # um penteado por nome: a etiqueta mais forte manda
                if g.get(t, 0) >= .4: q = quer.setdefault(p, dict(n=0, t=t, par=False)); q.update(n=g[t], t=t) if g[t] > q['n'] else None; q['par'] |= t.startswith(('twin ', 'low twin', 'twintail', 'double '))
            quer = sorted(quer.items(), key=lambda x: -x[1]['n'])
            for c in cams:
                if not quer or not rosto or not re.fullmatch(r'cabelo( de trás)?( (esquerda|direita))?', c['nome']): out.append(c); continue
                a = np.array(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA')); saiu = []; ro = (rosto['x'] - c['x'], rosto['y'] - c['y'], rosto['w'], rosto['h']); E = s.divisoes(c, min(1, 1300 / max(c['w'], c['h'])))
                if E is not None and E.shape != a.shape[:2]: E = cv2.resize(E, (a.shape[1], a.shape[0]))
                for k, (p, q) in enumerate(quer):
                    diz(f'procurando: {p}'); arq = s.temp(a, 'pent'); r = ia('acha', img=arq, texto=re.sub('^(twin|low|double|high|single|side) ', '', q['t']), corte=.25, sai=f'{s.dir}/tmp_p')['r'][:6]      # na camada sozinha, ja completa: a franja nao tampa nada
                    ps, resto = arruma.solta_penteado(a, ro, q['par'], [np.array(Image.open(x['m']).convert('L')) > 127 for x in r], E, lambda *x: print(*x, file=sys.stderr), so_busca=k > 0)
                    for z in ps: saiu.append((z, p, q['par']))
                    if ps: a = resto
                if not saiu: out.append(c); continue
                def poe(z, n):
                    q = s.camada(z, n, ver=c['ver'])
                    if q: q['x'] += c['x']; q['y'] += c['y']; out.append(q)
                for z, p, par in saiu: poe(z, p + ('' if not par else ' esquerda' if np.nonzero(z[..., 3] > 60)[1].mean() + c['x'] < meio else ' direita'))
                poe(a, c['nome'])
        for c, n in zip(out, nomes.sem_repetir([c['nome'] for c in out])): c['nome'] = n
        return out
    SOLTAS = ('pedaço solto', 'objeto', 'chapéu ou enfeite', 'gola ou laço', 'óculos', 'brinco ou fone')
    def acessorios(s, ia, cams, g):
        """Objeto que a imagem tem (oculos, chapeu, cenoura): acha onde esta e junta numa camada so os pedacos soltos que estao ali. Nao muda o que se ve."""
        quer, vistos = [], set()
        for k in ('óculos', 'chapéu ou enfeite', 'brinco ou fone', 'gola ou laço', 'objeto'):
            for t, p in nomes.T[k]:
                t = t.replace(' on head', '')
                if max(g.get(t, 0), g.get(t + ' on head', 0)) > .4 and p not in vistos and t not in ('collar', 'hair ornament', 'animal ears', 'covered eyes') and not any(t in q.split() for q, _ in quer): quer.append((t, p)); vistos.add(p)
        soltas = [i for i, c in enumerate(cams) if nomes.base(c['nome']) in s.SOLTAS]
        if not quer or not soltas: return cams
        o = f"{s.dir}/img/{s.v['original']}"; topo = s.topo(cams); ch = {i: s.cheia(cams[i]) for i in soltas}; ps = []
        for i in soltas:
            lab, n = ni.label(ch[i][..., 3] > 0, np.ones((3, 3)))
            for k in range(1, n + 1):
                m = lab == k; v = m & (topo == i)
                if v.sum() > 20: ps.append([i, m, v, None])
        for t, p in quer[:6]:
            u = None
            for x in ia('acha', img=o, texto=t, corte=.35, sai=f'{s.dir}/tmp_a')['r'][:4]:
                m = np.array(Image.open(x['m']).convert('L')) > 127; u = m if u is None else u | m
            if u is None: continue
            meus = [q for q in ps if q[3] is None and u[q[2]].mean() > .6]
            if sum((q[2] & u).sum() for q in meus) < .35 * u.sum(): continue        # o objeto esta em outra camada; estes sao so enfeites em cima dele
            for q in meus: q[3] = p
        cor = lambda q: (lambda h: h / max(1, h.sum()))(np.histogramdd(tela[q[2]], bins=(6, 6, 6), range=((0, 256),) * 3)[0]); tela = s.tela(); H_ = {k: cor(q) for k, q in enumerate(ps)}
        for k, q in enumerate(ps):                             # o outro lado do mesmo objeto (mesmas cores) vai junto, mesmo que a IA so tenha achado um
            for t, p in quer:
                if q[3] == p: break
                if any(x[3] == p and x[2].sum() > .25 * q[2].sum() and np.minimum(H_[k], H_[j]).sum() > .55 for j, x in enumerate(ps) if j != k): q[3] = p; break
        novas = []; tira = {i: np.zeros(topo.shape, bool) for i in soltas}
        for p in dict.fromkeys(q[3] for q in ps if q[3]):
            do = [q for q in ps if q[3] == p]; im = np.zeros(topo.shape + (4,), np.uint8)
            for i, m, _, _ in sorted(do, key=lambda q: -q[0]): z = m & (ch[i][..., 3] >= im[..., 3]); im[z] = ch[i][z]; tira[i] |= m
            c = s.camada(im, p, prof=cams[do[0][0]].get('prof', 0)); novas.append((min(q[0] for q in do), c))
        if not novas: return cams
        fim = []
        for i, c in enumerate(cams):
            if i in tira and tira[i].any():
                a = ch[i].copy(); a[tira[i]] = 0; c = s.camada(a, c['nome'], **{k: v for k, v in c.items() if k not in ('id', 'nome', 'arq', 'x', 'y', 'w', 'h', 'ver')}) if (a[..., 3] > 127).sum() > 20 else None
            fim.append(c)
        esc = min(1, 500 / max(topo.shape)); antes = np.array(s.monta(cams, esc)).astype(int); difere = lambda l: (np.abs(np.array(s.monta([x for x in l if x], esc)).astype(int) - antes).max(2) > 40).mean()
        for _, n in novas:                                     # entra na altura da pilha em que o desenho menos muda
            if n: k = min(range(len(fim) + 1), key=lambda k: (round(difere(fim[:k] + [n] + fim[k:]), 5), k)); fim.insert(k, n)
        return [x for x in fim if x] if difere(fim) < .003 else cams       # mudou o desenho: fica como estava
    def repetido(s, cams):
        """O mesmo objeto em duas camadas (o hamster sozinho e o hamster grudado no fone): fica so na dele, inteiro."""
        e8 = np.ones((3, 3))
        for o in [c for c in cams if nomes.base(c['nome']) in s.SOLTAS and c['ver']]:
            io = next((i for i, c in enumerate(cams) if c['id'] == o['id']), None)
            if io is None: continue
            A = s.cheia(cams[io]); ma = A[..., 3] > 60; cheio = ni.binary_fill_holes(ni.binary_closing(np.pad(ma, 9), e8, 6)[9:-9, 9:-9])
            for j, c in enumerate(cams):
                if j <= io or nomes.base(c['nome']) not in s.SOLTAS + ('fone',): continue
                B = s.cheia(c); mb = B[..., 3] > 60; junto = ma & mb
                if ma.sum() < 200 or junto.sum() < .6 * ma.sum() or mb.sum() < 1.5 * ma.sum() or np.median(np.abs(A[junto][:, :3].astype(int) - B[junto][:, :3]).max(1)) > 25: continue
                z = ni.binary_dilation(cheio, e8, 2) & mb; furo = z & ~ma & cheio; A[furo] = B[furo]; B[z] = 0; na, nb = (s.camada(x, y['nome'], id=y['id'], ver=y['ver'], **{k: y[k] for k in ('prof', 'presa') if k in y}) for x, y in ((A, cams[io]), (B, c)))
                if not na or not nb: continue
                f = [na if x['id'] == na['id'] else nb if x['id'] == nb['id'] else x for x in cams]
                if s.muda(cams, f) < .06 * ma.sum() + 30: print(f"repetido: {o['nome']} saiu de {c['nome']}", file=sys.stderr); cams = f; break
        return cams
    def desgruda(s, ia, cams, g):
        """Objeto que veio colado numa peca do corpo (bolsa no braco, oculos no cabelo): sai inteiro, numa camada so, logo na frente de quem o segurava. O desenho nao muda."""
        quer = []; o = f"{s.dir}/img/{s.v['original']}"; corpo = lambda c: nomes.base(c['nome']) not in s.SOLTAS and not c['nome'].startswith(('íris', 'cílios', 'branco', 'sobrancelha', 'boca', 'nariz', 'orelha', 'rosto', 'pescoço', 'roupa'))
        for k in ('óculos', 'brinco ou fone', 'objeto'):
            for t, p in nomes.T[k]:
                if max(g.get(t, 0), g.get(t + ' on head', 0)) > (.15 if t in ('skull', 'pouch', 'bag', 'stuffed toy') else .4) and p not in [q for _, q in quer] and t not in ('covered eyes', 'blindfold', 'earrings', 'food', 'flower', 'glasses', 'fan'): quer.append((t, p))
        memb = [i for i, c in enumerate(cams) if c['nome'].startswith(('braço', 'perna', 'mão'))]; certos = {t for t, _ in quer}
        for t, p in (('skull', 'caveira'), ('bag', 'bolsa'), ('stuffed toy', 'bichinho de pelúcia')):      # a etiqueta falha com objeto pequeno: no braco e na perna ele e procurado sempre
            if memb and t not in certos: quer.append((t, p))
        for t, p in quer[:9]:
            topo = s.topo(cams); u = np.zeros(topo.shape, bool)
            for x in ia('acha', img=o, texto=t, corte=.35, sai=f'{s.dir}/tmp_a')['r'][:2]: u |= np.array(Image.open(x['m']).convert('L')) > 127
            if t == 'skull' and u.any():                       # a caveira de chapeu: o chapeu dela vai junto, o da personagem nao
                for x in ia('acha', img=o, texto='pirate hat', corte=.3, sai=f'{s.dir}/tmp_b')['r'][:4]:
                    z = np.array(Image.open(x['m']).convert('L')) > 127
                    if z.sum() < 3 * u.sum() and (z & ni.binary_dilation(u, np.ones((3, 3)), 6)).any(): u |= z
            v = u & (topo >= 0); tot = v.sum(); print(f'objeto {t}: {int(tot)} px', file=sys.stderr)
            if tot < 150 or t not in certos and np.isin(topo[v], memb).mean() < .6: continue
            q = np.bincount(topo[v], minlength=len(cams)); don = [i for i in range(len(cams)) if corpo(cams[i]) and not cams[i]['nome'].startswith(p) and q[i] > .08 * tot]; soltos = sum(q[i] for i in range(len(cams)) if nomes.base(cams[i]['nome']) in s.SOLTAS or cams[i]['nome'].startswith(p))
            if not don or sum(q[i] for i in don) < .5 * tot or soltos > .4 * tot: print(f'{p}: nao desgruda, donos {[(cams[i]["nome"], int(q[i])) for i in np.argsort(-q)[:4]]} de {int(tot)}', file=sys.stderr); continue
            i = max(don, key=lambda i: q[i]); vis = (topo == i).sum()
            if q[i] > .7 * vis: print(f'{p}: seria a peca inteira', file=sys.stderr); continue                       # a peca inteira seria o objeto: a IA se enganou
            fim = [dict(c) for c in cams]; im = np.zeros(topo.shape + (4,), np.uint8)
            for j in don:
                a = s.cheia(cams[j]); m = u & (topo == j); a2 = a.copy(); a2[m] = 0; l, n = ni.label(a2[..., 3] > 60, np.ones((3, 3))); w = np.bincount(l.ravel(), minlength=n + 1); w[0] = 0
                enc = np.unique(l[ni.binary_dilation(m, np.ones((3, 3)), 2) & (l > 0)]) if j == i else []; cor = lambda z: np.median(a[z][:, :3].astype(int), 0); co, cr = cor(m) if m.any() else 0, cor(l == w.argmax()) if w.any() else 0; m |= np.isin(l, [k for k in enc if k != w.argmax() and (w[k] < .25 * w.max() or np.abs(cor(l == k) - co).sum() < np.abs(cor(l == k) - cr).sum())])      # o resto do objeto, escondido atras de outra peca, vai junto
                esc_ = (a[..., 3] > 60) & ~m & (topo != j); vh = (topo == j) & ~u      # lasca do objeto que ficou presa na peca, atras de outra: tem a cor do objeto, nao a da peca
                if j == i and esc_.any() and vh.sum() > 60 and m.sum() > 60:
                    from scipy.spatial import cKDTree
                    am = lambda z: a[z][:, :3][::max(1, int(z.sum()) // 3000)].astype(np.float32); p_ = a[esc_][:, :3].astype(np.float32); f_ = np.zeros_like(m); f_[esc_] = cKDTree(am(m)).query(p_)[0] + 6 < cKDTree(am(vh)).query(p_)[0]
                    f_ = ni.binary_opening(ni.binary_closing(f_, np.ones((3, 3)), 2) & esc_, np.ones((3, 3)), 1); l, n = ni.label(f_ | m, np.ones((3, 3))); m |= f_ & np.isin(l, np.unique(l[m]))
                    l, n = ni.label((a[..., 3] > 60) & ~m, np.ones((3, 3))); w = np.bincount(l.ravel()); w[0] = 0; c_ = np.zeros_like(m); yy, xx = np.nonzero(m); c_[max(0, yy.min() - 9):yy.max() + 9, max(0, xx.min() - 9):xx.max() + 9] = True; m |= (w < .04 * w.max())[l] & (l > 0) & c_ & (topo != j); m |= ni.binary_fill_holes(ni.binary_closing(np.pad(m, 6), np.ones((3, 3)), 4)[6:-6, 6:-6]) & (a[..., 3] > 60) & (topo != j)
                z = ni.binary_dilation(m, np.ones((3, 3)), 1) & (a[..., 3] <= 200) | m; im[z] = a[z]; a[z] = 0; fim[j] = s.camada(a, cams[j]['nome'], id=cams[j]['id'], ver=cams[j]['ver'], **{k: cams[j][k] for k in ('prof', 'presa') if k in cams[j]})
            novo = s.camada(im, p)
            if not novo or not all(fim): continue
            antes = np.array(s.monta(cams)).astype(int); op = [(lambda f: ((np.abs(antes - np.array(s.monta(f)).astype(int)).max(2) > 40).sum(), k, f))(fim[:k] + [novo] + fim[k:]) for k in sorted(set(don))]; _, _, fim = min(op, key=lambda x: x[:2]); dep = np.array(s.monta(fim)).astype(int)
            if (np.abs(antes - dep).max(2) > 40).sum() < .02 * tot + 30: print(f"desgrudou {p} de {cams[i]['nome']}: {int(tot)} px", file=sys.stderr); cams = fim
            else: print(f'{p}: mudaria o desenho em {int((np.abs(antes - dep).max(2) > 40).sum())} px', file=sys.stderr)
        return cams
    def encaixa(s, cams):
        """Lasca que e a parte visivel de uma peca quase toda escondida (o pescoco entre o rosto e a gola), ou a continuacao de outra de mesmo nome: volta pra dona, se o desenho nao mudar."""
        e8 = np.ones((3, 3))
        for c in list(cams):
            num = re.fullmatch(r'(.+) (\d+)', c['nome']); solto = c['nome'].startswith('pedaço solto')
            if not solto and not num: continue
            topo = s.topo(cams); i = next(k for k, x in enumerate(cams) if x['id'] == c['id']); a = s.cheia(c); m = a[..., 3] > 60; n = m.sum(); melhor = None
            if not n or n > .01 * m.size: continue
            for j, x in enumerate(cams):
                if j == i or not x['ver']: continue
                b = s.cheia(x); p = b[..., 3] > 60
                if solto:
                    if x['nome'].startswith(('pedaço', 'íris', 'cílios', 'branco', 'boca', 'nariz')) or (m & ni.binary_dilation(p, e8, 2)).sum() < .8 * n or (topo == j).sum() > min(.35 * p.sum(), 2 * n): continue      # so quem nao aparecia em quase nada: uma presilha no cabelo continua solta
                elif x['nome'] != num[1] or p.sum() < 2 * n or not (ni.binary_dilation(m, e8, 3) & p).any(): continue
                r = Image.fromarray(b); r.alpha_composite(Image.fromarray(a)); novo = s.camada(np.array(r), x['nome'], id=x['id'], ver=x['ver'], **{k: x[k] for k in ('prof', 'presa') if k in x})
                abre = {}                                                # quem fica entre as duas cobria um lugar que no desenho e da dona: abre ali
                for k in range(i + 1, j):
                    y = s.cheia(cams[k]); t0 = (y[..., 3] > 60).sum(); q = y[..., 3].astype(np.float32) * (1 - a[..., 3] / 255.); tira = ((y[..., 3] > 60) & m).sum()
                    if tira and tira < .12 * t0: y[..., 3] = q.round().astype(np.uint8); abre[k] = s.camada(y, cams[k]['nome'], id=cams[k]['id'], ver=cams[k]['ver'], **{z: cams[k][z] for z in ('prof', 'presa') if z in cams[k]}) or cams[k]
                f = [novo if k == j else abre.get(k, y) for k, y in enumerate(cams) if k != i]; d = (np.abs(np.array(s.monta(cams)).astype(int) - np.array(s.monta(f)).astype(int)).max(2) > 40).sum()
                if d >= .04 * n + 5: print(f"{c['nome']} em {x['nome']} mudaria {int(d)} de {int(n)} px", file=sys.stderr)
                if d < .04 * n + 5 and (melhor is None or d < melhor[0]): melhor = (d, f, x['nome'])
            if melhor: print(f"{c['nome']} volta pra {melhor[2]}: {int(n)} px", file=sys.stderr); cams = melhor[1]
        antes = np.array(s.monta(cams)).astype(int); solto = lambda c: c['nome'].startswith('pedaço') and c['ver']; ja = True
        while ja:                                                   # dois pedacos encostados e da mesma cor: era um objeto so
            ja = False; ps = [(k, s.cheia(c)) for k, c in enumerate(cams) if solto(c)]
            for u, (i, a) in enumerate(ps):
                for j, b in ps[u + 1:]:
                    p, q = a[..., 3] > 60, b[..., 3] > 60; n = min(p.sum(), q.sum()); toque = (ni.binary_dilation(p, e8, 2) & q).sum()
                    if n < 100 or toque < .5 * np.sqrt(n): continue
                    lab = lambda z, t: cv2.cvtColor(z[t][:, :3][None], cv2.COLOR_RGB2LAB)[0].astype(float); la, lb = lab(a, p), lab(b, q)
                    if np.abs(np.median(la, 0) - np.median(lb, 0))[1:].max() > 12: continue
                    r = Image.fromarray(b); r.alpha_composite(Image.fromarray(a)); g = cams[i] if p.sum() >= q.sum() else cams[j]; novo = s.camada(np.array(r), g['nome'], id=g['id'], ver=True)
                    op = [[novo if k == onde else c for k, c in enumerate(cams) if k not in (i, j) or k == onde] for onde in (i, j)]; d, f = min((((np.abs(antes - np.array(s.monta(x)).astype(int)).max(2) > 40).sum(), x) for x in op), key=lambda x: x[0])
                    if d > .03 * n + 5: continue
                    print(f"juntou {cams[i]['nome']} e {cams[j]['nome']}", file=sys.stderr); cams = f; ja = True; break
                if ja: break
        return cams
    def maos(s, ia, cams):
        """Maos juntas: o modelo as vezes poe as duas no mesmo braco. A que nao encosta no proprio punho vai pro outro braco."""
        br = [i for i, c in enumerate(cams) if c['nome'].startswith('braço')]; e8 = np.ones((3, 3))
        if len(br) != 2: return cams
        def acha(c):
            im = Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA'); f = Image.new('RGBA', (im.width + 40, im.height + 40), 'white'); f.alpha_composite(im, (20, 20)); p = f'{s.dir}/tmp_mao.png'; f.save(p); r = []
            for x in ia('acha', img=p, texto='hand', corte=.4, sai=f'{s.dir}/tmp_m')['r']:
                z = np.array(Image.open(x['m']).convert('L'))[20:-20, 20:-20] > 127; z &= np.array(im)[..., 3] > 60; g = np.zeros(s.topo(cams).shape, bool); y0, x0 = max(0, -c['y']), max(0, -c['x']); z = z[y0:, x0:]; Y, X = c['y'] + y0, c['x'] + x0; z = z[:g.shape[0] - Y, :g.shape[1] - X]; g[Y:Y + z.shape[0], X:X + z.shape[1]] = z
                if g.sum() > 60 and all((g & k).sum() < .3 * min(g.sum(), k.sum()) for k in r): r.append(g)
            return r
        M = {i: acha(cams[i]) for i in br}; i, o = br if len(M[br[0]]) > len(M[br[1]]) else br[::-1]
        if len(M[i]) != 2 or M[o]: return cams
        a = s.cheia(cams[i]); al = a[..., 3] > 60; m1, m2 = M[i]; m2 = m2 & ~m1; l, n = ni.label(al & ~m1 & ~m2, e8)
        if not n: return cams
        import arruma
        resto = al & ~m1 & ~m2; d1, d2 = (ni.distance_transform_edt(~z) for z in (m1, m2)); perto1 = (resto & (d1 < d2)).sum(); total = resto.sum()
        minha, dela, dm, dd = (m1, m2, d1, d2) if perto1 >= total / 2 else (m2, m1, d2, d1); mao_t = dela; print(f'duas maos em {cams[i]["nome"]}: {perto1 / total:.2f} do braco perto da primeira', file=sys.stderr)      # o braco e de quem tem a maior parte dele por perto
        if min(perto1, total - perto1) > .3 * total: return cams      # nao da pra saber de quem e
        ys, xs = np.nonzero(al); sl = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; h, w = al[sl].shape; f = min(1, 320 / max(h, w)); tam = (max(1, round(w * f)), max(1, round(h * f))); red = lambda z: cv2.resize(z[sl].astype(np.float32), tam, interpolation=cv2.INTER_AREA) > .5
        R_, s1, s2 = red(resto), red(resto & (dd < .4 * dm)), red(resto & (dm < .7 * dd)); s1 &= R_; s2 &= R_ & ~s1; punho = np.zeros_like(al)
        if s1.any() and s2.any(): z = arruma.corte_minimo(R_, np.clip(cv2.resize(arruma.relevo(a[sl]), tam, interpolation=cv2.INTER_AREA) * 1.3, 0, 1), s1, s2)[0]; punho[sl] = cv2.resize(z.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > .5
        l, n = ni.label(resto & punho, e8); k = [q for q in range(1, n + 1) if (ni.binary_dilation(l == q, e8, 4) & dela).any()]; dela = dela | np.isin(l, k)      # o punho que veio junto com ela
        r_ = max(3, round(.008 * max(h, w))); fica = resto & ~dela; l, n = ni.label(cv2.erode(np.pad(fica, 1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2))[1:-1, 1:-1], e8)      # resto do punho preso ao outro so por um fio
        if n:
            q = np.bincount(l.ravel()); q[0] = 0; dono = ni.distance_transform_edt(l == 0, return_indices=True)[1]; meu = l[tuple(dono)] == q.argmax(); dela = dela | fica & ~meu & (ni.distance_transform_edt(~dela) < .12 * max(h, w))
        l, n = ni.label(resto & ~dela, e8); q = np.bincount(l.ravel()); q[0] = 0; dela = dela | (resto & ~dela & (q < .02 * q.max())[l] & (dd < .25 * max(h, w)))
        nucleo = cv2.erode(np.pad(dela, 1).astype(np.uint8), np.ones((5, 5), np.uint8))[1:-1, 1:-1]; l, n = ni.label(nucleo, e8)      # lasca entre os dedos da frente nao e da mao de tras
        if n: q = np.bincount(l.ravel()); q[0] = 0; dela &= ni.binary_dilation((q > .05 * q.max())[l] & (l > 0), e8, 5)
        if dela.sum() > .5 * al.sum(): return cams
        corpo = resto & ~dela
        dela = ni.binary_dilation(dela, e8, 1) & ~minha & ~corpo & (a[..., 3] > 0) | dela; ao = s.cheia(cams[o]); no = ao.copy(); no[dela] = a[dela]; ai = a.copy(); ai[dela] = 0; sobra = np.zeros_like(a); sobra[dela] = a[dela]
        novo = lambda y, c: s.camada(y, c['nome'], id=c['id'], ver=c['ver']); ci, co = novo(ai, cams[i]), novo(no, cams[o])
        if not ci or not co: return cams
        antes = np.array(s.monta(cams)).astype(int); base_ = [ci if k == i else dict(c) for k, c in enumerate(cams) if k != o]; j = next(k for k, c in enumerate(base_) if c['id'] == ci['id']); op = []
        for k in sorted({o, j + 1}): f = base_[:k] + [co] + base_[k:]; op.append((int((np.abs(antes - np.array(s.monta(f)).astype(int)).max(2) > 40).sum()), k, f))
        d, _, fim = min(op, key=lambda x: x[:2])
        if d > .03 * dela.sum() + 30:                                # o braco passa atras de outra coisa: a mao vira camada propria, logo atras da outra mao
            f = [ci if k == i else dict(c) for k, c in enumerate(cams)]; co = s.camada(sobra, 'mão' + cams[o]['nome'][len('braço'):].replace(' e mão', '').replace(' com luva', '')); fim = f[:i + 1] + [co] + f[i + 1:]; d = int((np.abs(antes - np.array(s.monta(fim)).astype(int)).max(2) > 40).sum())
            if d > .03 * dela.sum() + 30: print(f'maos: mudaria {d} px', file=sys.stderr); return cams
        print(f'mao devolvida: {int(dela.sum())} px em {co["nome"]}', file=sys.stderr); s.m['prontas'] = s.m.get('prontas', []) + [co['id']]
        try: return s.mao_espelho(fim, ci['id'], minha, co['id'], mao_t & dela)      # a IA desenha uma segunda mao grudada (18 tentativas, 22/12): os dedos vem da outra mao
        except Exception as e: print('mao_espelho', repr(e), file=sys.stderr); return fim
    PE = ('pé', 'bota', 'sapato', 'salto', 'tênis', 'sandália')
    def pernas(s, ia, cams):
        """Pernas cruzadas que vieram juntas: o contorno da perna da frente sai do proprio sapato e para no traco. A de tras fica com o resto."""
        pes = [c for c in cams if c['nome'].startswith(s.PE) and c['nome'].endswith(('esquerda', 'direita'))]; i = next((k for k, c in enumerate(cams) if c['nome'] == 'perna'), None); e8 = np.ones((3, 3))
        if i is None or len(pes) != 2 or not cams[i]['ver']: return cams
        c = cams[i]; a = s.cheia(c); m = a[..., 3] > 60; f = Image.new('RGBA', (s.v['W'], s.v['H']), 'white'); f.alpha_composite(Image.fromarray(a)); arq = f'{s.dir}/tmp_perna.png'; f.convert('RGB').save(arq); pes = sorted(pes, key=lambda p: -(p['y'] + p['h'])); tent = []
        def eixo(p):                                           # do sapato pra cima, pelo meio da canela, ate as pernas se juntarem
            z = s.cheia(p)[..., 3] > 60; k = m & ni.binary_dilation(z, e8, max(4, c['h'] // 80)); ys = np.nonzero(k.any(1))[0]
            if not len(ys): return []
            y = int(ys[len(ys) // 2]); x = np.nonzero(k[y])[0].mean(); lg = None; r = []
            while y > c['y'] + .3 * c['h']:
                l, _ = ni.label(m[y]); q = l[int(np.clip(x, 0, m.shape[1] - 1))]
                if not q: break
                xs = np.nonzero(l == q)[0]
                if lg is not None and len(xs) > 1.4 * lg: break
                lg = len(xs) if lg is None else .9 * lg + .1 * len(xs); x = xs.mean(); r.append((float(x), float(y))); y -= 1
            return [r[int(t * (len(r) - 1))] for t in (.1, .5, .9)] if len(r) > 5 else []
        E_ = [eixo(p) for p in pes]; yc = int(c['y'] + .2 * c['h']); xs = np.nonzero(m[yc])[0]
        if not E_[0] or len(xs) < 12: return cams
        for lado in (0, 1):
            cx = [(float(xs[int(q * (len(xs) - 1))]), float(yc)) for q in ((.2, .8) if lado == 0 else (.8, .2))]; pts = E_[0] + cx[:1] + E_[1] + cx[1:]; labs = [1] * (len(E_[0]) + 1) + [0] * (len(E_[1]) + 1); sai = f'{s.dir}/tmp_pm{lado}.png'
            ia('contorno', img=arq, pts=pts, labs=labs, sai=sai); z = np.array(Image.open(sai).convert('L')) > 127; z &= m
            for w in (z, m & ~z):                              # migalha vai pro outro lado
                l, n = ni.label(w, e8); q = np.bincount(l.ravel()); q[0] = 0; z ^= w & (q < .03 * max(1, q.max()))[l]
            maior = lambda w: (lambda q: q[1:].max() / max(1, w.sum()) if len(q) > 1 else 0)(np.bincount(ni.label(w, e8)[0].ravel())); part = z.sum() / m.sum(); b = ni.binary_dilation(z, e8, 1) & m & ~z; g = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32); esc = float((ni.maximum_filter(g, 9) - ni.minimum_filter(g, 5))[b].mean()) if b.any() else 0      # a divisa boa passa em cima do traco
            print(f'pernas: lado {lado}, parte {part:.2f}, inteiras {maior(z):.2f} {maior(m & ~z):.2f}, traco {esc:.0f}', file=sys.stderr)
            if .25 < part < .8 and maior(z) > .97: tent.append((esc * maior(m & ~z), z))
        if not tent or max(tent, key=lambda t: t[0])[0] < 25: return cams
        z = max(tent, key=lambda t: t[0])[1]; import arruma
        esc_ = m & (s.topo(cams) != i); esc_[int(c['y'] + .5 * c['h']):] = False; ys = np.nonzero(esc_.sum(1) > 3)[0]      # a coxa escondida pela saia: a linha entre as duas continua reta, colada no traco
        if len(ys):
            y1 = min(m.shape[0] - 1, ys.max() + 4); zl = np.nonzero(z[y1:y1 + max(8, c['h'] // 8)].any(0))[0]; ol = np.nonzero((m & ~z)[y1:y1 + max(8, c['h'] // 8)].any(0))[0]; e1 = len(zl) > 0 and len(ol) > 0 and zl.mean() < ol.mean(); P_ = []
            for y in range(y1, min(m.shape[0], y1 + max(24, c['h'] // 8))):
                q, r = z[y], (m & ~z)[y]
                if q.sum() < 4 or r.sum() < 4: continue
                e_, d_ = (q, r) if e1 else (r, q); P_.append((y, int((np.cumsum(e_) + d_.sum() - np.cumsum(d_)).argmax()) + .5))      # onde a linha separa melhor: fiapo do outro lado nao puxa
            if len(P_) > 6:
                P_ = np.array(P_, float); k_ = np.polyfit(*P_.T, 1); er = np.abs(P_[:, 1] - np.polyval(k_, P_[:, 0])); k_ = np.polyfit(*P_[er <= max(1.5, np.median(er) * 1.5)].T, 1); rel = arruma.relevo(a); xl = {}
                for y in range(y1, c['y'] - 1, -1): x = int(np.polyval(k_, y)); w = slice(max(0, x - 9), x + 10); g_ = rel[y, w] * np.hanning(21)[1:-1][:len(rel[y, w])]; xl[y] = w.start + int(g_.argmax()) if len(g_) and g_.max() > .15 else x
                yy = sorted(xl); xs_ = ni.median_filter(np.array([xl[y] for y in yy], float), 15, mode='nearest')
                for y, x in zip(yy, xs_): q = np.arange(m.shape[1]) <= x; z[y] = (q if e1 else ~q) & m[y]
        for w_ in (z, m & ~z): l, n = ni.label(ni.binary_opening(w_, e8, 1), e8); q = np.bincount(l.ravel()); q[0] = 0; z ^= w_ & ~ni.binary_dilation((q > .03 * max(1, q.max()))[l] & (l > 0), e8, 2)      # fio solto vai com a outra perna
        d1, d2 = (ni.distance_transform_edt(~q) for q in (z, m & ~z)); z = d1 <= d2; fr, tr = a.copy(), a.copy(); fr[~z] = 0; tr[z] = 0; lados = [p['nome'].rsplit(' ', 1)[1] for p in pes]
        novas = [s.camada(fr, 'perna ' + lados[0]), s.camada(tr, 'perna ' + lados[1])]; s.m['prontas'] = s.m.get('prontas', []) + [x['id'] for x in novas if x]      # a IA punha volume na coxa de tras
        if not all(novas): return cams
        print('pernas separadas', file=sys.stderr); return cams[:i] + novas + cams[i + 1:]
    def agrega(s, ia, cams):
        """Fone com hastes, copos e enfeites soltos: tudo que encosta nele e a IA diz que e fone fica numa camada so."""
        e8 = np.ones((3, 3)); o = f"{s.dir}/img/{s.v['original']}"; i = next((k for k, c in enumerate(cams) if c['nome'].startswith('fone')), None)
        if i is None: return cams
        u = np.zeros((s.v['H'], s.v['W']), bool); fid = cams[i]['id']
        for x in ia('acha', img=o, texto='headphones', corte=.25, sai=f'{s.dir}/tmp_a')['r'][:4]: u |= np.array(Image.open(x['m']).convert('L')) > 127
        lab = lambda a, m: cv2.cvtColor(a[m][:, :3][None], cv2.COLOR_RGB2LAB)[0].astype(float); S = s.tela(); mudou = True; grupo = s.topo(cams) == i; feitos = set(); tons = []
        while mudou:
            mudou = False; topo = s.topo(cams); antes = np.array(s.monta(cams)).astype(int)
            for k, c in enumerate(cams):
                if not c['nome'].startswith('pedaço solto') or c['id'] in feitos: continue
                v = topo == k; n = v.sum()
                if n < 60: continue
                den = (u & v).sum() / n; toca = (ni.binary_dilation(grupo, e8, 5) & v).sum(); print(f"agrega {c['nome']}: {int(n)} px, dentro {den:.2f}, toca {int(toca)}", file=sys.stderr)
                med = np.median(lab(S, v), 0); escuro = np.median(lab(S, v), 0)[0] < 60 and (lab(S, grupo)[:, 0] < 60).mean() > .12 and ni.distance_transform_edt(~grupo)[v].min() < .8 * np.sqrt(n); par = any(np.abs(med - t).max() < 9 and .15 < n / q < 6 for t, q in tons)      # o mesmo enfeite, do outro lado da cabeca
                if not (den > .6 or par or escuro and tons or toca > .4 * np.sqrt(n) and (den > .2 or (np.abs(np.median(lab(S, v), 0) - np.median(lab(S, topo == next(j for j, y in enumerate(cams) if y['id'] == fid)), 0))[1:] < 14).all())): continue
                j = next(q for q, y in enumerate(cams) if y['id'] == fid); f, p = s.cheia(cams[j]), s.cheia(c); melhor = None
                for so in (False, True):                       # inteira; se a parte escondida atrapalhar, so o que se ve
                    p2 = p.copy(); p2[~ni.binary_dilation(v, e8, 1) if so else np.zeros_like(v)] = 0; r = Image.fromarray(f); r.alpha_composite(Image.fromarray(p2)); novo = s.camada(np.array(r), cams[j]['nome'], id=fid, ver=True)
                    for onde in (j, k):
                        l = [novo if q == onde else y for q, y in enumerate(cams) if q not in (j, k) or q == onde]; d = (np.abs(np.array(s.monta(l)).astype(int) - antes).max(2) > 40).sum()
                        if melhor is None or d < melhor[0]: melhor = (d, l)
                    if melhor[0] < .02 * n + 10: break
                if melhor[0] < .05 * n + 15: print(f"juntou {c['nome']} no fone", file=sys.stderr); cams = melhor[1]; grupo |= v; tons.append((med, n)); mudou = True; feitos.clear(); break
                print(f"agrega: mudaria {int(melhor[0])} px", file=sys.stderr); feitos.add(c['id'])
        return cams
    def expulsa(s, ia, cams):
        """Mecha de cabelo que veio presa nos oculos ou no chapeu: volta pro cabelo que esta atras dela."""
        from scipy.spatial import cKDTree
        e8 = np.ones((3, 3)); o = f"{s.dir}/img/{s.v['original']}"; S = s.tela(); LAB = cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32)
        for c0 in list(cams):
            t = next((t for t, p in nomes.T['óculos'] + nomes.T['chapéu ou enfeite'] if p == nomes.base(c0['nome'])), None)
            if t is None or nomes.base(c0['nome']).startswith('fone') or t in ('hair ornament', 'animal ears', 'horns', 'covered eyes', 'blindfold'): continue
            topo = s.topo(cams); i = next(k for k, x in enumerate(cams) if x['id'] == c0['id']); v = topo == i; u = np.zeros_like(v)
            for x in ia('acha', img=o, texto=t.replace(' on head', ''), corte=.35, sai=f'{s.dir}/tmp_a')['r'][:2]: u |= np.array(Image.open(x['m']).convert('L')) > 127
            if (u & v).sum() < .5 * v.sum(): continue
            fora = ni.binary_opening(v & ~ni.binary_dilation(u, e8, 2), e8, 1); l, n = ni.label(fora, e8); sai = {}
            dentro = cKDTree(LAB[v & u][::max(1, int((v & u).sum()) // 6000)])
            for k in range(1, n + 1):
                z = l == k
                if z.sum() < 60: continue
                viz = topo[ni.binary_dilation(z, e8, 4) & ~v]; viz = [j for j in viz[viz > i] if cams[j]['nome'].startswith('cabelo')]
                if not viz: continue
                j = int(np.bincount(viz).argmax()); perto = (topo == j) & ni.binary_dilation(z, e8, 60)
                if perto.sum() < 60: continue
                p = LAB[z]; meu, dele = dentro.query(p)[0].mean(), cKDTree(LAB[perto][::max(1, int(perto.sum()) // 6000)]).query(p)[0].mean(); print(f"{c0['nome']}: lasca de {int(z.sum())} px, cor {meu:.1f} x {dele:.1f} de {cams[j]['nome']}", file=sys.stderr)
                if dele < meu: sai[j] = sai.get(j, np.zeros_like(v)) | z
            if not sai: continue
            f = list(cams); a = s.cheia(cams[i]); tudo = np.zeros_like(v)
            for j, z in sai.items():
                z = ni.binary_dilation(z, e8, 3) & v & ~u; b = s.cheia(cams[j]); b[z, :3] = S[z]; b[z, 3] = 255; f[j] = s.camada(b, cams[j]['nome'], id=cams[j]['id'], ver=cams[j]['ver'], **{q: cams[j][q] for q in ('prof', 'presa') if q in cams[j]}); tudo |= z
            a[tudo] = 0; f[i] = s.camada(a, c0['nome'], id=c0['id'], ver=c0['ver'], **{q: c0[q] for q in ('prof', 'presa') if q in c0})
            if all(f):                                         # no meio do caminho ha outra peca: a beirada dela aparecia com a cor errada
                ruim = (np.abs(np.array(s.monta(f)).astype(int) - np.array(s.monta(cams)).astype(int)).max(2) > 24) & tudo; t2 = s.topo(f)
                for j in range(i + 1, max(sai)):
                    b = s.cheia(f[j]); q = ruim & (b[..., 3] > 0)
                    if not q.any() or j in sai: continue
                    if f[j]['nome'].startswith(('cabelo', 'pedaço')): q &= t2 == j; b[q, :3] = S[q]; b[q, 3] = 255
                    else: b[q] = 0                             # cilio e sobrancelha: a mecha passa por cima deles, ali eles nao aparecem
                    x = s.camada(b, f[j]['nome'], id=f[j]['id'], ver=f[j]['ver'], **{w: f[j][w] for w in ('prof', 'presa') if w in f[j]}); f[j] = x or f[j]
            d = (np.abs(np.array(s.monta(f)).astype(int) - np.array(s.monta(cams)).astype(int)).max(2) > 40).sum()
            if all(f) and d < .05 * tudo.sum() + 15: print(f"{c0['nome']}: {int(tudo.sum())} px voltam pro cabelo", file=sys.stderr); cams = f
            else: print(f"{c0['nome']}: devolver mudaria {int(d)} px", file=sys.stderr)
        return cams
    ENFEITES = ('star hair ornament', 'hairclip', 'hair ornament', 'heart hair ornament', 'x hair ornament', 'food-themed hair ornament', 'hair flower')
    def enfeites(s, ia, cams, g):
        """Estrela, presilha e bolinha desenhadas no cabelo: saem pra uma camada so, e o cabelo e fechado por baixo."""
        e8 = np.ones((3, 3)); o = f"{s.dir}/img/{s.v['original']}"; cab = [k for k, c in enumerate(cams) if c['nome'].startswith('cabelo')]; termos = [t for t in s.ENFEITES if g.get(t, 0) > .3]
        print('enfeites pedidos:', termos, file=sys.stderr)
        if not cab or not termos: return cams
        S = s.tela(); LAB = cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32); topo = s.topo(cams); u = np.zeros(topo.shape, bool)
        d = np.isin(topo, cab); ys, xs = np.nonzero(d); L = int(max(260, np.ptp(ys) / 2.2, np.ptp(xs) / 2.2)); img = Image.fromarray(np.where(d[..., None], S, 255).astype(np.uint8))      # de perto: sao pequenos demais no desenho inteiro
        for t in dict.fromkeys(['star' if 'star' in t else 'heart' if 'heart' in t else 'flower' if 'flower' in t else 'hair clip' for t in termos]):
            for y0 in range(ys.min(), ys.max(), int(L * .75)):
                for x0 in range(xs.min(), xs.max(), int(L * .75)):
                    if d[y0:y0 + L, x0:x0 + L].mean() < .08: continue
                    q = img.crop((x0, y0, x0 + L, y0 + L)); fz = 900 / L; arq = f'{s.dir}/tmp_cab.png'; q.resize((900, 900), Image.LANCZOS).save(arq)
                    for x in ia('acha', img=arq, texto=t, corte=.2, sai=f'{s.dir}/tmp_e')['r'][:8]:
                        z = np.array(Image.open(x['m']).convert('L').resize((L, L), Image.BILINEAR)) > 127; m = np.zeros_like(u); h, w = m[y0:y0 + L, x0:x0 + L].shape; m[y0:y0 + L, x0:x0 + L] = z[:h, :w]; n = m.sum()
                        if n < 60 or n > .003 * m.size or (d & m).sum() < .85 * n: continue
                        anel = ni.binary_dilation(m, e8, 6) & ~ni.binary_dilation(m, e8, 2) & d; nuc = ni.binary_erosion(m, e8, 2); nuc = nuc if nuc.sum() > 20 else m
                        dif = float(np.linalg.norm((np.median(LAB[nuc], 0) - np.median(LAB[anel], 0))[1:])) if anel.sum() > 20 else 0; ys_, xs_ = np.nonzero(m); cheio = n / ((np.ptp(ys_) + 1) * (np.ptp(xs_) + 1)); print(f'enfeite {t}: {int(n)} px em {int(xs_.mean())},{int(ys_.mean())}, cor {dif:.0f}, cheio {cheio:.2f}', file=sys.stderr)
                        if dif <= 22: continue
                        from scipy.spatial import cKDTree
                        viz = LAB[ni.binary_dilation(m, e8, 80) & ~ni.binary_dilation(m, e8, 3) & d]; igual = float((cKDTree(viz[::max(1, len(viz) // 6000)]).query(LAB[nuc][::max(1, int(nuc.sum()) // 2000)])[0] < 5).mean()) if len(viz) else 1; print(f'  cor que ja existe no cabelo: {igual:.2f}', file=sys.stderr)      # sombra do proprio cabelo nao e enfeite
                        if igual < .35 and cheio > .35 and .4 < (np.ptp(ys_) + 1) / (np.ptp(xs_) + 1) < 2.5: u |= m
        if not u.any(): return cams
        z = ni.binary_dilation(u, e8, 2) & np.isin(topo, cab); f = list(cams)
        for k in cab:
            q = z & (topo == k)
            if not q.any(): continue
            a = s.cheia(cams[k]); q &= a[..., 3] > 127; ys, xs = np.nonzero(q); sl = np.s_[max(0, ys.min() - 20):ys.max() + 21, max(0, xs.min() - 20):xs.max() + 21]; r = a[sl]; buraco = q[sl] | (r[..., 3] < 128); cheio = cv2.inpaint(cv2.cvtColor(r[..., :3], cv2.COLOR_RGB2BGR), buraco.astype(np.uint8), 4, cv2.INPAINT_TELEA)[..., ::-1]; r[q[sl], :3] = cheio[q[sl]]; a[sl] = r
            f[k] = s.camada(a, cams[k]['nome'], id=cams[k]['id'], ver=cams[k]['ver'], **{w: cams[k][w] for w in ('prof', 'presa') if w in cams[k]})
        im = np.dstack([np.array(s.monta(cams))[..., :3], (z * 255).astype(np.uint8)]); im[~z] = 0; f.insert(min(k for k in cab if (z & (topo == k)).any()), s.camada(im, 'enfeites do cabelo')); d = (np.abs(np.array(s.monta(f)).astype(int) - np.array(s.monta(cams)).astype(int)).max(2) > 40).sum()
        if d > .05 * z.sum() + 15: print(f'enfeites: mudaria {int(d)} px', file=sys.stderr); return cams
        print(f'enfeites separados: {int(z.sum())} px', file=sys.stderr); return f
    def espalhada(s, c):
        l, n = ni.label(s.cheia(c)[..., 3] > 60, np.ones((3, 3))); q = np.bincount(l.ravel())[1:]; return bool(len(q) and (q > .01 * q.sum()).sum() >= 3 and q.max() < .7 * q.sum())
    def mao_espelho(s, cams, frente, m_frente, tras, m_tras):
        """Dedos escondidos da mao de tras: a mao da frente, espelhada e encaixada nela, so embaixo do que tampa. O que se ve nao muda."""
        from scipy.optimize import minimize
        e8 = np.ones((3, 3)); i, o = (next(k for k, c in enumerate(cams) if c['id'] == q) for q in (frente, tras)); A_, B = s.cheia(cams[i]), s.cheia(cams[o]); v = np.ones(m_tras.shape, np.float32)
        for c in cams[:o]:
            if c['ver']: v *= 1 - s.vista(c, cams)[..., 3] / 255.
        tampa = v < .015; ys, xs = np.nonzero(m_frente); yt, xt = np.nonzero(m_tras); R = int(1.6 * max(np.ptp(ys), np.ptp(xs))); cy, cx = yt.mean(), xt.mean(); y0, x0 = int(max(0, cy - R)), int(max(0, cx - R)); sl = np.s_[y0:int(cy + R), x0:int(cx + R)]
        k = 110 / R; red = lambda q: cv2.resize(q[sl].astype(np.float32), None, fx=k / 2 * 2, fy=k, interpolation=cv2.INTER_AREA); Vv, Tt = red(m_tras), red(tampa & ~m_tras); outra = np.clip(red(B[..., 3] > 60) - Vv, 0, 1); Ff = np.clip(1 - Vv - Tt - outra, 0, 1); fy, fx = ys.mean(), xs.mean(); molde = cv2.GaussianBlur(m_frente.astype(np.float32), (0, 0), .4 / k)
        def mat(p):                                            # do lugar novo pra mao da frente (espelhada no x)
            tx, ty, ang, e = p; c_, s_ = np.cos(ang) / e, np.sin(ang) / e; Ai = np.array([[-c_, -s_], [-s_, c_]]); return np.c_[Ai, np.array([fx, fy]) - Ai @ np.array([tx, ty])]
        def leva(q, p, inter, esc=1.):
            Mx = mat(p); tam = Vv.shape if esc != 1 else m_tras[sl].shape; Ms = np.c_[Mx[:, :2] / esc, Mx[:, 2] + Mx[:, :2] @ np.array([x0, y0])]; return cv2.warpAffine(q, Ms.astype(np.float32), tam[::-1], flags=inter | cv2.WARP_INVERSE_MAP)
        sv = Vv.sum() + 1e-6
        def custo(p):
            if not .75 < p[3] < 1.25 or abs(p[2]) > 1.2: return 9.
            w = leva(molde, p, cv2.INTER_LINEAR, k); return float(((1 - w) * Vv).sum() / sv + 1.3 * (w * Ff).sum() / sv + .25 * (w * outra).sum() / sv + .5 * abs(p[3] - 1))
        ini = sorted((custo((cx + dx, cy + dy, ang, 1.)), (cx + dx, cy + dy, ang, 1.)) for dx in np.linspace(-.35, .6, 8) * np.ptp(ys) for dy in np.linspace(-.3, .5, 7) * np.ptp(ys) for ang in np.radians(np.arange(-60, 61, 12)))[:6]
        m = min((minimize(custo, p, method='Nelder-Mead', options=dict(maxiter=220, initial_simplex=np.array([p] + [np.array(p) + d for d in np.diag([12, 12, .15, .06])]))) for _, p in ini), key=lambda r: r.fun); print(f'mao espelhada: custo {m.fun:.2f}, angulo {np.degrees(m.x[2]):.0f}, tamanho {m.x[3]:.2f}', file=sys.stderr); s.ult_mao = m
        if m.fun > .45: return cams
        so = A_.copy(); so[~ni.binary_dilation(m_frente, e8, 1)] = 0; pm = so.astype(np.float32); pm[..., :3] *= pm[..., 3:] / 255.; w = np.zeros_like(pm); w[sl] = leva(pm, m.x, cv2.INTER_AREA if m.x[3] < 1 else cv2.INTER_LINEAR); al = w[..., 3:]; cor = np.where(al > 0, w[..., :3] * 255. / np.maximum(al, 1), 0)
        nova = tampa & (al[..., 0] > 8) & (B[..., 3] < 250); l, n = ni.label(nova | m_tras, e8); nova &= np.isin(l, np.unique(l[m_tras])); C = B.copy(); a1 = B[..., 3:] / 255.; C[nova] = np.concatenate([B[..., :3] * a1 + cor * (1 - a1), np.maximum(B[..., 3:], al)], 2)[nova].clip(0, 255).round().astype(np.uint8)
        f = list(cams); f[o] = s.camada(C, cams[o]['nome'], id=cams[o]['id'], ver=True); d = int((np.abs(np.array(s.monta(f)).astype(int) - np.array(s.monta(cams)).astype(int)).max(2) > 40).sum()); print(f'dedos escondidos: {int(nova.sum())} px, desenho muda {d} px', file=sys.stderr); return f if d < 20 else cams
    def raspas(s, cams):
        """Lasca de roupa que veio no braco: vai pra roupa que esta logo atras."""
        e8 = np.ones((3, 3)); S = s.tela()
        for c0 in [c for c in cams if c['nome'].startswith('braço')]:
            i = next(k for k, c in enumerate(cams) if c['id'] == c0['id']); topo = s.topo(cams); a = s.cheia(cams[i]); m = a[..., 3] > 60; ys, xs = np.nonzero(m)
            if not len(ys): continue
            r = max(2, round(.012 * max(np.ptp(ys), np.ptp(xs)))); nu = cv2.erode(np.pad(m, 1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))[1:-1, 1:-1]; l, n = ni.label(nu, e8); q = np.bincount(l.ravel()); q[0] = 0; firme = ni.distance_transform_edt(~((q > .02 * max(1, q.max()))[l] & (l > 0))) <= 1.9 * r + 1; pele = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2HSV); clara = (pele[..., 2] > 200) & (pele[..., 1] < 110); l, n = ni.label(m & ~firme, e8); f = list(cams); tudo = np.zeros_like(m)
            for k in range(1, n + 1):
                z = l == k; v = ni.binary_dilation(z, e8, 1) & (topo == i) & (a[..., 3] > 0)
                if z.sum() < 12 or (clara & z).sum() > .3 * z.sum(): continue
                viz = topo[ni.binary_dilation(z, e8, 3) & ~m]; viz = [j for j in viz if j >= 0 and j != i and cams[j]['nome'].startswith(('roupa', 'camis', 'jaqueta', 'casaco', 'vestido', 'uniforme', 'saia'))]
                if len(viz) < 6: continue
                j = int(np.bincount(viz).argmax()); b = s.cheia(f[j]); b[v, :3] = S[v]; b[v, 3] = 255; f[j] = s.camada(b, cams[j]['nome'], id=cams[j]['id'], ver=cams[j]['ver']); tudo |= z | v
            if not tudo.any(): continue
            a[tudo] = 0; f[i] = s.camada(a, c0['nome'], id=c0['id'], ver=c0['ver']); d = (np.abs(np.array(s.monta(f)).astype(int) - np.array(s.monta(cams)).astype(int)).max(2) > 40).sum(); print(f"raspas de {c0['nome']}: {int(tudo.sum())} px, muda {int(d)}", file=sys.stderr)
            if d < .2 * tudo.sum() + 15: cams = f
        return cams
    def nomear(s, ia, cams):
        o = f"{s.dir}/img/{s.v['original']}"; g = ia('etiquetas', img=o)['t']; s.m['etiquetas'] = g; s.m['prontas'] = []; ns = []; cams = s.fecha_borda(s.fundo_preso(s.limpa_cilios(s.encaixa(cams)))); cams = s.maos(ia, s.desgruda(ia, s.repetido(s.acessorios(ia, cams, g)), g))
        for f in (s.raspas, lambda c: s.agrega(ia, c), lambda c: s.expulsa(ia, c), lambda c: s.enfeites(ia, c, g), lambda c: s.pernas(ia, c)):
            try: cams = f(cams)
            except Exception as e: print('acerto', repr(e), file=sys.stderr)      # um acerto que falha nao derruba os outros
        for c in cams:
            p = None
            if nomes.base(c['nome']) in ('pedaço solto', 'objeto', 'chapéu ou enfeite', 'gola ou laço'): p = ia('etiquetas', img=f"{s.dir}/img/{c['arq']}")['t']
            ns.append(nomes.melhora(c['nome'], g, p))
        lim = next((c for c in cams if c['nome'].startswith('rosto')), None); fr = [i for i, c in enumerate(cams) if c['nome'].startswith('cabelo da frente mecha')]
        if fr and g.get('ahoge', 0) > .35:                     # o fio solto: a mecha pequena mais alta
            i = min(fr, key=lambda i: cams[i]['y']); tot = sum(cams[j]['w'] * cams[j]['h'] for j in fr)
            if cams[i]['w'] * cams[i]['h'] < .25 * tot: ns[i] = 'ahoge'
        if lim:
            for i in fr:
                c = cams[i]; cx = c['x'] + c['w'] / 2
                if ns[i] == 'ahoge': continue
                if c['y'] + c['h'] > lim['y'] + .75 * lim['h'] and not lim['x'] + .25 * lim['w'] < cx < lim['x'] + .75 * lim['w']: ns[i] = 'mecha lateral ' + ('esquerda' if cx < lim['x'] + lim['w'] / 2 else 'direita')
                elif lim['x'] - .1 * lim['w'] < cx < lim['x'] + 1.1 * lim['w']: ns[i] = 'franja'
        for c, n in zip(cams, nomes.sem_repetir(ns)): c['nome'] = limpa_nome(n)
        t = s.topo(cams); 
        for i, c in enumerate(cams):                           # pedaco sem nome: diz de quem ele esta perto
            if c['nome'].startswith('pedaço solto'):
                q = t == i; v = t[ni.binary_dilation(q, np.ones((3, 3)), 6) & ~q]; v = v[v >= 0]; v = v[[not cams[j]['nome'].startswith('pedaço') for j in v]] if len(v) else v
                if len(v): c['nome'] = limpa_nome('pedaço de ' + nomes.base(cams[int(np.bincount(v).argmax())]['nome']))
        cams = s.sobras(cams, t)
        for c, n in zip(cams, nomes.sem_repetir([c['nome'] for c in cams])): c['nome'] = n
        return cams
    def sobras(s, cams, t):
        """Letreiro, mancha e sombra do fundo: pedaco que nenhuma IA reconheceu e que mal encosta na personagem. Vai tudo pra uma camada so, desligada; nada e apagado."""
        so = {i for i, c in enumerate(cams) if c['nome'].startswith('pedaço')}; gente = np.isin(t, [i for i in range(len(cams)) if i not in so]); fora = []
        for i in so:
            q = t == i; anel = ni.binary_dilation(q, np.ones((3, 3)), 4) & ~q
            seg = np.isin(t, [k for k in range(len(cams)) if cams[k]['nome'].startswith(('braço', 'mão'))])[anel].mean()      # o que a mao segura nao e sobra
            if q.any() and gente[anel].mean() < .3 and not (seg > .03 and q.sum() > .0004 * q.size): fora.append(i)
        if not fora: return cams
        im = np.zeros(t.shape + (4,), np.uint8)
        for i in sorted(fora, reverse=True): a = s.cheia(cams[i]); k = a[..., 3] >= im[..., 3]; im[k] = a[k]
        x = s.camada(im, 'sobra do fundo', ver=False); return [c for i, c in enumerate(cams) if i not in fora] + ([x] if x else [])
    MEMBROS = (('hand', 'mão', ('braço', 'mão', 'luva')), ('foot', 'pé', ('pé', 'bota', 'sapato', 'salto', 'tênis', 'sandália', 'perna', 'meia')), ('arm', 'braço', ('braço', 'mão', 'manga')), ('leg', 'perna', ('perna', 'meia', 'pé', 'bota')))
    def confere(s, ia, cams, diz, arruma_ja=True):
        """Braco, mao, perna e pe que aparecem no desenho tem que ter camada. O que faltar e separado na hora."""
        o = f"{s.dir}/img/{s.v['original']}"; av = []
        for en, pt, vale in s.MEMBROS:
            diz(f'conferindo: {pt}'); r = ia('acha', img=o, texto=en, corte=.42, sai=f'{s.dir}/tmp_c')
            for x in r['r'][:4]:
                m = np.array(Image.open(x['m']).convert('L')) > 127; t = s.topo(cams); bons = [i for i, c in enumerate(cams) if any(w in c['nome'].lower() for w in vale)]
                if m.sum() < .0008 * m.size or m.sum() > .3 * m.size or np.isin(t[m], bons).mean() > .45: continue
                if not arruma_ja: av.append(f'{pt} pode estar faltando'); continue
                try: cams, i, ja = s.criar(ia, cams, m, pt + ' (conferir)', True); av.append(f'{pt} não tinha camada e eu separei')
                except Falha: av.append(f'{pt} parece estar faltando')
        return cams, av
    # ---- saidas
    def psd(s):
        from psd_tools import PSDImage
        p = PSDImage.new(mode='RGBA', size=(s.v['W'], s.v['H']), depth=8)
        cs = s.v['camadas']
        for i, c in reversed(list(enumerate(cs))):
            junto = c.get('presa') and i + 1 < len(cs) and cs[i + 1]['id'] == c['presa']      # mascara de recorte so vale na camada logo de baixo; longe dela, sai ja recortada
            l = p.create_pixel_layer(Image.open(f"{s.dir}/img/{c['arq']}").convert('RGBA') if junto else s.aberta(c, cs), name=c['nome'], top=c['y'], left=c['x'], opacity=255); l.visible = c['ver']; l.clipping = bool(junto)
        b = io.BytesIO(); p.save(b); return b.getvalue()
    def zip(s, projeto):
        b = io.BytesIO()
        with zipfile.ZipFile(b, 'w', zipfile.ZIP_STORED) as z:
            if projeto:
                m = {k: s.m[k] for k in ('nome', 'ajustes', 'tem_alfa', 'vers', 'pos', 'entrada')} | {k: s.m.get(k, []) for k in ('marcas', 'erros')}; z.writestr('projeto.json', json.dumps(dict(plasmia=1, **m), ensure_ascii=False))
                usados = {c['arq'] for v in s.m['vers'] for c in v['camadas']} | {v['original'] for v in s.m['vers']} | {v.get('entrada') for v in s.m['vers']} | {s.m['entrada']}
                for n in sorted(usados - {None, ''}): z.write(f'{s.dir}/img/{n}', 'img/' + n)
            else:
                z.writestr(s.m['nome'] + '.psd', s.psd())
                for i, c in enumerate(s.v['camadas'], 1): z.write(f"{s.dir}/img/{c['arq']}", f"camadas/{i:02d} {c['nome']}.png")
        return b.getvalue()

class Plasmia:
    def __init__(s, raiz, cmd, env=None, motores=1, ajuda=None, env_ajuda=None, guarda=None):
        s.ia = Aba.ia = Ajudante(ajuda, env_ajuda, raiz + '/../ia.log') if ajuda else None; s.guarda = guarda; s.raiz = raiz; os.makedirs(raiz, exist_ok=True); s.cmd = cmd; s.env = env; s.uso = time.time(); s.placa = ''; s.abas = {}; s.fila = []; s.extras = []; Aba.motor = s.pede if motores else None; s.avisos = []; s.atual = {}; s.c = threading.Condition(threading.RLock()); s.fim = False
        for i in os.listdir(raiz):
            try: s.abas[i] = Aba(raiz, i)
            except Exception as e: print('aba ilegivel', i, e, file=sys.stderr)
        s.ts = [threading.Thread(target=s.trabalha, args=(k,), daemon=True) for k in range(motores)]; [t.start() for t in s.ts]
        s.guarda = None
        if guarda: s.guardar_em(guarda)
    # ---- exemplos e copia de seguranca (pasta no Drive)
    def guardar_em(s, pasta):
        os.makedirs(pasta, exist_ok=True); s.guarda = pasta; threading.Thread(target=s.espelha, daemon=True).start()
    def espelha(s):
        visto = {}
        while not s.fim:
            time.sleep(20)
            try: s.copia(visto)
            except Exception as e: print('copia', e, file=sys.stderr)
    def copia(s, visto):
        for a in list(s.abas.values()):
            if visto.get(a.id) == a.m['rev'] or not a.v or a.m.get('tarefa') or a.id in s.atual: continue
            d = f'{s.guarda}/{a.id}'; os.makedirs(d + '/img', exist_ok=True)
            with a.t: rev = a.m['rev']; txt = json.dumps(a.m, ensure_ascii=False); usa = {c['arq'] for v in a.m['vers'] for c in v['camadas']} | {v['original'] for v in a.m['vers']} | {a.m['entrada']} | {v['entrada'] for v in a.m['vers'] if v.get('entrada')}
            for n in usa - set(os.listdir(d + '/img')) - {''}: shutil.copyfile(f'{a.dir}/img/{n}', f'{d}/img/{n}')
            open(d + '/aba.json', 'w', encoding='utf-8').write(txt); visto[a.id] = rev
    # ---- edicoes com IA
    def tarefa(s, a, d):
        if d.get('op') not in IA: raise Falha('edição desconhecida')
        if not s.ia: raise Falha('as outras IAs não estão ligadas nessa sessão')
        with a.t:
            if a.m.get('tarefa'): raise Falha('espere terminar: ' + a.m['tarefa'])
            if a.id in s.atual or a in s.fila: raise Falha('espere o recorte terminar')
            if not a.v and d['op'] != 'expandir': raise Falha('essa aba ainda não tem camadas')
            if d.get('pos') is not None and d['pos'] != a.m['pos']: raise Falha('a aba mudou enquanto isso; tente de novo')
            a.m['tarefa'] = 'começando'; a.grava()
        def roda():
            rec = dict(n=secrets.token_hex(4), t='', ruim=False)
            def diz(x): a.m['tarefa'] = x; a.m['rev'] += 1; s.uso = time.time()
            try: ac, cs, mais, rec['t'] = a.com_ia(s.ia, d, diz); a.ped = {k: x for k, x in d.items() if k != 'laco'}; a.nova(ac, cs, **mais) if cs is not None else None
            except Falha as e: rec.update(t=str(e)[:300], ruim=True)
            except Exception as e: import traceback; traceback.print_exc(); rec.update(t=f'deu erro: {e}'[:300], ruim=True)
            a.m.update(tarefa='', recado=rec); a.grava() if a.id in s.abas else None; s.uso = time.time(); s.limpa_tmp(a)
        threading.Thread(target=roda, daemon=True).start()
    def limpa_tmp(s, a):
        for f in os.listdir(a.dir) if os.path.isdir(a.dir) else []:
            if f.startswith('tmp_'): os.remove(f'{a.dir}/{f}')
    # ---- fila
    def liga(s, k):
        p = subprocess.Popen(s.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f'{s.raiz}/../motor{k}.log', 'a'), text=True, encoding='utf-8', env=s.env, start_new_session=True); s.placa = s.le(p).get('placa', ''); return p
    def le(s, p):
        while True:
            l = p.stdout.readline()
            if not l: raise RuntimeError('o motor parou no meio')
            if l.startswith('@@'): return json.loads(l[2:])
    def pede(s, req, diz):
        """Um pedido curto ao motor (uma peca so), de dentro de uma edicao. Passa na frente da fila; espera o recorte que ja esta rodando."""
        x = dict(req=req, diz=diz, ev=threading.Event(), r=None); diz('esperando a placa')
        with s.c: s.extras.append(x); s.c.notify_all()
        while not x['ev'].wait(1):
            if s.fim: raise Falha('o Plasmia está desligando')
        if 'erro' in x['r']: raise Falha('o modelo deu erro: ' + x['r']['erro'][:200])
        return x['r']
    def atende(s, p, x):
        try:
            p.stdin.write(json.dumps(x['req']) + '\n'); p.stdin.flush()
            while True:
                r = s.le(p); s.uso = time.time()
                if 'k' in r: x['diz'](f"{r['etapa']} ({round(r['k'] * 100)}%)"); continue
                x['r'] = r; break
        except Exception as e: x['r'] = dict(erro=str(e)); p.kill() if p.poll() is None else None
        finally: x['ev'].set()
    def trabalha(s, k):
        p = None
        while not s.fim:
            try:
                if p is None or p.poll() is not None: p = s.liga(k)
            except Exception as e:
                s.placa = 'motor não ligou'; print('motor', e, file=sys.stderr)
                while s.extras: x = s.extras.pop(); x['r'] = dict(erro='o motor não ligou'); x['ev'].set()
                time.sleep(10); continue
            with s.c:
                if not s.fila and not s.extras: s.c.wait(2)
                x = s.extras.pop(0) if s.extras else None
            if x: s.atende(p, x); continue
            with s.c:
                if not s.fila: continue
                a = s.fila.pop(0); para = f'{s.dir_tmp()}/{a.id}.para'; s.atual[a.id] = para
                if os.path.exists(para): os.remove(para)
                a.m.update(sit='recortando', k=0, etapa='começando', msg=''); a.grava(); t0 = time.time()
            sai = f'{s.dir_tmp()}/{a.id}'
            try:
                rec = None
                if s.ia and a.m['ajustes']['fundo'] and not a.m['ajustes']['transparente']:
                    a.m.update(etapa='tirando o fundo', k=.01)
                    try: s.ia('fundo', img=f"{a.dir}/img/{a.fonte()}", sai=sai + '_fundo.png'); rec = sai + '_fundo.png'
                    except Exception as e: print('fundo', repr(e)[:300], file=sys.stderr)      # sem ela, o See-through separa como sempre
                a.ins, a.ins_av, gs = [], [], []
                if a.m['ajustes']['texto'] or any(g.get('tr') or any(q[2] for q in g['pts']) for g in a.m.get('marcas', [])):
                    def le_marcas(x): a.m.update(etapa=x, k=.01); s.uso = time.time()
                    try: a.ins, a.ins_av = a.instrucoes(s.ia, le_marcas)
                    except Exception as e: import traceback; traceback.print_exc(); a.ins_av = ['não consegui usar as marcas nesse recorte']
                    gs = [(t, m) for t, m in ((t, a.temp(m, f'g{i}')) for i, (_, t, m) in enumerate(a.ins) if t and m.any()) if t != 'eyes']
                p.stdin.write(json.dumps(dict(guias=gs, img=f"{a.dir}/img/{a.fonte()}", recorte=rec, saida=sai, para=para, **a.m['ajustes'])) + '\n'); p.stdin.flush()
                while True:
                    r = s.le(p); s.uso = time.time()
                    if 'k' in r: a.m.update(k=r['k'], etapa=r['etapa']); continue
                    if r.get('cancelado'): a.m.update(sit='pronta' if a.v else 'cancelada', msg='Recorte cancelado.'); break
                    if 'erro' in r: a.m.update(sit='pronta' if a.v else 'erro', msg='Deu erro no recorte: ' + r['erro'][:300]); break
                    if r.get('fim'):
                        n = s.entrega(a, sai)
                        a.m.update(sit='pronta', msg=f"{n} camadas em {time.time() - t0:.0f} s." + (' Aviso: ' + '; '.join(x for x in [r.get('aviso'), *dict.fromkeys(s.avisos)] if x) + '.' if r.get('aviso') or s.avisos else ''), gasto={k: r.get(k) for k in ('segundos', 'pico_gb', 'notas', 'semente')}); break
            except Exception as e:
                a.m.update(sit='pronta' if a.v else 'erro', msg=f'Deu erro no recorte: {e}'[:300])
                if p.poll() is None and isinstance(e, (OSError, RuntimeError, json.JSONDecodeError)): p.kill()
            with s.c: s.atual.pop(a.id, None); a.m.update(k=0, etapa=''); a.grava() if a.id in s.abas else None
            s.limpa_tmp(a)
            shutil.rmtree(sai, ignore_errors=True)
            if os.path.exists(sai + '_fundo.png'): os.remove(sai + '_fundo.png')
        if p: p.kill()
    def dir_tmp(s): d = s.raiz + '/../tmp'; os.makedirs(d, exist_ok=True); return d
    def entrega(s, a, sai):
        """Um modelo: entra na aba. Os dois: o atual fica na aba e o do artigo abre na aba ao lado, pra comparar."""
        ms = [m for m in MODELOS if os.path.isdir(f'{sai}/{m}')]; ns = []; ins, ins_av = list(getattr(a, 'ins', [])), list(getattr(a, 'ins_av', []))   # recebe() limpa as da primeira aba
        for k, m in enumerate(ms or ['']):
            b = a
            if k:
                b = s.abas.get(a.m.get('par')); f = a.fonte()
                if b is not None and not os.path.exists(f'{b.dir}/img/{f}'): shutil.copy(f'{a.dir}/img/{f}', f'{b.dir}/img/{f}')
                if b is None or b is a or b.id in s.atual or b in s.fila or b.m.get('tarefa'):
                    b = Aba(s.raiz); os.makedirs(b.dir + '/img', exist_ok=True); shutil.copy(f"{a.dir}/img/{a.fonte()}", f"{b.dir}/img/{a.fonte()}")
                    b.m.update(nome=limpa_nome(f"{a.m['nome']} ({MODELOS[m]})"), entrada=a.fonte(), tem_alfa=a.m.get('tem_alfa'), tam=a.m.get('tam'), criada=a.m['criada'] + 1e-3); a.m['par'] = b.id
                b.m['ajustes'] = dict(a.m['ajustes'], modelo=m); b.m['marcas'] = json.loads(json.dumps(a.m.get('marcas', []))); b.ins, b.ins_av = ins, []
            with b.t: ns.append(s.recebe(b, f'{sai}/{m}' if m else sai, a.fonte())); b.m['modelo'] = m
            if k: b.m.update(sit='pronta', msg=f'{ns[-1]} camadas do {MODELOS[m]}.'); b.grava(); s.abas[b.id] = b
        return ' + '.join(map(str, ns))
    def recebe(s, a, sai, fonte=None):
        j = json.load(open(sai + '/camadas.json', encoding='utf-8')); cs = []
        for c in j['camadas']:
            im = Image.open(f"{sai}/{c['arq']}"); cs.append(dict(id=secrets.token_hex(5), nome=limpa_nome(portugues(c['nome'])), ver=True, arq=a.guarda(im), x=c['x'], y=c['y'], w=im.width, h=im.height))
        aj = a.m['ajustes']; a.ped = dict(op='recortar', ajustes=aj); av = s.avisos = []
        a.nova('rascunho' if aj['rascunho'] else 'recortar', cs, W=j['W'], H=j['H'], original=a.guarda(Image.open(sai + '/original.png')), entrada=fonte or a.fonte())
        def diz(x): a.m.update(etapa=x, k=max(.9, a.m['k'] if a.m['k'] < 1 else .9))
        def etapa(nome, f):                                    # cada etapa vira uma versao; se uma falhar, o recorte continua valendo
            try: a.nova(nome, f([dict(c) for c in a.v['camadas']]))
            except Exception as e: print(nome, repr(e), file=sys.stderr); av.append(f'não consegui {nome}')
        if aj['rascunho']:                                     # so o que se ve, sem o que esta escondido
            t = a.topo(a.v['camadas']); r = []
            for i, c in enumerate(a.v['camadas']):
                x = a.cheia(c); x[t != i] = 0; q = a.camada(x, c['nome'], id=c['id'])
                if q: r.append(q)
            a.v['camadas'] = r; a.grava(); return len(r)
        if aj['completar']:
          try:                                                 # faz parte do recorte: nao vira passo separado no desfazer
              q = a.costura(a.olhos(a.cor_fiel([dict(c) for c in a.v['camadas']]))); a.v['camadas'] = q; a.grava()
          except Exception as e: print('íris', repr(e), file=sys.stderr); av.append('não consegui completar as íris')
        cs = a.v['camadas']
        if s.ia and aj['completar']: etapa('completar o cabelo', lambda cs: s.por_baixo(a, cs, diz, True)); cs = a.v['camadas']   # inteiro, antes de virar mecha
        if a.m['ajustes']['mechas'] > 1 and any(c['nome'].startswith('cabelo') for c in cs):   # segunda etapa: so depois do cabelo inteiro estar pronto
            a.m['etapa'] = 'separando as mechas'
            try: a.mechas([dict(c) for c in cs], {c['id'] for c in cs if c['nome'].startswith('cabelo')}, a.m['ajustes']['mechas'])
            except Exception as e: print('mechas', e, file=sys.stderr)
        if getattr(a, 'ins', None):                            # o que foi marcado ou escrito: o modelo ja foi guiado, falta dar o nome e repartir
            def marcas(cs): r, x = a.aplica(s.ia, cs, a.ins, diz); av.extend(x); return r
            etapa('aplicar as marcas', marcas)
        av.extend(getattr(a, 'ins_av', [])); a.ins, a.ins_av = [], []
        if s.ia:
            if aj['conferir']:
                def conf(cs): r, x = a.confere(s.ia, cs, diz); av.extend(x); return r
                n = len(a.m['vers']); etapa('conferir membros', conf)
            if aj['nomes']: diz('dando nome às camadas'); etapa('dar nomes', lambda cs: a.nomear(s.ia, cs))
            if aj['partes']: diz('separando o cabelo'); etapa('separar o cabelo em partes', lambda cs: a.partes(s.ia, cs, diz))
            if aj['completar']:
                etapa('completar por baixo', lambda cs: a.costura(s.por_baixo(a, cs, diz)))
                if any(nomes.base(c['nome']).startswith(a.COM_FORRO) for c in a.v['camadas']): etapa('fazer a parte de dentro do chapéu', lambda cs: a.forro(s.ia, cs, diz))
            s.limpa_tmp(a)
        return len(a.v['camadas'])
    CABELO = ('cabelo', 'franja', 'mecha', 'ahoge', 'drill', 'maria', 'trança', 'coque', 'argola')
    def por_baixo(s, a, cs, diz, cabelo=False):
        for j, c in enumerate(list(cs)):
            a.m['k'] = .9 + .1 * j / len(cs)
            if c['nome'].startswith(s.CABELO) != cabelo: continue
            if any(w in c['nome'] for w in ('íris', 'cílios', 'sobrancelha', 'olho', 'boca', 'nariz', 'orelha', 'pescoço', 'pedaço', 'sobra', 'enfeites')): continue
            if c['id'] in a.m.get('prontas', ()): continue
            if c['nome'].startswith('braço'):
                r = a.mao_escondida(s.ia, cs, c, diz)
                if r: cs = [r if x['id'] == c['id'] else x for x in cs]; continue
            if a.cortada(cs, c) < .3: continue                 # ja veio inteira
            if c['nome'].startswith(('chapéu ou enfeite', 'laço', 'gola')) and a.espalhada(c): continue      # estrelinhas soltas: a IA inventava um chapeu em volta
            diz(f"completando “{c['nome']}”"); r = a.completar(s.ia, cs, c); cs = [r if x['id'] == c['id'] else x for x in cs]
        return cs
    def recortar(s, a, aj):
        with s.c:
            if a.m.get('tarefa'): raise Falha('espere terminar: ' + a.m['tarefa'])
            if a.id in s.atual or a in s.fila: raise Falha('essa aba já está na fila')
            a.m.update(ajustes=ajusta(aj), sit='fila', k=0, etapa='', msg=''); a.grava(); s.fila.append(a); s.c.notify_all()
    def cancelar(s, a):
        with s.c:
            if a in s.fila: s.fila.remove(a); a.m.update(sit='pronta' if a.v else 'cancelada', msg='Saiu da fila.'); a.grava()
            elif a.id in s.atual: open(s.atual[a.id], 'w').close(); a.m['etapa'] = 'cancelando'
    def primeiro(s, a):
        with s.c:
            if a in s.fila: s.fila.remove(a); s.fila.insert(0, a)
    def fechar(s, a):
        s.cancelar(a); s.abas.pop(a.id, None)
        lixo = s.raiz + '/../fechadas'; os.makedirs(lixo, exist_ok=True)      # da pra trazer de volta
        for _ in range(100):
            if a.id not in s.atual: break
            time.sleep(.1)
        with a.t: shutil.move(a.dir, f'{lixo}/{a.id}')
    def reabrir(s):
        lixo = s.raiz + '/../fechadas'; l = sorted((os.path.join(lixo, x) for x in os.listdir(lixo)), key=lambda d: os.path.getmtime(d + '/aba.json')) if os.path.isdir(lixo) else []
        if not l: raise Falha('nenhuma aba fechada')
        i = os.path.basename(l[-1]); shutil.move(l[-1], f'{s.raiz}/{i}'); s.abas[i] = Aba(s.raiz, i); return s.abas[i]
    def estado(s):
        with s.c: f = [a.id for a in s.fila]; return dict(placa=s.placa, ia=bool(s.ia), fila=f, abas=[a.resumo() for a in sorted(s.abas.values(), key=lambda a: a.m['criada'])])
    # ---- entrada
    def de_psd(s, dados, nome):
        """PSD aberto com as camadas dele. Uma camada so com transparencia vira uma peca solta."""
        from psd_tools import PSDImage
        try: p = PSDImage.open(io.BytesIO(dados)); W, H = p.size
        except Exception: raise Falha('não consegui abrir esse PSD')
        if min(W, H) < 32 or W * H > 8192 * 8192: raise Falha('PSD pequeno ou grande demais')
        ls = []
        def desce(g, ver):
            for l in g:
                if l.is_group(): desce(l, ver and l.visible)
                elif len(ls) < 300: ls.append((l, ver and l.visible))
        desce(p, True); e = min(1, 2560 / max(W, H)); w, h = round(W * e), round(H * e); a = Aba(s.raiz)
        try:
            a.m['vers'] = [dict(W=w, H=h, original='', acao='abrir PSD', camadas=[])]; a.m['pos'] = 0; cs = []; base = None
            for l, ver in ls:
                try: im = l.composite(force=True) if l.has_mask() or l.has_effects() or l.kind != 'pixel' else l.topil()
                except Exception: im = l.topil()
                if im is None: continue
                x0, y0 = (l.bbox[0], l.bbox[1]) if im.size == (l.width, l.height) else (0, 0); t = Image.new('RGBA', (W, H)); im = im.convert('RGBA'); t.paste(im, (x0, y0)); al = np.array(t); al[..., 3] = (al[..., 3] * (l.opacity / 255.)).round().astype(np.uint8); t = Image.fromarray(al)
                if e < 1: t = t.resize((w, h), Image.LANCZOS)
                c = a.camada(np.array(t), l.name or 'camada', ver=ver)
                if not c: continue
                if l.clipping and base: c['presa'] = base
                else: base = c['id']
                cs.append(c)
            cs = cs[::-1]
            if not cs: raise Falha('esse PSD não tem camada com desenho')
            f = Image.new('RGBA', (w, h), 'white'); f.alpha_composite(a.monta([c for c in cs if c['ver']])); n = a.guarda(f.convert('RGB')); a.v.update(camadas=cs, original=n); a.m.update(nome=limpa_nome(os.path.splitext(nome)[0], 'psd'), entrada=n, tem_alfa=False, tam=[w, h], sit='pronta'); a.grava(); s.abas[a.id] = a; return a
        except Exception as x:
            shutil.rmtree(a.dir, ignore_errors=True); raise x if isinstance(x, Falha) else Falha('não consegui ler as camadas desse PSD')
    def imagem(s, dados, nome):
        if dados[:4] == b'8BPS': return s.de_psd(dados, nome)
        try: im = ImageOps.exif_transpose(Image.open(io.BytesIO(dados))); im.load()
        except Exception: raise Falha('não consegui abrir essa imagem')
        if min(im.size) < 32: raise Falha('imagem pequena demais')
        im = im.convert('RGBA' if 'A' in im.getbands() or 'transparency' in im.info else 'RGB'); a = Aba(s.raiz)
        alfa = im.mode == 'RGBA' and bool((np.array(im.getchannel('A')) < 128).mean() > .01)
        a.m.update(nome=limpa_nome(os.path.splitext(nome)[0], 'imagem'), entrada=a.guarda(im), tem_alfa=alfa, tam=list(im.size)); a.m['ajustes']['transparente'] = alfa; a.grava(); s.abas[a.id] = a; return a
    def projeto(s, dados):
        a = None
        try:
            with zipfile.ZipFile(io.BytesIO(dados)) as z:
                if sum(i.file_size for i in z.infolist()) > 1.5e9: raise Falha('projeto grande demais')
                j = json.loads(z.read('projeto.json')); a = Aba(s.raiz); bons = set()
                for n in z.namelist():
                    if re.fullmatch(r'img/[0-9a-f]{16}\.png', n):
                        b = z.read(n); Image.open(io.BytesIO(b)).verify(); open(f'{a.dir}/{n}', 'wb').write(b); bons.add(n[4:])
                num = lambda v, m=20000: max(-m, min(m, int(v))); vs = []
                for v in j['vers']:
                    if v['original'] not in bons: raise KeyError
                    cs = []
                    for c in v['camadas']:
                        if c['arq'] not in bons or not re.fullmatch(r'[0-9a-f]{10}', c['id']): raise KeyError
                        cs.append(dict(id=c['id'], nome=limpa_nome(c['nome']), ver=bool(c['ver']), arq=c['arq'], x=num(c['x']), y=num(c['y']), w=num(c['w']), h=num(c['h']), **(dict(presa=c['presa']) if re.fullmatch(r'[0-9a-f]{10}', str(c.get('presa', ''))) else {})))
                    vs.append(dict(W=num(v['W'], 8192), H=num(v['H'], 8192), original=v['original'], acao=str(v['acao'])[:80], camadas=cs, **(dict(entrada=v['entrada']) if v.get('entrada') in bons else {}), **(dict(desl=[num(x) for x in v['desl'][:4]]) if len(v.get('desl') or []) == 4 else {})))
                if j['entrada'] not in bons: raise KeyError
                a.m.update(nome=limpa_nome(j['nome'], 'projeto'), ajustes=ajusta(j['ajustes']), tem_alfa=bool(j['tem_alfa']), entrada=j['entrada'], vers=vs, pos=max(-1 if not vs else 0, min(len(vs) - 1, int(j['pos']))), sit='pronta' if vs else 'nova', marcas=marcas_boas(j.get('marcas', []))); a.grava(); s.abas[a.id] = a; return a
        except Exception as e:
            if a: shutil.rmtree(a.dir, ignore_errors=True)
            raise e if isinstance(e, Falha) else Falha('esse arquivo não é um projeto do Plasmia, ou está estragado')

def rotas(mg, quem):
    """quem(request) devolve o usuario logado ou None (pode ser assincrona)."""
    from starlette.concurrency import run_in_threadpool as fora
    r = APIRouter(prefix='/plasmia')
    async def entra(q, muda=False):
        if not await quem(q): raise HTTPException(401, 'entre de novo')
        if muda and q.headers.get('x-plasmia') != '1': raise HTTPException(403)
    def aba(i):
        if i not in mg.abas: raise HTTPException(404, 'essa aba foi fechada')
        return mg.abas[i]
    async def tenta(f, *a):
        mg.uso = time.time()
        try: return await fora(f, *a)
        except Falha as e: raise HTTPException(400, str(e))
        except (KeyError, TypeError, ValueError): raise HTTPException(400, 'pedido inválido')
    @r.get('/')
    async def pagina(q: Request):
        if not await quem(q): return HTMLResponse('<meta http-equiv="refresh" content="0;url=../">')
        return HTMLResponse(open(AQUI + '/editor.html', encoding='utf-8').read(), headers={'Cache-Control': 'no-store'})
    @r.get('/estado')
    async def estado(q: Request): await entra(q); return JSONResponse(mg.estado(), headers={'Cache-Control': 'no-store'})
    @r.get('/aba/{i}')
    async def le(q: Request, i: str): await entra(q); return JSONResponse(aba(i).tudo(), headers={'Cache-Control': 'no-store'})
    @r.get('/img/{i}/{n}')
    async def img(q: Request, i: str, n: str):
        await entra(q); p = f'{aba(i).dir}/img/{n}'
        if not re.fullmatch(r'[0-9a-f]{16}\.png', n) or not os.path.exists(p): raise HTTPException(404)
        return FileResponse(p, headers={'Cache-Control': 'private, max-age=604800, immutable'})
    @r.post('/enviar')
    async def enviar(q: Request, nome: str = 'imagem'):
        await entra(q, True); b = bytearray(); lim = LIMITE * (6 if nome.lower().endswith(('.plasmia', '.psd')) else 1)
        async for p in q.stream():
            b += p
            if len(b) > lim: raise HTTPException(413, 'arquivo grande demais')
        a = await (tenta(mg.projeto, bytes(b)) if nome.endswith('.plasmia') else tenta(mg.imagem, bytes(b), nome)); return a.tudo()
    @r.post('/reabrir')
    async def reabrir(q: Request): await entra(q, True); return (await tenta(mg.reabrir)).tudo()
    @r.post('/aba/{i}/{acao}')
    async def faz(q: Request, i: str, acao: str):
        await entra(q, True); a = aba(i); d = json.loads(await q.body() or b'{}'); aviso = ''
        if acao == 'editar': aviso = await tenta(a.op, d)
        elif acao == 'ia': await tenta(mg.tarefa, a, d)
        elif acao == 'recortar': await tenta(mg.recortar, a, d.get('ajustes'))
        elif acao == 'cancelar': await tenta(mg.cancelar, a)
        elif acao == 'primeiro': await tenta(mg.primeiro, a)
        elif acao == 'fechar': await tenta(mg.fechar, a); return {}
        else: raise HTTPException(404)
        return dict(a.tudo(), aviso=aviso)
    @r.get('/baixar/{i}/{tipo}')
    async def baixar(q: Request, i: str, tipo: str):
        await entra(q); a = aba(i); f = dict(psd=a.psd, zip=lambda: a.zip(False), plasmia=lambda: a.zip(True)).get(tipo)
        if not f or (tipo != 'plasmia' and not a.v): raise HTTPException(404, 'essa aba ainda não tem camadas')
        def gera():
            with a.t: return f()
        b = await tenta(gera); from urllib.parse import quote; from fastapi import Response
        return Response(b, media_type='application/octet-stream', headers={'Content-Disposition': "attachment; filename*=UTF-8''" + quote(f"{a.m['nome']}.{tipo}")})
    return r

def pagina(mg, senha=None, **k):
    """Sobe o Gradio (link e login) com o editor dentro. Devolve o Blocks."""
    import gradio as gr
    with gr.Blocks(title='Plasmia') as app:
        gr.HTML('<p style="font-size:18px">Abrindo o editor... <a href="plasmia/">clique aqui se ele não abrir</a></p>'); app.load(None, None, None, js="() => { location.replace(location.href.split(/[?#]/)[0].replace(/\\/?$/, '/') + 'plasmia/') }")
    try:                                                       # interromper uma celula do Colab nao pode derrubar o link
        import functools, types, gradio.tunneling as gt; gt.subprocess = types.SimpleNamespace(**{**vars(subprocess), 'Popen': functools.partial(subprocess.Popen, start_new_session=True)})
    except Exception as e: print('link', repr(e), file=sys.stderr)
    app.launch(auth=('plasmia', senha) if senha else None, prevent_thread_lock=True, inline=False, quiet=True, **k)
    async def quem(q): return 'local' if not senha else await app.app.get_current_user(q)
    n = len(app.app.router.routes); app.app.include_router(rotas(mg, quem)); R = app.app.router.routes; R[:] = R[n:] + R[:n]   # antes das rotas do Gradio
    return app
