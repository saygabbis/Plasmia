"""Ajudante do Plasmia: as IAs que nao sao o See-through (contorno, busca por nome, nomes, preenchimento).
Um pedido JSON por linha na entrada ({'fn': nome, ...}), respostas '@@{json}' na saida. Cada modelo so carrega quando e usado pela primeira vez."""
import json, os, re, sys, time, traceback
if __name__ == '__main__': sai = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8'); os.dup2(2, 1)
import cv2, numpy as np, torch
from PIL import Image
from scipy import ndimage as ni
E8 = np.ones((3, 3), bool); G = 'cuda'; M = {}
QWEN, LUZ = 'Qwen/Qwen-Image-Edit-2511', 'lightx2v/Qwen-Image-Edit-2511-Lightning'
SAM, DINO, KLEIN = 'facebook/sam2.1-hiera-large', 'IDEA-Research/grounding-dino-base', 'black-forest-labs/FLUX.2-klein-4B'
TAG = 'SmilingWolf/wd-eva02-large-tagger-v3'
def usa(nome, f):
    if nome not in M: t = time.time(); M[nome] = f(); print('carregou', nome, round(time.time() - t, 1), 's', file=sys.stderr)
    return M[nome]
def branco(im):
    if im.mode != 'RGBA': return im.convert('RGB')
    f = Image.new('RGBA', im.size, 'white'); f.alpha_composite(im); return f.convert('RGB')

# ---- tirar o fundo
def _fundo():
    """ToonOut (MIT): o BiRefNet (MIT) treinado de novo em personagem de anime. O codigo vem fixado numa versao conhecida."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from huggingface_hub import hf_hub_download
    m = get_class_from_dynamic_module('birefnet.BiRefNet', 'ZhengPeng7/BiRefNet', revision='ee8863f3d5a45cee9a24359528309b5b8b8ced06')(bb_pretrained=False)
    e = torch.load(hf_hub_download('joelseytre/toonout', 'birefnet_finetuned_toonout.pth', revision='cbf720eca394edcde66b861a8a8c20fbabe9c748'), map_location='cpu', weights_only=True); e = e.get('state_dict', e)
    m.load_state_dict({re.sub(r'^(module\.|_orig_mod\.)+', '', k): v for k, v in e.items()}); return m.float().to(G).eval()
def guia(I, a, r, eps=1e-3):
    """Filtro guiado: a borda da mascara pequena encosta no traco do desenho grande."""
    b = lambda x: cv2.boxFilter(x, -1, (2 * r + 1,) * 2); mi, ma = b(I), b(a); k = (b(I * a) - mi * ma) / (b(I * I) - mi * mi + eps); return np.clip(b(k) * I + b(ma - k * mi), 0, 1)
@torch.inference_mode()
def sem_fundo(im):
    im = branco(im); W, H = im.size; x = torch.from_numpy(np.array(im.resize((1024, 1024), Image.LANCZOS))).permute(2, 0, 1)[None].float().to(G) / 255
    x = (x - torch.tensor([.485, .456, .406], device=G)[:, None, None]) / torch.tensor([.229, .224, .225], device=G)[:, None, None]; a = usa('fundo', _fundo)(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
    a = np.clip(cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1); r = max(2, round(max(W, H) / 700)); g = guia(np.array(im.convert('L')).astype(np.float32) / 255, a, r); f = ni.binary_dilation((a > .04) & (a < .96), E8, r); a = np.where(f, g, a); return np.clip((a - .08) / .84, 0, 1)

# ---- contorno a partir de pontos, caixa ou rabisco
def _sam():
    from transformers import Sam2Model, Sam2Processor
    return Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM, dtype=torch.float32).to(G).eval()
@torch.inference_mode()
def _sam_roda(im, pts=None, labs=None, caixa=None):
    pr, m = usa('sam2', _sam); k = {}
    if pts: k.update(input_points=[[[list(map(float, p)) for p in pts]]], input_labels=[[list(map(int, labs))]])
    if caixa is not None: k['input_boxes'] = [[list(map(float, caixa))]]
    i = pr(images=im, return_tensors='pt', **k).to(G); um = (len(pts or []) == 1 and caixa is None); o = m(**i, multimask_output=um)
    ms = pr.post_process_masks(o.pred_masks.float().cpu(), i['original_sizes'].cpu(), binarize=False)[0][0].numpy(); nt = o.iou_scores[0, 0].float().cpu().numpy(); return ms, nt
def _cola(S, m, faixa):
    """Encosta a borda da mascara no traco do desenho, mexendo so numa faixa fina."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * faixa + 1,) * 2); u = m.astype(np.uint8)
    if u.sum() < 60: return m
    f, d = cv2.erode(u, k), cv2.dilate(u, k); g = np.full(u.shape, cv2.GC_BGD, np.uint8); g[d > 0] = cv2.GC_PR_BGD; g[u > 0] = cv2.GC_PR_FGD; g[f > 0] = cv2.GC_FGD
    if not (g == cv2.GC_FGD).any(): return m
    ys, xs = np.nonzero(d); p = 3 * faixa; b = (max(0, ys.min() - p), ys.max() + p, max(0, xs.min() - p), xs.max() + p); c = np.s_[b[0]:b[1], b[2]:b[3]]; q = g[c].copy()
    if not (q == cv2.GC_BGD).any(): return m
    try: cv2.grabCut(cv2.cvtColor(S[c], cv2.COLOR_RGB2BGR), q, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error: return m
    r = np.zeros_like(m); r[c] = np.isin(q, (cv2.GC_FGD, cv2.GC_PR_FGD)); r = ni.binary_opening(ni.binary_closing(r, E8, 1), E8, 1) & (d > 0) | (f > 0)
    return r if .6 < r.sum() / max(1, m.sum()) < 1.6 else m
def contorno(im, pts=None, labs=None, caixa=None, fg=None):
    """Mascara do objeto marcado. Duas passadas: imagem inteira, depois de perto. Pontos em pixels; rotulo 1 = e isso, 0 = nao e."""
    im = branco(im); S = np.array(im); W, H = im.size
    ms, nt = _sam_roda(im, pts, labs, caixa); L = ms[int(nt.argmax())]
    if caixa is None and pts:                                    # escolhe a menor resposta boa: um ponto numa flor quer a flor, nao a pessoa
        boas = [i for i in range(len(ms)) if nt[i] > nt.max() - .12]; L = ms[min(boas, key=lambda i: (ms[i] > 0).sum())]
    m = L > 0
    if not m.any(): return m
    ys, xs = np.nonzero(m); lado = max(np.ptp(ys), np.ptp(xs), 48); p = int(lado * .25)
    b = [max(0, xs.min() - p), max(0, ys.min() - p), min(W, xs.max() + p + 1), min(H, ys.max() + p + 1)]
    if (b[2] - b[0]) * (b[3] - b[1]) < .55 * W * H:
        c = im.crop(b); pp = [(x - b[0], y - b[1]) for x, y in pts or []]; dentro = [i for i, (x, y) in enumerate(pp) if 0 <= x < c.width and 0 <= y < c.height]
        m2, n2 = _sam_roda(c, [pp[i] for i in dentro], [labs[i] for i in dentro], [xs.min() - b[0], ys.min() - b[1], xs.max() - b[0], ys.max() - b[1]]); q = m2[int(n2.argmax())] > 0; z = m[b[1]:b[3], b[0]:b[2]]
        if (q & z).sum() / max(1, (q | z).sum()) > .6: m = np.zeros_like(m); m[b[1]:b[3], b[0]:b[2]] = q
    m = _cola(S, m, max(3, round(max(W, H) / 400)))
    if fg is not None: m &= fg
    lab, n = ni.label(m, E8)                                     # so os pedacos que tem ponto, ou os grandes
    if n > 1: a = np.bincount(lab.ravel()); a[0] = 0; tem = {int(lab[min(H - 1, int(y)), min(W - 1, int(x))]) for (x, y), l in zip(pts or [], labs or []) if l}; m = np.isin(lab, [i for i in range(1, n + 1) if a[i] > .08 * a.max() or i in tem])
    return ni.binary_fill_holes(m) if m.sum() < .02 * W * H else m

# ---- procurar pelo nome
PT = dict(asa='wing', asas='wing', flor='flower', flores='flower', laço='ribbon bow', laços='ribbon bow', laco='ribbon bow', fone='headphones', fones='headphones', chapéu='hat', chapeu='hat', boina='beret', coroa='crown', tiara='tiara', brinco='earring', brincos='earring', óculos='glasses', oculos='glasses', colar='necklace',
    gravata='necktie', cachecol='scarf', gola='collar', capa='cape', luva='glove', luvas='glove', mão='hand', mao='hand', mãos='hand', braço='arm', braco='arm', braços='arm', perna='leg', pernas='leg', pé='foot', pe='foot', pés='foot', bota='boot', botas='boot', sapato='shoe', sapatos='shoe', meia='sock', meias='stockings', saia='skirt',
    vestido='dress', camisa='shirt', casaco='jacket', manga='sleeve', mangas='sleeve', cinto='belt', bolso='pocket', botão='button', bolsa='bag', mochila='backpack', espada='sword', arma='weapon', microfone='microphone', rabo='tail', cauda='tail', orelha='ear', orelhas='ear', chifre='horn', chifres='horn', olho='eye', olhos='eye',
    boca='mouth', nariz='nose', cabelo='hair', franja='hair bangs', ahoge='ahoge, single strand of hair sticking up', drill='drill hair curl', drills='drill hair curl', trança='braid', estrela='star', coração='heart', borboleta='butterfly', pena='feather', guarda='umbrella', fita='ribbon', presilha='hair clip', enfeite='hair ornament', máscara='mask', pulseira='bracelet', anel='ring', véu='veil', halo='halo')
PT.update({'rosto': 'face', 'pescoço': 'neck', 'cabelo de trás': 'back hair', 'cabelo da frente': 'front hair bangs', 'saia do vestido': 'dress skirt', 'saia de pregas': 'pleated skirt', 'jaqueta': 'jacket', 'calça': 'pants', 'short': 'shorts', 'camiseta': 't-shirt', 'top': 'crop top', 'braço com manga solta': 'forearm with detached sleeve', 'braço com manga larga': 'arm with wide sleeve', 'braço com manga': 'arm with long sleeve', 'braço com luva': 'arm with glove'})
def ingles(t):
    """Traduz com o proprio leitor de texto do FLUX quando a palavra nao esta na lista."""
    k = ' '.join(t.lower().split())
    if k in PT: return PT[k]
    w = [PT[x] for x in k.split() if x in PT]
    try:
        r = conversa(f'Translate this image description from Brazilian Portuguese to short plain English. Keep it as short as the original. Reply with the translation only.\n\n{t}', 120); return r or ' '.join(w) or t
    except Exception as e: print('traducao', e, file=sys.stderr); return ' '.join(w) or t
CORES = {'azul': 'blue', 'azuis': 'blue', 'vermelh': 'red', 'verde': 'green', 'amarel': 'yellow', 'branc': 'white', 'pret': 'black', 'rosa': 'pink', 'rox': 'purple', 'lilás': 'lilac', 'laranja': 'orange', 'marrom': 'brown', 'cinza': 'gray', 'dourad': 'golden', 'pratead': 'silver', 'loir': 'blonde', 'ciano': 'cyan', 'bege': 'beige', 'ruiv': 'ginger', 'castanh': 'brown'}
def cores(t): return list(dict.fromkeys(en for w in re.findall(r'\w+', t.lower()) for pt, en in CORES.items() if w.startswith(pt)))
def _dino():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    return AutoProcessor.from_pretrained(DINO), AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(G).eval()
def _sam3():
    from transformers import Sam3Model, Sam3Processor
    n = 'facebook/sam3'; return Sam3Processor.from_pretrained(n), Sam3Model.from_pretrained(n).to(G).eval()
def tem_sam3():
    if 'tem3' not in M:
        try: usa('sam3', _sam3); M['tem3'] = True
        except Exception as e: print('sem SAM 3:', str(e)[:200], file=sys.stderr); M['tem3'] = False
    return M['tem3']
@torch.inference_mode()
def acha(im, texto, corte=.3):
    """[(nota, mascara)] do que combina com o texto em ingles."""
    im = branco(im); W, H = im.size
    if tem_sam3():
        pr, m = M['sam3']; i = pr(images=im, text=texto, return_tensors='pt').to(G); r = pr.post_process_instance_segmentation(m(**i), threshold=max(.35, corte), mask_threshold=.5, target_sizes=[(H, W)])[0]
        S = np.array(im); return sorted(((float(n), _cola(S, k.cpu().numpy() > 0, 3)) for n, k in zip(r['scores'], r['masks'])), key=lambda x: -x[0])
    pr, m = usa('dino', _dino); i = pr(images=im, text=texto.lower().rstrip('.') + '.', return_tensors='pt').to(G)
    r = pr.post_process_grounded_object_detection(m(**i), i['input_ids'], threshold=corte, text_threshold=.2, target_sizes=[(H, W)])[0]; cx = []
    for n, b in sorted(zip(r['scores'].tolist(), r['boxes'].tolist()), reverse=True):
        a = (b[2] - b[0]) * (b[3] - b[1])
        if a > .8 * W * H: continue
        if all(_iou(b, c) < .6 for _, c in cx): cx.append((n, b))
    cx = [(n, b) for n, b in cx if sum(_dentro(c, b) > .9 for _, c in cx if c is not b) < 2 or n > .6]          # caixa que so junta outras
    r = [(n, contorno(im, caixa=b)) for n, b in cx[:12]]; S = np.array(im).astype(int); fig = (np.abs(S - np.median(np.concatenate([S[0], S[-1], S[:, 0], S[:, -1]]), 0)).max(2) > 18).sum()
    teto = .75 if GRANDE & set(texto.lower().split()) else .3; return [(n, m) for n, m in r if m.sum() < teto * fig]       # peca pequena nunca e quase o desenho todo
GRANDE = set('hair body person girl boy dress coat jacket cape cloak skirt robe kimono wing wings tail background clothes legs pants uniform'.split())
def _dentro(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)
def _iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

# ---- nomes
def _tag():
    import csv, timm
    from huggingface_hub import hf_hub_download
    m = timm.create_model('hf-hub:' + TAG, pretrained=True).to(G).eval(); return m, [l['name'].replace('_', ' ') for l in csv.DictReader(open(hf_hub_download(TAG, 'selected_tags.csv'), encoding='utf-8'))]
@torch.inference_mode()
def etiquetas(im, corte=.15):
    im = branco(im); n = max(im.size); f = Image.new('RGB', (n, n), 'white'); f.paste(im, ((n - im.width) // 2, (n - im.height) // 2)); m, nomes = usa('tag', _tag)
    x = torch.from_numpy(np.array(f.resize((448, 448), Image.BICUBIC))[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(G) / 127.5 - 1; p = m(x).sigmoid()[0].float().cpu().numpy()
    return {nomes[i]: round(float(p[i]), 3) for i in np.argsort(-p) if p[i] > corte}

# ---- preencher
def _klein():
    from diffusers import Flux2KleinPipeline
    p = Flux2KleinPipeline.from_pretrained(KLEIN, torch_dtype=torch.bfloat16).to(G); p.set_progress_bar_config(disable=True); return p
class Vaivem:
    """Placa sem espaco pro modelo inteiro: a copia de verdade fica parada na memoria comum e so a ida pra placa custa tempo. A volta e largar a copia da placa.
    (O enable_model_cpu_offload copia tudo de volta a cada etapa e levava minutos no Colab.)"""
    def __init__(s, m, sozinho=False):
        s.m = m; s.la = False; s.casa = []
        for t in [*m.parameters(), *m.buffers()]:
            c = t.data.to('cpu')
            try: c = c.pin_memory()
            except RuntimeError: pass                          # sem memoria presa vai igual, so mais devagar
            t.data = c; s.casa.append((t, c))
        m.register_forward_pre_hook(lambda *_: s.traz())
        if sozinho: m.register_forward_hook(lambda *_: s.larga())
    def traz(s):
        if s.la: return
        s.la = True
        with torch.inference_mode(False), torch.no_grad():
            for t, c in s.casa: t.data = c.to(G, non_blocking=True)
        torch.cuda.synchronize()
    def larga(s):
        if not s.la: return
        s.la = False
        for t, c in s.casa: t.data = c
        torch.cuda.empty_cache()
def vaivem(p):
    vs = [Vaivem(p.text_encoder, True), Vaivem(p.transformer)]; p.vae.to(G); C = type(p)
    def chama(s, *a, **k):
        try: return C.__call__(s, *a, **k)
        finally: [v.larga() for v in vs]
    p.__class__ = type(C.__name__, (C,), dict(__call__=torch.no_grad()(chama), _execution_device=property(lambda s: torch.device(G)))); return p
def _qwen():
    from diffusers import QwenImageEditPlusPipeline
    p = QwenImageEditPlusPipeline.from_pretrained(QWEN, torch_dtype=torch.bfloat16, local_files_only=True); p.load_lora_weights(LUZ, weight_name='Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors', local_files_only=True); p.fuse_lora(); p.unload_lora_weights(); p.set_progress_bar_config(disable=True)
    p.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)           # metade da memoria
    if torch.cuda.mem_get_info()[0] > 70 * 2**30: p.to(G)      # precisa sobrar lugar pro motor recortar ao mesmo tempo
    else: vaivem(p)
    return p
def pintor(qual):
    """Qwen desenha melhor; o klein e a reserva rapida (e enquanto o Qwen ainda esta baixando)."""
    if qual != 'rapido' and time.time() - M.get('sem_qwen', 0) > 120:
        try: return usa('qwen', _qwen), dict(true_cfg_scale=1.)
        except Exception as e:
            print('sem Qwen agora:', repr(e)[:300], file=sys.stderr); torch.cuda.empty_cache()
            M['sem_qwen'] = time.time()
    return usa('klein', _klein), dict(guidance_scale=1.)
@torch.inference_mode()
def conversa(t, n=200):
    p = usa('klein', _klein); tk = p.tokenizer; s = tk.apply_chat_template([dict(role='user', content=t)], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    i = tk(s, return_tensors='pt').to(G); o = p.text_encoder.generate(**i, max_new_tokens=n, do_sample=False); r = tk.decode(o[0, i['input_ids'].shape[1]:], skip_special_tokens=True); return r.split('</think>')[-1].strip().strip('"')
def janela(m, W, H, folga=.35, minimo=512):
    ys, xs = np.nonzero(m); w, h = np.ptp(xs) + 1, np.ptp(ys) + 1; cx, cy = xs.min() + w / 2, ys.min() + h / 2; L = max(w, h) * (1 + 2 * folga); L = max(L, minimo); w, h = min(W, max(L, w * 1.2)), min(H, max(L, h * 1.2))
    x, y = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h)); return x, y, int(x + w), int(y + h)
CINZA = (128, 128, 128)
def _lab(x): return cv2.cvtColor((np.clip(x, 0, 255) / 255).astype(np.float32), cv2.COLOR_RGB2LAB)
def _cores(q, certo):
    ys, xs = np.nonzero(certo)
    if len(ys) < 50: return None
    g = max(5, round(max(np.ptp(ys), np.ptp(xs)) / 45)) | 1; q = cv2.morphologyEx(np.where(certo[..., None], q, 0).astype(np.float32), cv2.MORPH_CLOSE, np.ones((g, g), np.uint8))   # apaga o traco escuro
    p = _lab(q)[certo]                                         # so as cores que ocupam area; as do traco nao contam, senao cabelo escuro passa por pele
    if len(p) < 50: return None
    b, i, n = np.unique(np.round(p / 8).astype(int), axis=0, return_inverse=True, return_counts=True); v = (n > max(3, .006 * len(p)))[i.ravel()]
    return (p[v], ys[v], xs[v]) if v.sum() > 20 else None
def paleta(q, certo):
    from scipy.spatial import cKDTree
    c = _cores(q, certo); return cKDTree(c[0][:: max(1, len(c[0]) // 4000)]) if c else None
def alheio(q, certo, o, z, d=20):
    """Onde a cor nova nao combina com o trecho da peca em que ela encosta (o punho escuro nao libera cabelo escuro no ombro)."""
    from scipy.spatial import cKDTree
    c = _cores(q, certo); e = np.zeros_like(z)
    if not c or not z.any(): return e
    p, ys, xs = c; t = d / (.18 * max(np.ptp(ys), np.ptp(xs)) + 1); k = max(1, len(p) // 20000); arv = cKDTree(np.c_[p, ys * t, xs * t][::k])
    iy, ix = ni.distance_transform_edt(~certo, return_distances=False, return_indices=True); l = _lab(cv2.GaussianBlur(np.clip(o, 0, 255).astype(np.float32), (0, 0), 1.2))[z]
    e[z] = arv.query(np.c_[l, iy[z] * t, ix[z] * t], distance_upper_bound=d)[0] > d; return e
def estranha(o, pal, fundo=None, d=18):
    e = pal.query(_lab(cv2.GaussianBlur(np.clip(o, 0, 255).astype(np.float32), (0, 0), 1.2)))[0] > d
    if fundo is not None: e &= np.sqrt(((o - fundo) ** 2).sum(2)) > 110
    return e
@torch.inference_mode()
def pinta(S, m, texto, ref=None, semente=0, passos=None, janela_de=None, buraco=True, certo=None, qual='', fundo=None):
    """RGB com a area m redesenhada; fora dela nada muda. buraco = pinta m de cinza e a IA desenha ali (sem ele, ela edita o que ja existe).
    ref = desenho inteiro do mesmo tamanho: a IA ve o mesmo pedaco dele. certo = onde a cor e de confianca, pra acertar o tom."""
    H, W = m.shape; b = janela(m if janela_de is None else janela_de | m, W, H, .1 if janela_de is not None else .35); k = np.s_[b[1]:b[3], b[0]:b[2]]; q = S[k].astype(np.float32); z = m[k]; x = S[k].copy()
    if buraco: x[z] = CINZA
    c = Image.fromarray(x); e = (1024 * 1024 / (c.width * c.height)) ** .5; w, h = (max(256, round(v * e / 16) * 16) for v in c.size); im = [c.resize((w, h), Image.LANCZOS)]
    if ref is not None: r = branco(ref).crop(b); r.thumbnail((768, 768)); im.append(r)
    P, a = pintor(qual); pal = paleta(q, certo[k]) if certo is not None and buraco else None
    ok = ~ni.binary_dilation(z, E8, 4) & (certo[k] if certo is not None else True); melhor = None
    for t in range(3):
        o = P(image=im, prompt=texto, height=h, width=w, num_inference_steps=passos or 4, **a, generator=torch.Generator(G).manual_seed(semente + 101 * t)).images[0]
        o = np.array(o.convert('RGB').resize(c.size, Image.LANCZOS)).astype(np.float32)
        if ok.sum() > 200: o += np.clip(np.median((q - o)[ok], 0), -40, 40)
        fora = float(np.abs(q - o)[ok].mean()) if ok.any() else 0; sobra = float((np.abs(o - 128).max(2) < 14)[z].mean()) if buraco and z.any() else 0   # mexeu no resto / deixou o buraco cinza
        alheia = float(estranha(o, pal, fundo)[z].mean()) if pal is not None and z.any() else 0                          # cor que nao e da peca
        nota = fora / 40 + 2 * sobra + 1.5 * alheia
        if melhor is None or nota < melhor[0]: melhor = (nota, o)
        if sobra < .25 and fora < 22 and alheia < .2: break
    o = melhor[1]; f = np.clip(1 - ni.distance_transform_edt(~z) / 3, 0, 1)[..., None]; r = S.copy(); r[k] = np.clip(q * (1 - f) + o * f, 0, 255).astype(np.uint8); return r

FUNDOS = dict(green=(0, 200, 70), magenta=(230, 0, 200), blue=(20, 60, 255), white=(255, 255, 255), gray=(128, 128, 128))
def fundo_de(im, evita=''):
    """Cor lisa mais longe das cores da peca (e das cores pedidas no texto)."""
    e = evita.lower(); fora = {n for n, w in (('green', 'green|teal|mint|cyan'), ('magenta', 'pink|magenta|purple|violet|red'), ('blue', 'blue|cyan|teal|navy|purple')) if re.search(w, e)}
    p = im[im[..., 3] > 128][:, :3].astype(np.float32); p = p[:: max(1, len(p) // 4000)]
    return max([n for n in ('green', 'magenta', 'blue') if n not in fora] or ['green'], key=lambda n: np.percentile(np.abs(p - FUNDOS[n]).sum(1), 3) if len(p) else 0)
def recorta_fundo(o, cor):
    """Transparencia a partir do fundo liso + tira o reflexo do fundo na borda."""
    d = np.sqrt(((o.astype(np.float32) - cor) ** 2).sum(2)); a = np.clip((d - 45) / 75, 0, 1); firme = a > .98
    if firme.any(): iy, ix = ni.distance_transform_edt(~firme, return_distances=False, return_indices=True); o = np.where((a < .98)[..., None], o[iy, ix], o)
    return o, a
# como pedir cada parte sem a IA desenhar as vizinhas junto
ESCONDIDO = {'face': 'bare head skin (bald, no hair, no ears, no eyes)', 'neck': 'bare neck skin (only skin, no clothes)', 'leg': 'bare legs (only the legs, no clothes)', 'foot': 'bare feet (only the feet)', 'back hair': 'back hair (long hair seen from behind, no face)'}
def completa(im, area, nome='', semente=0, passos=None, qual='', livre=False):
    """im = camada RGBA do tamanho da tela; area = onde ela pode crescer. Devolve a camada completada; o que ja existia nao muda."""
    solido = im[..., 3] > 250; area = area & ~solido
    if area.sum() < 30: return im
    n = fundo_de(im); cor = np.array(FUNDOS[n], np.float32); a = im[..., 3:] / 255.; S = (im[..., :3] * a + cor * (1 - a)).astype(np.uint8); z = ni.binary_dilation(area, E8, 2) & ~solido; p = nome or 'piece'; p = ESCONDIDO.get(p, p)
    t = f"Replace the gray area by drawing the missing part of the {p}, continuing its shapes, folds, line art, colors and shading. Show only the {p}, whole, on a plain flat {n} background. Do not add anything else. Keep everything else identical."
    o = pinta(S, z, t, None, semente, passos, janela_de=solido, certo=solido, qual=qual, fundo=cor); c, k = recorta_fundo(o, cor); r = im.copy(); f = z[..., None]
    if solido.sum() > 50 and not livre:                                        # o que veio com cor que a peca nao tem sai fora
        ys, xs = np.nonzero(z); nova = z & (k > .5); e = alheio(im[..., :3].astype(np.float32), solido, c.astype(np.float32), z); g = max(2, round(max(np.ptp(ys), np.ptp(xs)) / 160)); e = ni.binary_opening(ni.binary_closing(e & z, E8, g), E8, g) & z
        if (e & nova).sum() > .45 * max(1, nova.sum()): return im            # quase tudo inventado: melhor deixar como o recorte deu
        k = np.where(ni.binary_dilation(e, E8, g) & z, 0, k)   # linha fina fica, mancha sai
    r[..., :3] = np.where(f, c, im[..., :3]); r[..., 3] = np.where(z, np.maximum(im[..., 3], k * 255), im[..., 3])
    t = r[..., 3] > 40; ys, xs = np.nonzero(solido); g = max(2, round(max(np.ptp(ys), np.ptp(xs)) / 70)) if len(ys) else 2   # preso so por um fiapo tambem e sobra
    nu = ni.binary_opening(t, E8, g) | solido; lab, q = ni.label(nu, E8); firme = np.isin(lab, np.unique(lab[solido])) & nu; r[z & t & ~ni.binary_dilation(firme, E8, g + 1)] = 0
    lab, q = ni.label(r[..., 3] > 40, E8)                                              # joga fora sobra que nao encosta na peca
    if q > 1: bom = np.unique(lab[solido]); fora = ~np.isin(lab, bom) & z; r[fora] = 0
    return r

# ---- pedidos
def _abre(p): return Image.open(p).convert('RGBA')
def _mask(m, p): Image.fromarray((m * 255).astype(np.uint8)).save(p); return p
def f_contorno(d): return dict(m=_mask(contorno(Image.open(d['img']), d.get('pts'), d.get('labs'), d.get('caixa')), d['sai']))
def f_acha(d):
    en = ingles(d['texto']); r = acha(Image.open(d['img']), en, d.get('corte', .3)); return dict(en=en, sam3=M.get('tem3', False), r=[dict(nota=round(n, 2), m=_mask(m, f"{d['sai']}{i}.png")) for i, (n, m) in enumerate(r)])
def f_fundo(d):
    from PIL import ImageOps
    im = branco(ImageOps.exif_transpose(Image.open(d['img']))); a = sem_fundo(im); im.putalpha(Image.fromarray((a * 255).round().astype(np.uint8))); im.save(d['sai'], compress_level=1); return dict(parte=round(float((a > .5).mean()), 4))
def f_encosta(d):
    """Forma desenhada por alto -> encosta nas linhas do desenho. O miolo e o lado de fora mandam; a faixa da beira e da imagem."""
    S = np.array(branco(Image.open(d['img']))); m = np.array(Image.open(d['area']).convert('L')) > 127
    if d.get('so'): so = np.array(Image.open(d['so']).convert('L')) > 127; m &= so
    if m.sum() < 60: return dict(m=_mask(m, d['sai']))
    r = _cola(S, m, max(2, min(24, int(ni.distance_transform_edt(m).max() * .45)))); return dict(m=_mask(r & so if d.get('so') else r, d['sai']))
def f_entende(d):
    """Pedido escrito que as palavras nao resolveram: o leitor de texto do FLUX escolhe a acao."""
    t = conversa('You control an editor of anime character layers. The user (Brazilian Portuguese) wrote a request. Selected layers: ' + (', '.join(d.get('camadas', [])) or 'none') + '. The user ' + ('drew' if d.get('area') else 'did not draw') + ' an area on the canvas.\nReply with ONLY a JSON list. Each item is one of: {"acao":"separar","partes":["..."]} split a layer into named parts; {"acao":"lados"} split left and right; {"acao":"faltou","parte":"..."} create a missing part; {"acao":"tirar"} remove what is in excess; {"acao":"completar","texto":"..."} draw the hidden or missing area of the layer; {"acao":"refazer","texto":"..."} redraw the layer as described. Keep every name and text in Portuguese. Use [] if it is not an edit.\n\nRequest: ' + d['texto'], 260)
    try: j = json.loads(t[t.index('['):t.rindex(']') + 1])
    except ValueError: j = []
    ok = []
    for a in j if isinstance(j, list) else []:
        if isinstance(a, dict) and a.get('acao') in ('separar', 'lados', 'faltou', 'tirar', 'completar', 'refazer'): ok.append({k: ([str(x)[:60] for x in v[:12]] if isinstance(v, list) else str(v)[:300]) for k, v in a.items() if k in ('acao', 'partes', 'parte', 'texto')})
    return dict(r=[a for a in ok if (a['acao'] != 'separar' or isinstance(a.get('partes'), list) and a['partes']) and (a['acao'] != 'faltou' or a.get('parte'))][:6])
def f_etiquetas(d): return dict(t=etiquetas(Image.open(d['img'])))
def f_completa(d):
    im = np.array(_abre(d['camada'])); ar = np.array(Image.open(d['area']).convert('L')) > 127
    Image.fromarray(completa(im, ar, d.get('en') or (ingles(d['nome']) if d.get('nome') else ''), d.get('semente', 0), d.get('passos'), d.get('qual', ''), d.get('livre', False))).save(d['sai'], compress_level=1); return {}
def f_refaz(d):
    """Redesenha a camada (ou so a area) seguindo a critica escrita."""
    im = np.array(_abre(d['camada'])); m = np.array(Image.open(d['area']).convert('L')) > 127; cs = cores(d['texto']); en = f'"{d["texto"]}" (instruction in Brazilian Portuguese)' + (f', using these colors: {", ".join(cs)}' if cs else ''); print('refazer:', en, file=sys.stderr, flush=True); n = fundo_de(im, ' '.join(cs)); cor = np.array(FUNDOS[n], np.float32); a = im[..., 3:] / 255.; S = (im[..., :3] * a + cor * (1 - a)).astype(np.uint8)
    p = ingles(d['nome']); t = f"Edit this {p}: {en}. Same position, size, silhouette and drawing style. Keep the line art, folds and cel shading visible, even on a very dark or plain color. Show only the {p}, on a plain flat {n} background."; solido = im[..., 3] > 250
    o = pinta(S, m, t, None, d.get('semente', 0), d.get('passos'), janela_de=solido, buraco=False, certo=solido); c, k = recorta_fundo(o, cor); r = im.copy(); r[m] = np.concatenate([c, (k * 255)[..., None]], 2)[m].astype(np.uint8); Image.fromarray(r).save(d['sai'], compress_level=1); return {}
def f_pinta(d):
    S = np.array(branco(Image.open(d['img']))); m = np.array(Image.open(d['area']).convert('L')) > 127
    Image.fromarray(pinta(S, m, 'Replace the gray area by continuing this anime illustration. ' + (ingles(d['texto']) if d.get('texto') else d['en']) + ' Keep everything else identical.', None, d.get('semente', 0), d.get('passos'), qual='rapido')).save(d['sai'], compress_level=1); return {}   # o klein nao desloca o desenho; o Qwen desloca e a emenda aparece
if __name__ == '__main__':
    fala = lambda **k: sai.write('@@' + json.dumps(k, ensure_ascii=False) + '\n'); fala(pronto=True)
    for l in sys.stdin:
        try: d = json.loads(l); t = time.time(); r = globals()['f_' + d['fn']](d); fala(fim=True, s=round(time.time() - t, 1), **r)
        except Exception as x: traceback.print_exc(); torch.cuda.empty_cache(); fala(erro=f'{type(x).__name__}: {x}'[:300])
