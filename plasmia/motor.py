"""Motor do Plasmia: modelos do See-through sempre carregados. Um pedido JSON por linha na entrada, respostas '@@{json}' na saida."""
import gc, json, os, os.path as osp, shutil, sys, time, traceback
sai = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8'); os.dup2(2, 1)       # so as respostas vao pra saida
AQUI = osp.dirname(osp.abspath(__file__)); B = os.environ.get('PLASMIA', '/content/see-through'); REPO = B + '/repo'
os.chdir(REPO); sys.path[:0] = [AQUI, REPO + '/common', REPO]
import numpy as np, torch
from PIL import Image, ImageOps
from utils import inference_utils as iu
from utils.torch_utils import seed_everything
import arruma, guia
LD, LD1, MG = 'layerdifforg/seethroughv0.0.2_layerdiff3d', 'layerdifforg/seethroughv0.0.1_layerdiff3d', '24yearsold/seethroughv0.0.1_marigold'
fala = lambda **k: sai.write('@@' + json.dumps(k, ensure_ascii=False) + '\n')
esr = None

class Cancelado(Exception): pass
class Etapa:
    """Conta as passadas da rede: da o andamento real e deixa cancelar no meio."""
    para = None; n = 0; tot = 1; de = 0.; ate = 1.; nome = ''
    @classmethod
    def vai(c, nome, de, ate, tot): c.nome, c.de, c.ate, c.tot, c.n = nome, de, ate, max(1, tot), 0; c.olha(); fala(k=round(de, 3), etapa=nome)
    @classmethod
    def olha(c):
        if c.para and osp.exists(c.para): raise Cancelado()
    @classmethod
    def passo(c, *_):
        c.olha(); c.n += 1; fala(k=round(c.de + (c.ate - c.de) * min(1, c.n / c.tot), 3), etapa=c.nome)
def vigia(cls):
    orig = cls.__call__
    def chama(self, *a, **k):
        if not getattr(self, '_vigiado', False): self.unet.register_forward_pre_hook(Etapa.passo); self._vigiado = True
        return orig(self, *a, **k)
    cls.__call__ = chama
guia.liga(iu.KDiffusionStableDiffusionXLPipeline, iu); vigia(iu.KDiffusionStableDiffusionXLPipeline); vigia(iu.MarigoldDepthPipeline)

def ampliar(im, lado=2400):
    """Real-ESRGAN x4plus anime 6B, em azulejos com borda."""
    global esr
    W, H = im.size
    if max(W, H) >= lado: return im
    if esr is None:
        from spandrel import ModelLoader
        ck = B + '/esrgan_anime6b.pth'
        if not osp.exists(ck): torch.hub.download_url_to_file('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth', ck, progress=False)
        esr = ModelLoader(device='cuda').load_from_file(ck).eval()
    x = torch.from_numpy(np.array(im.convert('RGB'))).permute(2, 0, 1)[None].float() / 255
    out = np.zeros((H * 4, W * 4, 3), np.uint8); T, D = 512, 24
    with torch.inference_mode():
        for y in range(0, H, T):
            for c in range(0, W, T):
                y0, x0, y1, x1 = max(y - D, 0), max(c - D, 0), min(y + T + D, H), min(c + T + D, W)
                r = esr(x[:, :, y0:y1, x0:x1].cuda())[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                ye, xe = min(y + T, H), min(c + T, W)
                out[y*4:ye*4, c*4:xe*4] = r[(y-y0)*4:(ye-y0)*4, (c-x0)*4:(xe-x0)*4]
    e = min(4.0, lado / max(W, H)); t = (round(W * e), round(H * e))
    r = Image.fromarray(out).resize(t, Image.LANCZOS)
    if im.mode == 'RGBA': r.putalpha(im.getchannel('A').resize(t, Image.LANCZOS))
    return r

redes = {}
def separa(modelo, *a, **k):
    """Roda um dos dois modelos do See-through. Placa grande guarda os dois; na pequena sai um pra entrar o outro."""
    if modelo not in redes and torch.cuda.get_device_properties(0).total_memory < 30 * 2**30: redes.clear(); iu.layerdiff_pipeline = None; gc.collect(); torch.cuda.empty_cache()
    iu.layerdiff_pipeline = redes.get(modelo)
    try: return iu.apply_layerdiff(a[0], modelo, *a[1:], **k)
    finally:
        if iu.layerdiff_pipeline is not None: redes[modelo] = iu.layerdiff_pipeline

MODELOS = {'atual': LD, 'artigo': LD1}                        # v0.0.2, o mais novo, e v0.0.1, o do artigo
def faz(img, saida, modelo='dois', res=1024, passos=30, lados=True, amplia=True, semente=42, transparente=False, rascunho=False, para=None, recorte=None, prof=768, guias=(), forca=2, **_):
    """Roda um dos modelos do See-through, ou os dois, e entrega as pecas como eles fizeram. Nada e misturado, retocado nem completado.
    guias = [(peca, mascara)] do que a pessoa marcou: entra na propria geracao."""
    t = time.time(); D = saida + '_bruto'; shutil.rmtree(D, ignore_errors=True); shutil.rmtree(saida, ignore_errors=True); os.makedirs(D); os.makedirs(saida)
    Etapa.para = para; torch.cuda.reset_peak_memory_stats(); avisos = []; usou = 0; feitos = []
    if rascunho: passos = 12
    quais = ['atual', 'artigo'] if modelo == 'dois' else [modelo if modelo in MODELOS else 'atual']; dizer = dict(atual='modelo atual', artigo='modelo do artigo')
    try:
        im = ImageOps.exif_transpose(Image.open(img)); im = im.convert('RGBA' if 'A' in im.getbands() or 'transparency' in im.info else 'RGB')
        tem = im.mode == 'RGBA' and (np.array(im.getchannel('A')) < 128).mean() > .01
        if im.mode == 'RGBA' and not (transparente and tem): f = Image.new('RGBA', im.size, 'white'); f.alpha_composite(im); im = f.convert('RGB')
        if recorte and not tem:                                # fundo ja tirado pela IA; so vale se nao comeu parte do personagem
            q = Image.open(recorte).convert('RGBA'); al = np.array(q.getchannel('A')) / 255.; p = arruma.personagem(np.array(im.convert('RGB'))); falta = float((p & (al < .3)).sum() / max(1, p.sum()))
            if falta < .08 and .02 < (al > .5).mean() < .97: im = q
            else: avisos.append('a IA de tirar fundo comeu parte do desenho, então deixei o fundo')
        if amplia: Etapa.vai('ampliando a imagem', .01, .04, 1); im = ampliar(im, res)
        for k, m in enumerate(quais):
            d = f'{D}/{m}'; os.makedirs(d); ent = d + '/x.png'; im.save(ent); v = lambda f: .04 + .96 * (k + f) / len(quais); q = f' ({k + 1} de {len(quais)})' if len(quais) > 1 else ''
            try:
                guia.Guia.agora = instrui(guias, im.size, forca); seed_everything(semente); Etapa.vai(f'separando com o {dizer[m]}{q}', v(0), v(.85), passos * (2 if m == 'atual' else 1)); separa(MODELOS[m], ent, save_dir=d, seed=semente, resolution=res, num_inference_steps=passos); usou += Etapa.n; guia.Guia.agora = None
                Etapa.vai('calculando a profundidade' + q, v(.85), v(.96), 4); iu.apply_marigold(ent, MG, save_dir=d, seed=semente, resolution=prof)
                Etapa.vai('salvando as camadas' + q, v(.96), v(1), 1); iu.further_extr(d + '/x', rotate=False, save_to_psd=True, tblr_split=lados); entrega(d, f'{saida}/{m}', im); feitos.append(m)
            except Cancelado: raise
            except Exception as e:                             # um falhou: o outro ainda vale
                traceback.print_exc(); torch.cuda.empty_cache(); avisos.append(f'o {dizer[m]} não conseguiu separar essa imagem'); shutil.rmtree(f'{saida}/{m}', ignore_errors=True)
                if k == len(quais) - 1 and not feitos: raise
        fala(fim=True, segundos=round(time.time() - t), pico_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1), aviso='; '.join(avisos), passadas=usou, modelos=feitos, semente=semente)
    finally: guia.Guia.agora = None; shutil.rmtree(D, ignore_errors=True)
def instrui(guias, tam, forca):
    sim = {}
    for n, p in guias or ():
        m = np.array(Image.open(p).convert('L').resize(tam, Image.BILINEAR)) > 127
        if m.any(): sim[n] = sim.get(n, False) | m
    return guia.Guia(sim, forca=forca) if sim else None

def rede(modelo=LD):
    """O modelo pronto na placa, sem precisar de um recorte antes."""
    if modelo not in redes:
        from modules.layerdiffuse.vae import TransparentVAE
        from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
        if torch.cuda.get_device_properties(0).total_memory < 30 * 2**30: redes.clear(); iu.layerdiff_pipeline = None; gc.collect(); torch.cuda.empty_cache()
        p = iu.KDiffusionStableDiffusionXLPipeline.from_pretrained(modelo, trans_vae=TransparentVAE.from_pretrained(modelo, subfolder='trans_vae'), unet=UNetFrameConditionModel.from_pretrained(modelo, subfolder='unet'), scheduler=None)
        for m in (p.vae, p.trans_vae, p.unet, p.text_encoder, p.text_encoder_2): m.to(dtype=torch.bfloat16, device='cuda')
        redes[modelo] = p
    redes[modelo].cache_tag_embeds(); return redes[modelo]
def parte(img, saida, peca, W, H, caixa=None, guias=(), forca=2, res=1024, passos=30, semente=42, para=None, **_):
    """Pede de novo so uma peca ao modelo. Peca da cabeca e vista de perto, em volta da caixa. Grava saida.png do tamanho W x H."""
    Etapa.para = para; im = ImageOps.exif_transpose(Image.open(img)).convert('RGBA'); Etapa.vai('carregando o modelo', 0, .05, 1); p = rede(); A = np.array(im); cab = peca in guia.CABECA; ns = guia.CABECA if cab else guia.CORPO; quadra = iu.center_square_pad_resize
    try:
        guia.Guia.agora = instrui(guias, im.size, forca); pg, lado, pos = quadra(A, res, return_pad_info=True); x0 = y0 = 0; B = A
        if cab and caixa:
            x0, y0 = max(0, int(caixa[0] * im.width)), max(0, int(caixa[1] * im.height)); x1, y1 = min(im.width, int(caixa[2] * im.width) + 1), min(im.height, int(caixa[3] * im.height) + 1); B = A[y0:y1, x0:x1]; pg, lado, pos = quadra(B, res, return_pad_info=True)
        seed_everything(semente); Etapa.vai('desenhando a peça', .05, .95, passos); g = torch.Generator('cuda').manual_seed(semente)
        o = p(strength=1., num_inference_steps=passos, batch_size=1, generator=g, guidance_scale=1., prompt=ns, negative_prompt='', fullpage=pg, group_index=int(cab)).images[ns.index(peca)]
    finally: guia.Guia.agora = None
    o = np.array(Image.fromarray(o).resize((lado[0], lado[1]), Image.LANCZOS))[pos[1]:pos[1] + B.shape[0], pos[0]:pos[0] + B.shape[1]]
    t = np.zeros_like(A); t[y0:y0 + B.shape[0], x0:x0 + B.shape[1]] = o; Image.fromarray(t).resize((W, H), Image.LANCZOS).save(saida + '.png', compress_level=1); fala(fim=True, cheio=round(float((t[..., 3] > 127).mean()), 5))

def pecas(D):
    """As camadas do PSD oficial, da frente pra tras, sem mexer em nada: [(nome, imagem do tamanho da tela)]."""
    from psd_tools import PSDImage
    p = PSDImage.open(D + '/x.psd'); info = json.load(open(D + '/x.psd.json'))['parts']; r = []
    for l in p:
        if not l.width or not l.height: continue
        z = Image.new('RGBA', p.size); z.paste(l.topil().convert('RGBA'), (l.left, l.top)); r.append((float(info.get(l.name, {}).get('depth_median', .5)), l.name, z))
    f = D + '/x/eyes.png'                                      # o codigo oficial perde os olhos quando nao acha os quatro pedacos
    if osp.exists(f) and not any(n.startswith(('eye', 'brow', 'irides')) for _, n, _ in r): r.append((min([d for d, n, _ in r if n == 'face'] or [.5]) - .001, 'eyes', Image.open(f).convert('RGBA')))
    return [(n, z) for _, n, z in sorted(r, key=lambda x: x[0])]
def entrega(D, saida, im0):
    """original.png + uma PNG por camada + camadas.json, sem a margem quadrada."""
    os.makedirs(saida); og = Image.open(D + '/x/src_img.png').convert('RGBA'); L = og.width; e = L / max(im0.size); w, h = min(L, round(im0.width * e)), min(L, round(im0.height * e)); X, Y = (L - w) // 2, (L - h) // 2; cx = (X, Y, X + w, Y + h); out = []
    og.crop(cx).save(saida + '/original.png', compress_level=1)
    for i, (n, z) in enumerate(pecas(D)):
        z = z.crop(cx); b = z.getchannel('A').getbbox()
        if b: z.crop(b).save(f'{saida}/{i:03d}.png', compress_level=1); out.append(dict(nome=n, arq=f'{i:03d}.png', x=b[0], y=b[1]))
    json.dump(dict(W=w, H=h, camadas=out), open(saida + '/camadas.json', 'w', encoding='utf-8'), ensure_ascii=False)

if __name__ == '__main__':
    fala(pronto=True, placa=torch.cuda.get_device_name())
    for l in sys.stdin:
        try: d = json.loads(l); (parte if d.pop('fn', '') == 'parte' else faz)(**d)
        except Cancelado: torch.cuda.empty_cache(); fala(cancelado=True)
        except Exception as x: traceback.print_exc(); torch.cuda.empty_cache(); fala(erro=f'{type(x).__name__}: {x}')
        else: torch.cuda.empty_cache()                         # a sobra volta pra placa: as outras IAs moram nela
