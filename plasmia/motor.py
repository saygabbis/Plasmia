"""Motor do Plasmia: modelos do See-through sempre carregados. Um pedido JSON por linha na entrada, respostas '@@{json}' na saida."""
import gc, json, os, os.path as osp, shutil, sys, time, traceback
sai = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8'); os.dup2(2, 1)       # so as respostas vao pra saida
AQUI = osp.dirname(osp.abspath(__file__)); B = os.environ.get('PLASMIA', '/content/see-through'); REPO = B + '/repo'
os.chdir(REPO); sys.path[:0] = [AQUI, REPO + '/common', REPO]
import cv2, numpy as np, torch
from PIL import Image, ImageOps
from utils import inference_utils as iu
from utils.torch_utils import seed_everything
import arruma, escolhe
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
vigia(iu.KDiffusionStableDiffusionXLPipeline); vigia(iu.MarigoldDepthPipeline)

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

def amplia_para(im, t):
    """Peca pequena -> tamanho pedido, com o mesmo ampliador do desenho."""
    m = max(t); r = ampliar(im, m) if m > max(im.size) else im; return r if r.size == tuple(t) else r.resize(t, Image.LANCZOS)
def solta(a):
    """Cor lisa embaixo do transparente, pra ampliacao nao criar contorno escuro."""
    m = a[..., 3] > 200
    if m.any() and not m.all():
        iy, ix = arruma.ni.distance_transform_edt(~m, return_distances=False, return_indices=True); a[~m, :3] = a[iy, ix][~m][:, :3]
    return a

redes = {}
def separa(modelo, *a, **k):
    """Roda um dos dois modelos do See-through. Placa grande guarda os dois; na pequena sai um pra entrar o outro."""
    if modelo not in redes and torch.cuda.get_device_properties(0).total_memory < 30 * 2**30: redes.clear(); iu.layerdiff_pipeline = None; gc.collect(); torch.cuda.empty_cache()
    iu.layerdiff_pipeline = redes.get(modelo)
    try: return iu.apply_layerdiff(a[0], modelo, *a[1:], **k)
    finally:
        if iu.layerdiff_pipeline is not None: redes[modelo] = iu.layerdiff_pipeline

def faz(img, saida, res=1280, passos=30, lados=True, amplia=True, semente=42, transparente=False, tentativas=1, rascunho=False, para=None, recorte=None, juntar=True, artigo=True, **_):
    t = time.time(); D = saida + '_bruto'; shutil.rmtree(D, ignore_errors=True); shutil.rmtree(saida, ignore_errors=True); os.makedirs(D)
    Etapa.para = para; torch.cuda.reset_peak_memory_stats(); aviso = ''
    if rascunho: res, passos, tentativas, juntar = 1024, 12, 1, False
    lista = sorted({768, 1024, res}) if juntar and res >= 1280 else [res]
    try:
        im = ImageOps.exif_transpose(Image.open(img)); im = im.convert('RGBA' if 'A' in im.getbands() or 'transparency' in im.info else 'RGB')
        tem = im.mode == 'RGBA' and (np.array(im.getchannel('A')) < 128).mean() > .01
        if transparente and not tem: transparente = False; aviso = 'a imagem não tem transparência, então separei do fundo normalmente'
        if im.mode == 'RGBA' and not transparente:
            f = Image.new('RGBA', im.size, 'white'); f.alpha_composite(im); im = f.convert('RGB')
        if recorte and not tem:                                # fundo ja tirado pela IA; so vale se nao comeu parte do personagem
            q = Image.open(recorte).convert('RGBA'); al = np.array(q.getchannel('A')) / 255.; p = arruma.personagem(np.array(im.convert('RGB')))
            falta = float((p & (al < .3)).sum() / max(1, p.sum())); print('fundo: falta', round(falta, 3), file=sys.stderr)
            if falta < .08 and .02 < (al > .5).mean() < .97: im = q; transparente = True
            else: aviso = 'a IA de tirar fundo comeu parte do desenho, então separei do jeito padrão'
        if transparente: Etapa.vai('limpando a borda', .01, .03, 1); im = Image.fromarray(solta(arruma.limpa(np.array(im))))
        if amplia: Etapa.vai('ampliando a imagem', .02, .05, 1); im = ampliar(im)
        if transparente: im = Image.fromarray(arruma.limpa(np.array(im)))
        notas = []; usou = 0
        for k in range(tentativas):                            # sementes diferentes: fica a que menos errou contra o original
            d = f'{D}/{k}'; o = f'{D}/pronto{k}'; os.makedirs(d); os.makedirs(o); v = lambda f: .05 + .95 * (k + f) / tentativas; q = f' ({k + 1}ª de {tentativas} tentativas)' if tentativas > 1 else ''
            ent = d + '/x.png'; im.save(ent); seed_everything(semente + k)
            Etapa.vai('separando corpo e cabeça' + q, v(0), v(.77), passos * 2)
            if len(lista) == 1: separa(LD, ent, save_dir=d, seed=semente + k, resolution=res, num_inference_steps=passos); usou += Etapa.n
            else:
                ps = {}; ex = {}; pe = [2 * r ** 2 for r in lista] + [1024 ** 2] * artigo; pesos = np.cumsum([0] + pe) / sum(pe)
                for j, r in enumerate(lista):
                    Etapa.vai(f'separando em {r} ({j + 1} de {len(lista)})' + q, v(.77 * pesos[j]), v(.77 * pesos[j + 1]), passos * 2); seed_everything(semente + k); w = f'{d}/r{r}'; os.makedirs(w)
                    try: separa(LD, ent, save_dir=w, seed=semente + k, resolution=r, num_inference_steps=passos); ps[r] = w + '/x'; usou += Etapa.n
                    except ValueError as e: print('rodada', r, repr(e)[:200], file=sys.stderr)      # nao achou a cabeca neste tamanho
                if artigo and ps:                              # o modelo do artigo: acerta pecas que o outro perde (chapeu, bota, laco). Se falhar, segue sem ele
                    Etapa.vai('separando com o modelo do artigo' + q, v(.77 * pesos[-2]), v(.77), passos); seed_everything(semente + k); w = f'{d}/artigo'; os.makedirs(w)
                    try: separa(LD1, ent, save_dir=w, seed=semente + k, resolution=1024, num_inference_steps=passos); ex['artigo'] = w + '/x'; usou += Etapa.n
                    except Cancelado: raise
                    except Exception as e: print('modelo do artigo', repr(e)[:200], file=sys.stderr); torch.cuda.empty_cache()
                if not ps: raise RuntimeError('não achei a cabeça do personagem na imagem')
                Etapa.vai('escolhendo as melhores peças' + q, v(.76), v(.77), 1); escolhe.junta(ps, d + '/x', res, amplia_para, lambda *x: print(*x, file=sys.stderr), extra=ex)
            Etapa.vai('calculando a profundidade' + q, v(.77), v(.89), 4); iu.apply_marigold(ent, MG, save_dir=d, seed=semente + k)
            Etapa.vai('completando falhas e acertando a ordem' + q, v(.89), v(1), 1); iu.further_extr(d + '/x', rotate=False, save_to_psd=True, tblr_split=lados); entrega(d, o, im, transparente)
            u = arruma.ULTIMO; notas.append(2 * u['fora'] + u['errado'] - .002 * min(40, u['pecas'])); print('tentativa', semente + k, u, file=sys.stderr); shutil.rmtree(d, ignore_errors=True)
        b = int(np.argmin(notas)); shutil.move(f'{D}/pronto{b}', saida)
        fala(fim=True, segundos=round(time.time() - t), pico_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1), aviso=aviso, passadas=usou, notas=[round(float(x), 4) for x in notas], semente=semente + b)
    finally: shutil.rmtree(D, ignore_errors=True)

def nitida(ims, T, z, claro=45):
    """Camadas pequenas -> tamanho do desenho. Onde a camada aparece, a cor e a do desenho original grande; o que esta escondido so e ampliado."""
    W, H = T.size; t = np.array(T.convert('RGBA')).astype(np.float32); w, h = ims[0].size; media = np.array(T.convert('RGB').resize((w, h), Image.BOX).resize((W, H), Image.BICUBIC)).astype(np.float32); cob = np.zeros((H, W), np.float32); out = []
    for im in ims:
        a = np.array(im).astype(np.float32); al = a[..., 3:] / 255; p = cv2.resize(np.concatenate([a[..., :3] * al, al], 2), (W, H), interpolation=cv2.INTER_CUBIC); A = np.clip(p[..., 3], 0, 1); cor = np.clip(p[..., :3] / np.maximum(p[..., 3:], 1e-3), 0, 255)
        meu = (A > .35) & (cob < .5) & (np.abs(cor - media).max(2) < claro); cor[meu] = t[..., :3][meu]; A = np.clip((A - .5) * min(2, z) + .5, 0, 1); A = np.where(p[..., 3] < .02, 0, A)
        A = np.minimum(A, t[..., 3] / 255); cob = 1 - (1 - cob) * (1 - A); out.append(Image.fromarray(np.dstack([cor, A * 255]).round().astype(np.uint8)))
    return out

GRANDE = 2560
def entrega(D, saida, im0, transparente):
    """original.png + uma PNG por camada + camadas.json, sem a margem quadrada."""
    if osp.isdir(B + '/cru'): c = f'{B}/cru/{int(time.time())}'; os.makedirs(c); [shutil.copy(f, c) for f in (D + '/x.psd', D + '/x.psd.json', D + '/x/src_img.png')]    # pasta de teste: guarda a saida pura do See-through
    tam = im0.size; S, F, cams = arruma.monta(D + '/x', D + '/x.psd', 1, transparente=transparente)
    L = S.shape[0]; e = L / max(tam); w, h = min(L, round(tam[0] * e)), min(L, round(tam[1] * e)); X, Y = (L - w) // 2, (L - h) // 2
    og = Image.open(D + '/x/src_img.png').convert('RGBA').crop((X, Y, X + w, Y + h)); out = []; ims = [Image.fromarray(np.ascontiguousarray(c['im'])).crop((X, Y, X + w, Y + h)) for c in cams]
    z = min(max(tam), GRANDE) / max(w, h)
    if z > 1.15 and ims: w, h = round(w * z), round(h * z); og = im0.convert('RGBA').resize((w, h), Image.LANCZOS); ims = nitida(ims, og, z)
    og.save(saida + '/original.png', compress_level=1)
    for i, (c, im) in enumerate(zip(cams, ims)):
        b = im.getchannel('A').point(lambda v: 255 if v > 8 else 0).getbbox()
        if not b: continue
        im.crop(b).save(f'{saida}/{i:03d}.png', compress_level=1); out.append(dict(nome=c['nome'], arq=f'{i:03d}.png', x=b[0], y=b[1]))
    json.dump(dict(W=w, H=h, camadas=out), open(saida + '/camadas.json', 'w', encoding='utf-8'), ensure_ascii=False)

if __name__ == '__main__':
    fala(pronto=True, placa=torch.cuda.get_device_name())
    for l in sys.stdin:
        try: faz(**json.loads(l))
        except Cancelado: torch.cuda.empty_cache(); fala(cancelado=True)
        except Exception as x: traceback.print_exc(); torch.cuda.empty_cache(); fala(erro=f'{type(x).__name__}: {x}')
