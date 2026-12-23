"""Instrucao pro proprio See-through: o que foi marcado entra na geracao, passo a passo, como certeza.

O modelo desenha todas as pecas ao mesmo tempo, uma por nome fixo (perna, roupa de cima, orelha...). Em cada passo ele preve a peca
pronta; onde a pessoa disse "isto e a perna", a previsao da perna recebe o desenho original e a das pecas que disputam aquele lugar
fica vazia. O resto continua sendo do modelo, que se ajusta em volta. Sem marca nenhuma, nada aqui roda.
"""
import cv2, numpy as np
CORPO = ['front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear', 'legwear', 'footwear', 'tail', 'wings', 'objects']
CABECA = ['headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose', 'mouth']
ATE = {1: .5, 2: .8, 3: 1.}                                    # ate que parte dos passos a marca segura
SOLTA = .35
class Guia:
    """sim[nome] e nao[nome]: mascaras do tamanho da imagem de entrada."""
    def __init__(s, sim, nao=None, forca=2): s.sim, s.nao, s.forca = dict(sim), dict(nao or {}), forca; s.rec = None; s.base = None; s.usou = set()
    # ---- acompanha o corte que o codigo oficial faz: a imagem inteira e depois so a cabeca
    def olha(s, img, orig, *a, **k):
        r = orig(img, *a, **k)
        if s.base is None: s.base = img; s.rec = (0, 0, img.shape[1], img.shape[0])
        else:
            d = img.__array_interface__['data'][0] - s.base.__array_interface__['data'][0]; y, x = divmod(d, s.base.strides[0]); s.rec = (x // s.base.strides[1], y, img.shape[1], img.shape[0])
        return r
    def corta(s, m, res, quadra):
        x, y, w, h = s.rec; q = quadra((m[y:y + h, x:x + w] * 255).astype(np.uint8), res); return q[..., 0] if q.ndim == 3 else q
    def nomes(s, nome, prompt):
        if nome in prompt: return [nome]
        if 'head' in prompt and nome in CABECA: return ['head']
        if 'hair' in prompt and nome in ('front hair', 'back hair'): return ['hair']
        if 'eyes' in prompt and nome in ('irides', 'eyebrow', 'eyewhite', 'eyelash'): return ['eyes']
        return []
    def prepara(s, pipe, pagina, prompt, quadra):
        """Latentes certos e onde valem, pra cada quadro (nome) que o modelo vai desenhar."""
        import torch
        res = pagina.shape[0]; F = len(prompt); sim = {}; nao = {}
        for d, o in ((s.sim, sim), (s.nao, nao)):
            for n, m in d.items():
                for q in s.nomes(n, prompt): z = s.corta(m, res, quadra) > 127; o[q] = o.get(q, False) | z
        for q in list(sim):                                    # quem foi marcado tira o lugar dos outros marcados
            for p in sim:
                if p != q and not (sim[p] & sim[q]).all(): nao[p] = nao.get(p, False) | (sim[q] & ~sim[p])
        if not any(np.any(z) for z in [*sim.values(), *nao.values()]): return None
        vae, tv = pipe.vae, pipe.trans_vae; esc = vae.config.scaling_factor; h = res // 8; K = torch.zeros((1, F, 4, h, h), device=vae.device, dtype=torch.float32); P = torch.zeros((1, F, 1, h, h), device=vae.device, dtype=torch.float32)
        def cheio(z):                                          # celula do latente inteira dentro da marca, um passo pra dentro da borda
            q = cv2.resize(z.astype(np.float32), (h, h), interpolation=cv2.INTER_AREA) > .98; return cv2.erode(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        with torch.inference_mode():
            v = torch.zeros((1, 4, res, res), device=vae.device, dtype=vae.dtype); vazio = tv.encoder.encode(v, vae)[0].float() * esc
            for i, n in enumerate(prompt):
                if n in nao: z = torch.from_numpy(cheio(nao[n])).to(K.device); K[0, i][:, z] = vazio[:, z]; P[0, i, 0][z] = 1
                if n in sim:
                    m = sim[n] & (pagina[..., 3] > 127); c = np.dstack([pagina[..., :3], (m * 255).astype(np.uint8)])
                    if m.sum() < 30: continue
                    l = tv.encoder(vae, [c])[0].float() * esc; z = torch.from_numpy(cheio(m)).to(K.device); K[0, i][:, z] = l[:, z]; P[0, i, 0][z] = 1; s.usou.add(n)
        F_ = torch.zeros((1, F, 4, h, h), device=K.device); V = torch.zeros((1, F, 1, h, h), device=K.device)      # o desenho visivel que ja tem dono, pra quem nao e o dono
        for i, n in enumerate(prompt):
            if n in s.usou and n in sim:
                for j, q in enumerate(prompt):
                    if j != i and q != 'head': z = (P[0, i, 0] > 0) & (P[0, j, 0] == 0); F_[0, j][:, z] = K[0, i][:, z]; V[0, j, 0][z] = 1
        return K, P, F_, V, vazio[None, None]
def liga(cls, iu):
    """Encaixa a guia no caminho oficial. Guia.agora = None: roda igualzinho ao original."""
    import torch; quadra = iu.center_square_pad_resize
    def quadra2(img, *a, **k): return Guia.agora.olha(img, quadra, *a, **k) if Guia.agora else quadra(img, *a, **k)
    iu.center_square_pad_resize = quadra2; orig = cls.__call__
    def chama(self, *a, fullpage=None, prompt=None, **k):
        g = Guia.agora; kp = g.prepara(self, fullpage, prompt, quadra) if g and fullpage is not None else None
        if kp is None: return orig(self, *a, fullpage=fullpage, prompt=prompt, **k)
        K, P, F, V, vazio = kp; sc = self.scheduler; conv = sc.convert_model_output; n = [0]; tot = k.get('num_inference_steps', 30); ate = ATE.get(g.forca, .8) * tot
        def converte(*a, **k):
            x0 = conv(*a, **k); n[0] += 1
            if n[0] > ate: return x0
            x = x0.float(); x = x * (1 - P) + K * P; igual = V * (((x - F) ** 2).mean(2, True) < SOLTA * ((x - vazio) ** 2).mean(2, True)); x = torch.where(igual > 0, vazio.expand_as(x), x)   # copiou o que e de outra peca: solta. O que esta escondido por baixo e diferente do desenho e fica
            return x.to(x0.dtype)
        sc.convert_model_output = converte
        try: return orig(self, *a, fullpage=fullpage, prompt=prompt, **k)
        finally: del sc.convert_model_output
    cls.__call__ = chama
Guia.agora = None
