"""O modelo que mora na memoria comum da o mesmo resultado do que mora na placa, e larga a placa no fim (precisa de placa)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch, ia
from torch import nn
n = 0
def t(q, ok, *d):
    global n; print('OK ' if ok else 'ERRO', q, *([] if ok else d), flush=True); n += 1
    if not ok: sys.exit(1)
def rede():
    m = nn.Sequential(nn.Linear(512, 4096), nn.LayerNorm(4096), nn.GELU(), nn.Linear(4096, 512)); m.register_buffer('soma', torch.ones(512), persistent=False); return m.to(torch.bfloat16)
class Cano:
    def __init__(s, e, r): s.text_encoder, s.transformer, s.vae = e, r, nn.Linear(4, 4)
    _execution_device = property(lambda s: torch.device('cpu'))
    def __call__(s, x, quebra=False):
        x = s.text_encoder(x.to(s._execution_device)); s.no_meio = s.text_encoder[0].weight.device.type
        for _ in range(4):
            x = s.transformer(x) + s.transformer.soma
            if quebra: raise ValueError('de proposito')
        s.fim = s.transformer[0].weight.device.type; return x
try:
    from diffusers.hooks import apply_layerwise_casting; aperta = lambda m: apply_layerwise_casting(m, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
except ImportError: aperta = None
torch.manual_seed(1); e, r, e2, r2 = (rede() for _ in range(4)); e2.load_state_dict(e.state_dict()); r2.load_state_dict(r.state_dict())      # copia feita antes do aperto: os ganchos dele ficam presos ao modelo de origem
if aperta: aperta(r); aperta(r2)
print('aperto de memoria', bool(aperta)); x = torch.randn(2, 512, dtype=torch.bfloat16)
ref = Cano(e2.cuda(), r2.cuda()); type(ref)._execution_device = property(lambda s: torch.device('cuda'))
with torch.inference_mode(): a = ref(x)
type(ref)._execution_device = property(lambda s: torch.device('cpu')); del ref, e2, r2; torch.cuda.empty_cache(); antes = torch.cuda.memory_allocated(); p = ia.vaivem(Cano(e, r)); guardado = [q.clone() for q in r.parameters()]
with torch.inference_mode(): b = p(x)
t('mesmo resultado', torch.equal(a, b), (a - b).abs().max()); t('leitor de texto saiu antes do desenho', p.no_meio == 'cpu' and p.fim == 'cuda'); c = b.cpu(); del b, a
t('placa livre no fim', all(q.device.type == 'cpu' for m in (e, r) for q in m.parameters()) and torch.cuda.memory_allocated() - antes < 1e5, torch.cuda.memory_allocated() - antes)
t('pesos intactos', all(torch.equal(q, g) and q.dtype == g.dtype for q, g in zip(r.parameters(), guardado)))
with torch.inference_mode(): t('segunda vez igual', torch.equal(c, p(x).cpu()))
try: p(x, quebra=True); ok = False
except ValueError: ok = True
t('erro no meio tambem larga a placa', ok and all(q.device.type == 'cpu' for q in r.parameters()))
print(n, 'OK')
