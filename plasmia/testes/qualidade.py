"""Trava de qualidade, no PC: See-through puro x versao anterior x versao nova, nas saidas guardadas. Falha se a nova piorar.
uso: qualidade.py NOME [guardar]   (guardar = a nova vira a referencia)"""
import sys, json, shutil, importlib.util; sys.path.insert(0, 'dev')
import bancada as B, numpy as np; from PIL import Image
A = B.A; ni = A.ni
POR = {}
def medidas(S, F, cams):
    H, W = F.shape; c, k = A.compoe(cams, H, W); d = np.abs(c + (1 - k[..., None]) * 255 - np.where(F[..., None], S, 255)).mean(2); nu = ni.binary_erosion(F, A.E8, 2)
    frag = 0
    for l in cams:                                             # migalhas soltas dentro das camadas
        q, n = ni.label(l['im'][..., 3] > 8, A.E8); t = np.bincount(q.ravel())[1:] if n else np.zeros(0)      # > 8: ponta de fio que so esmaece continua presa na mecha; POR[l['nome']] = int((t < .0002 * F.sum()).sum()); frag += int((t < .0002 * F.sum()).sum())
    return dict(buraco=round(float((k[nu] < .6).mean()), 4), cor_errada=round(float((d[nu] > 30).mean()), 4), soltas=sum(l['nome'].startswith('extra') for l in cams), migalhas=frag, camadas=len(cams))
n = sys.argv[1]; sd, psd = B.crua(n); g = f'{sd}_q.psd'; [shutil.copy(psd + e, g + e) for e in ('', '.json')]
fg = np.array(Image.open(sd + '/_fg.png')) > 127; A.personagem = lambda S: fg; cru = []; orig = A.inventado
def espia(S, cams, log=print): cru[:] = [dict(c, im=c['im'].copy()) for c in cams]; return orig(S, cams, log)
A.inventado = espia; S, F, o = A.monta(sd, g, mechas=1, log=lambda *a: 0); puro, nova = medidas(S, F, cru), medidas(S, F, o)

def intacta():
    """As pecas do See-through puro continuam inteiras? perdeu = maior parte sumida de uma peca; colou = maior parte de fora colada numa peca."""
    P = C = 0; q = ''; b = lambda n: A.base(n.replace('-2', '')); viz = {b(c['nome']) for c in cru}
    for n in viz:
        a = np.any([c['im'][..., 3] > 60 for c in cru if b(c['nome']) == n], 0); z = [c['im'][..., 3] > 60 for c in o if b(c['nome']) == n]; ex = A.compoe(cru, *F.shape)[1] > .6
        if a.sum() < .002 * F.sum() or n in A.OBJETO: continue
        z = np.any(z, 0) if z else a & False; p, k = (a & ~z).sum() / a.sum(), (z & ~a & ex).sum() / a.sum(); q += f'{n} -{p:.2f} +{k:.2f}  '; P = max(P, p); C = max(C, k)
    print('  pecas:', q); return dict(perdeu=round(float(P), 3), colou=round(float(C), 3))
nova.update(intacta())
print({k: v for k, v in POR.items() if v}); ref = f'dev/referencia_{n}.json'; ant = json.load(open(ref)) if B.os.path.exists(ref) else None
print(n, '\n  puro    ', puro, '\n  anterior', ant, '\n  nova    ', nova)
ruim = [k for k in ('perdeu', 'colou') if nova[k] > .1] + [k for k in ('buraco', 'cor_errada') if nova[k] > puro[k] + .001] + ([k for k in ('buraco', 'cor_errada') if nova[k] > ant[k] + .002] + [k for k in ('soltas',) if nova[k] > ant[k] + 3] + (['migalhas'] if nova['migalhas'] > ant['migalhas'] + 3 else []) if ant else [])
print('  PIOROU EM', ruim) if ruim else print('  APROVADA')
if len(sys.argv) > 2 and not ruim: json.dump(nova, open(ref, 'w'))
sys.exit(bool(ruim))
