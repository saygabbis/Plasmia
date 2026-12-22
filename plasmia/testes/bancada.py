"""See-through puro x Plasmia, no PC, a partir das saidas guardadas. uso: bancada.py nome..."""
import sys, os, shutil, warnings, pickle, time; warnings.filterwarnings('ignore'); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
P = os.getcwd().replace('\\', '/'); R = 'C:/APLICATIVOS/see-through/repo'; sys.path[:0] = [P, R + '/common', R]
import numpy as np; from PIL import Image, ImageDraw
import arruma as A
def crua(n):
    os.makedirs(P + '/dev/int', exist_ok=True); sd = f'{P}/dev/int/{n}'; psd = sd + '_cru.psd'
    if not os.path.exists(psd):
        os.chdir(R); from utils import inference_utils as iu
        shutil.rmtree(sd, ignore_errors=True); shutil.copytree(f'{P}/dev/bruto/{n}', sd); iu.further_extr(sd, rotate=False, save_to_psd=True, tblr_split=True)
        for e in ('', '.json'): shutil.copy(sd + '.psd' + e, psd + e)
        os.chdir(P)
    return sd, psd
def folha(cams, arq, S):
    W = 1400; L = 280; n = W // L; ls = [('desenho', np.dstack([S, np.full(S.shape[:2], 255, np.uint8)]))] + [(c['nome'], c['im']) for c in cams]
    f = Image.new('RGB', (W, (len(ls) + n - 1) // n * (L + 16)), (80, 90, 110)); d = ImageDraw.Draw(f)
    for i, (nome, im) in enumerate(ls):
        q = Image.fromarray(im); b = q.getchannel('A').point(lambda v: 255 * (v > 20)).getbbox(); x, y = i % n * L, i // n * (L + 16)
        if b: q = q.crop(b); q.thumbnail((L - 8, L - 8)); f.paste(q, (x + 4, y + 16), q)
        d.text((x + 4, y + 2), f"{nome} {int((im[..., 3] > 60).sum())}", fill='white')
    f.save(arq)
if __name__ == '__main__':
    for n in sys.argv[1:]:
        sd, psd = crua(n); g = sd + '_t.psd'; [shutil.copy(psd + e, g + e) for e in ('', '.json')]
        fg = sd + '/_fg.png'
        if os.path.exists(fg): m = np.array(Image.open(fg)) > 127; A.personagem = lambda S: m
        else:
            im = np.array(Image.open(sd + '/src_img.png').convert('RGB')).astype(int); print(n, 'sem _fg; canto', im[2, 2]); m = np.abs(im - im[2, 2]).max(2) > 25; A.personagem = lambda S: m
        reg = []; t = time.time(); S, F, o = A.monta(sd, g, mechas=1, log=lambda *a: reg.append(' '.join(map(str, a))))
        print('==', n, round(time.time() - t, 1), 's |', len(o), 'camadas, extras:', sum(c['nome'].startswith('extra') for c in o)); print('\n'.join(r for r in reg if 'ordem' not in r)); folha(o, f'{P}/dev/int/{n}_folha.png', S); c, k = A.compoe(o, *F.shape); Image.fromarray(np.hstack([S, (c + (1 - k[..., None]) * 90).clip(0, 255).astype(np.uint8)])).resize((1400, 700)).save(f'{P}/dev/int/{n}_monta.png')
