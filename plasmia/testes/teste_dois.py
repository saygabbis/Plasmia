# os dois modelos do See-through juntos, sem placa: a rede e trocada por saidas prontas. Confere a ordem, a peca doada e que segue sem o segundo modelo se ele falhar
import os, sys, tempfile, json; V = os.environ.setdefault('PLASMIA', 'C:/APLICATIVOS/see-through'); R = os.getcwd(); sys.path.insert(0, R)
import numpy as np; from PIL import Image
import motor as M
from utils import inference_utils as iu
n = 'boa_Bruxa'; t = tempfile.mkdtemp(); usados = []; visto = {}
class Fim(Exception): pass
def rede(ent, modelo, save_dir, seed, resolution, num_inference_steps):
    assert iu.layerdiff_pipeline in (None, modelo), 'rede errada na placa'; iu.layerdiff_pipeline = modelo; usados.append((modelo[-16:-11], resolution)); a = modelo == M.LD1
    if a and falha: raise RuntimeError('sem memoria')
    o = f'{R}/dev/nb/puro_v{1 if a else 2}/1024/{n}'; os.makedirs(save_dir + '/x')
    for f in os.listdir(o): Image.open(f'{o}/{f}').convert('RGBA').resize((resolution,) * 2, Image.LANCZOS).save(f'{save_dir}/x/{f.rsplit(".", 1)[0]}.png', compress_level=1)
    if a: Image.open(f'{R}/dev/nb/puro_v2/1024/{n}/src_img.png').save(save_dir + '/x/src_img.png')
def para(ent, mg, save_dir, seed): visto[falha] = {k: np.array(Image.open(f'{save_dir}/x/{k}.png').convert('RGBA')) for k in ('headwear', 'legwear', 'footwear')}; raise Fim
iu.apply_layerdiff, iu.apply_marigold, M.amplia_para = rede, para, lambda im, s: im.resize(s, Image.LANCZOS)
for falha in (False, True):
    usados.clear()
    try: M.faz(f'{R}/dev/nb/puro/{n}.jpg', f'{t}/s', amplia=False)
    except Fim: pass
    assert [r for _, r in usados] == [768, 1024, 1280, 1024] and usados[-1][0] != usados[0][0], usados
cheio = lambda a: int((a[..., 3] > 127).sum()); a, b = visto[False], visto[True]; assert a['headwear'].shape[0] == 1280 and cheio(a['headwear']) > 20000 > 10 * cheio(b['headwear']), (cheio(a['headwear']), cheio(b['headwear']))
l = M.arruma.ni.label(a['headwear'][..., 3] > 60)[0]; ys, _ = np.nonzero(l); assert ys.max() < 500, ys.max()          # nada do laco da vassoura
print('OK', cheio(a['headwear']), cheio(b['headwear']))
