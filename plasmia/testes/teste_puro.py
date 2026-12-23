# o recorte entrega as pecas do See-through exatamente como sairam; os dois modelos abrem lado a lado, e nada nosso mexe nelas
import sys, os, io, json, tempfile, types; sys.path.insert(0, '.'); import numpy as np, servidor as S; from PIL import Image
T = tempfile.mkdtemp(); mg = S.Plasmia(T + '/abas', ['x'], None, motores=0); rng = np.random.default_rng(1)
class Ia:                                                      # se qualquer IA nossa for chamada, o teste cai
    def __call__(s, fn, **d): raise AssertionError('chamou ' + fn)
mg.ia = Ia(); b = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (200, 160, 3), np.uint8)).save(b, 'PNG'); a = mg.imagem(b.getvalue(), 'miku.png')
assert a.m['ajustes']['modelo'] == 'dois' and not any(a.m['ajustes'][k] for k in ('completar', 'conferir', 'nomes', 'partes', 'fundo')) and a.m['ajustes']['mechas'] == 1
assert S.ajusta(dict(modelo='artigo'))['modelo'] == 'artigo' and S.ajusta(dict(modelo='x'))['modelo'] == 'dois'
def saida(ms):
    d = tempfile.mkdtemp(); g = {}
    for m, ns in ms.items():
        os.makedirs(f'{d}/{m}'); Image.new('RGBA', (160, 200)).save(f'{d}/{m}/original.png'); cs = []
        for i, n in enumerate(ns): x = rng.integers(0, 255, (50, 40, 4), np.uint8); x[0, 0, 3] = x[-1, -1, 3] = 255; Image.fromarray(x).save(f'{d}/{m}/{i:03d}.png'); cs.append(dict(nome=n, arq=f'{i:03d}.png', x=10 * i, y=7)); g[m, i] = x
        json.dump(dict(W=160, H=200, camadas=cs), open(f'{d}/{m}/camadas.json', 'w'))
    return d, g
d, g = saida(dict(atual=['front hair', 'face', 'handwear-l'], artigo=['hairf', 'eyel', 'headwear'])); mg.entrega(a, d); p = mg.abas[a.m['par']]
for ab, m in ((a, 'atual'), (p, 'artigo')):
    for i, c in enumerate(ab.v['camadas']): assert (np.array(Image.open(f"{ab.dir}/img/{c['arq']}")) == g[m, i]).all() and (c['x'], c['y']) == (10 * i, 7), 'a peca mudou'
assert [c['nome'] for c in a.v['camadas']] == ['cabelo da frente', 'rosto', 'braço e mão direita'] and [c['nome'] for c in p.v['camadas']] == ['cabelo da frente', 'olho direito', 'chapéu ou enfeite'], [c['nome'] for c in p.v['camadas']]
assert p.m['sit'] == 'pronta' and 'artigo' in p.m['nome'] and p.m['ajustes']['modelo'] == 'artigo' and os.path.exists(f"{p.dir}/img/{p.m['entrada']}")
n = len(mg.abas); d, _ = saida(dict(atual=['face'], artigo=['face'])); mg.entrega(a, d); assert len(mg.abas) == n and len(p.m['vers']) == 2, 'recortar de novo usa a mesma aba do lado'
d, _ = saida(dict(artigo=['face'])); mg.entrega(a, d); assert len(mg.abas) == n and a.m['modelo'] == 'artigo', 'um modelo so fica na propria aba'
print('PURO OK')
