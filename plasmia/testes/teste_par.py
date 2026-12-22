# IA marca a cabeca toda como drill, ou acha so um lado: a franja nao pode ser cortada ao meio e os dois lados do par tem que sair
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image
H = W = 600; a = S.Aba(tempfile.mkdtemp()); os.makedirs(a.dir + '/img', exist_ok=True); a.nova('x', [], W=W, H=H, original=a.guarda(Image.new('RGBA', (W, H), 'white')))
def b(*cx):
    m = np.zeros((H, W, 4), np.uint8)
    for x0, y0, x1, y1, k in cx: m[y0:y1, x0:x1] = (k, 60, 90, 255)
    return m
cs = [a.camada(b((220, 100, 380, 180, 200)), 'cabelo da frente'), a.camada(b((230, 120, 370, 280, 250)), 'rosto'), a.camada(b((210, 90, 390, 260, 180), (60, 120, 200, 500, 180), (400, 120, 540, 500, 180), (195, 130, 215, 150, 180), (385, 130, 405, 150, 180)), 'cabelo de trás')]; a.v['camadas'] = cs; antes = np.array(a.monta(cs))
def roda(cx, tag='twin drills', quero=('drill esquerda', 'drill direita')):
    def ia(fn, **d):
        if fn == 'etiquetas': return dict(t={tag: .97})
        r = []; w, h = Image.open(d['img']).size; c = cs[2]; assert (w, h) == (c['w'], c['h'])      # procura na camada, nao no desenho
        for i, (x0, y0, x1, y1) in enumerate(cx): m = np.zeros((h, w), np.uint8); m[max(0, y0 - c['y']):y1 - c['y'], max(0, x0 - c['x']):x1 - c['x']] = 255; f = f"{d['sai']}{i}.png"; Image.fromarray(m).save(f); r.append(dict(nota=.9, m=f))
        return dict(r=r)
    o = a.partes(ia, [dict(c) for c in cs]); n = [c['nome'] for c in o]; print(n); assert (np.array(a.monta(o)) == antes).all()
    assert o[0]['arq'] == cs[0]['arq'] and o[0]['nome'] == 'cabelo da frente'      # o da frente fica inteiro
    assert set(quero) <= set(n) and len(o) == len(cs) + len(quero)
roda([(50, 80, 550, 510)]); roda([(55, 110, 205, 505)]); roda([(55, 110, 205, 505), (395, 110, 545, 505)]); roda([(395, 110, 545, 505)], 'side ponytail', ('rabo de cavalo',)); roda([], 'long hair', ()); print('OK')
