# o pescoco visivel volta pra camada do pescoco; a presilha em cima do cabelo continua solta
import sys, tempfile, os; sys.path.insert(0, '.')
import numpy as np, servidor as S; from PIL import Image
T = tempfile.mkdtemp(); a = S.Aba(T); os.makedirs(a.dir + '/img', exist_ok=True); H = W = 400
def pinta(*cx):
    m = np.zeros((H, W, 4), np.uint8)
    for x, y, w, h, cor in cx: m[y:y + h, x:x + w] = cor + (255,)
    return m
a.nova('v', [], W=W, H=H, original=a.guarda(Image.new('RGBA', (W, H))))
cs = [a.camada(pinta((180, 180, 30, 20, (220, 150, 120))), 'pedaço solto 1'), a.camada(pinta((60, 60, 20, 10, (250, 200, 0))), 'pedaço solto 2'), a.camada(pinta((200, 300, 30, 10, (20, 90, 90))), 'perna direita 2'), a.camada(pinta((50, 40, 300, 140, (90, 60, 40))), 'cabelo da frente'), a.camada(pinta((100, 200, 200, 90, (90, 90, 160))), 'camisa'), a.camada(pinta((170, 140, 50, 90, (240, 180, 170))), 'pescoço'), a.camada(pinta((200, 310, 30, 80, (20, 90, 90))), 'perna direita')]
antes = np.array(a.monta(cs)).astype(int); o = a.encaixa(cs); n = [c['nome'] for c in o]; print(n)
assert n == ['pedaço solto 2', 'cabelo da frente', 'camisa', 'pescoço', 'perna direita'], n; assert (np.abs(np.array(a.monta(o)) - antes).max(2) > 8).sum() == 0
cs[4] = a.camada(pinta((100, 190, 200, 100, (90, 90, 160))), 'camisa'); antes = np.array(a.monta(cs)).astype(int); o = a.encaixa(cs); assert len(o) == 5 and (np.abs(np.array(a.monta(o)) - antes).max(2) > 8).sum() == 0; 
# cristal partido em dois vira um; o vizinho de outra cor continua solto
A_, V_ = (60, 70, 200), (220, 60, 60); cs = [a.camada(pinta((100, 100, 40, 40, A_)), 'pedaço solto 1'), a.camada(pinta((140, 100, 40, 40, A_)), 'pedaço solto 2'), a.camada(pinta((180, 100, 40, 40, V_)), 'pedaço solto 3'), a.camada(pinta((50, 40, 300, 240, (90, 60, 40))), 'cabelo da frente')]
antes = np.array(a.monta(cs)).astype(int); o = a.encaixa(cs); assert len(o) == 3 and sorted(c['w'] for c in o)[:2] == [40, 80], o; assert (np.abs(np.array(a.monta(o)) - antes).max(2) > 8).sum() == 0; print('OK')
