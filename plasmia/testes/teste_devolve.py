# pedaco solto: lasca da roupa volta pra roupa, objeto de outra cor fica, fundo some; o que se ve nao muda
import sys; sys.path.insert(0, '.')
import numpy as np, arruma as A
H = W = 400; S = np.full((H, W, 3), 255, np.uint8); S[100:350, 80:320] = (60, 90, 160); S[150:210, 150:230] = (220, 40, 40); F = (S != 255).any(2); F[60:100, 100:200] = True
def cam(n, y0, y1, x0, x1): im = np.zeros((H, W, 4), np.uint8); im[y0:y1, x0:x1, :3] = S[y0:y1, x0:x1]; im[y0:y1, x0:x1, 3] = 255; return dict(nome=n, im=im, prof=0)
roupa = cam('topwear', 100, 350, 80, 320); roupa['im'][280:320, 100:200] = 0
o = A.devolve(S, F, [cam('extra-1', 280, 320, 100, 200), cam('extra-2', 150, 210, 150, 230), cam('extra-3', 60, 100, 100, 200), roupa], print)
assert [c['nome'] for c in o] == ['extra-1', 'topwear'], [c['nome'] for c in o]; c, k = A.compoe(o, H, W)
real = (S != 255).any(2); assert np.abs(c - S)[real].mean() < .5 and k[real].min() > .9 and k[60:95, 100:200].max() == 0; assert abs((o[0]['im'][..., 3] > 127).sum() - 4800) < 200; print('OK')
