# o filtro de cor da ia.py, fora do Colab: tem que pegar mancha de outra cor e deixar em paz pele e traco
import numpy as np, cv2
from scipy import ndimage as ni
s = open('ia.py', encoding='utf-8').read(); a = s.index('def _lab'); exec(s[a:s.index('@torch', a)])
q = np.full((300, 300, 3), (250, 225, 215), np.float32); q[:, ::60] = q[:, 1::60] = (60, 35, 30); q[60:120, 100:160] = (225, 170, 165); certo = np.zeros((300, 300), bool); certo[:150] = True; o = q.copy(); o[180:260, 50:200] = (80, 50, 45); o[190:200, 240:290] = (225, 170, 165)
e = estranha(o, paleta(q, certo)); r = e[190:250, 65:115].mean(), e[270:, 5:50].mean(), e[192:198, 245:285].mean(); print('mancha', r[0], 'pele', r[1], 'sombra', r[2]); assert r[0] > .95 and r[1] < .05 and r[2] < .05
# braco de pele com punho escuro embaixo: cabelo escuro no ombro e alheio, pele no ombro nao e, punho perto do punho nao e
q = np.full((400, 200, 3), (250, 215, 200), np.float32); q[300:360] = (45, 30, 35); c = np.zeros((400, 200), bool); c[100:360] = True; z = ~c; o = q.copy(); o[20:90, 20:80] = (70, 45, 40); o[362:400] = (45, 30, 35)
e = alheio(q, c, o, z); print('ombro', e[30:80, 30:70].mean(), 'pele', e[30:90, 100:190].mean(), 'punho', e[365:, 10:190].mean()); assert e[30:80, 30:70].mean() > .95 and e[30:90, 100:190].mean() < .05 and e[365:, 10:190].mean() < .05
print('OK')
