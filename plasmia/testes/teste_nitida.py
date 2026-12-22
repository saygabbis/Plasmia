# saida no tamanho do desenho: o que aparece e identico ao original grande, o escondido continua la
import re, numpy as np, cv2; from PIL import Image
s = open('motor.py', encoding='utf-8').read(); exec(s[s.index('def nitida'):s.index('GRANDE =')])
r = np.random.default_rng(1); g = np.kron(r.integers(60, 200, (100, 75, 3)), np.ones((20, 20, 1))).astype(np.uint8); g[::40, :] = 20; T = Image.fromarray(g).convert('RGBA'); w, h = 750, 1000; p = np.array(T.resize((w, h), Image.LANCZOS))
f = p.copy(); f[:, 400:] = 0; t = p.copy(); t[:, :300] = 0; t[:, 300:400, :3] = (0, 0, 255)
o = [np.array(x).astype(int) for x in nitida([Image.fromarray(f), Image.fromarray(t)], T, 2)]; G = np.array(T).astype(int); assert o[0].shape == G.shape
print('frente', np.abs(o[0][:, 10:780, :3] - G[:, 10:780, :3]).mean(), 'tras', np.abs(o[1][:, 820:, :3] - G[:, 820:, :3]).mean(), 'escondido', o[1][500, 700]); peq = np.array(T.resize((w, h)).resize(T.size)).astype(int); print('antes', np.abs(peq - G).mean())
assert np.abs(o[0][:, 10:780, :3] - G[:, 10:780, :3]).mean() < 1.5 and tuple(o[1][500, 700]) == (0, 0, 255, 255); print('OK')
