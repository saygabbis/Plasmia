# cabelos de tras das 5 imagens reais (vindos da tela do Colab) -> dev/int/real_*.png ; roda o corte e desenha sementes e resultado
import sys, glob, os; sys.path[:0]=['.','dev']; import numpy as np, cv2, arruma as A, teste_penteado as T; from PIL import Image
R={'Teto2':(563,549,132,210,276,286),'Bruxa':(588,740,221,43,161,190),'Rabo':(355,740,119,25,161,197),'Miku2':(455,740,145,46,142,149),'Oculos':(663,740,32,87,251,254)}
def le(n): return np.array(Image.open(f'dev/int/real_{n}.png')),R[n][2:]
if __name__=='__main__':
    if sys.argv[1]=='traz':
        fs=sorted(glob.glob(sys.argv[2]))
        for f,n in zip(fs,sys.argv[3:]):
            q=Image.open(f).convert('RGB').resize((1540,round(1540*Image.open(f).height/Image.open(f).width)),Image.LANCZOS); w,h=R[n][:2]; a=np.array(q); a=np.dstack([a[:h,:w],a[:h,770:770+w,0]]); a[a[...,3]<12]=0; Image.fromarray(a.astype(np.uint8)).save(f'dev/int/real_{n}.png'); print(n,f[-10:],a.shape)
    else:
        o=A.corte_minimo; F=Image.new('RGB',(1520,400*len(sys.argv[1:])),(80,90,110))
        for j,n in enumerate(sys.argv[1:]):
            im,ro=le(n); v=[]
            def esp(M,G,s,t): z=o(M,G,s,t); v.append((M,G,s,t,z[0])); return z
            print(n); A.corte_minimo=esp; T.olha(n,im,ro); A.corte_minimo=o
            for k,(M,G,s,t,z) in enumerate(v): c=np.stack([G*255*M]*3,-1); c[s]=(255,60,60); c[t]=(60,60,255); c[z&~s]=c[z&~s]*.5+np.array([0,120,0]); F.paste(Image.fromarray(c.astype(np.uint8)),(k*380,j*400))
            p=Image.open(f'dev/int/pent_{n}.png'); p.thumbnail((760,400)); F.paste(p,(760,j*400))
        F.save('dev/int/reais.png')
