import sys,os,time,tempfile
A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A+'/..'); import servidor as S
mg=S.Plasmia(tempfile.mkdtemp()+'/abas',[sys.executable,A+'/falso.py'],env=dict(os.environ,PASSO='.25'),ajuda=[sys.executable,A+'/falso_ia.py'],env_ajuda=dict(os.environ,LENTO='.6')); S.pagina(mg,server_port=7871)
for n,f in(('Gumi',A+'/int/gumi_6817750/src_img.png'),('Columbina',A+'/../columbina_upscale.png')): mg.imagem(open(f,'rb').read(),n+'.png')
print('no ar',flush=True)
while True: time.sleep(9)
