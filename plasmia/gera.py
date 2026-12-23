"""python gera.py SAIDA.ipynb"""
import base64, json, os, sys
ARQ = [f for f in ('motor.py', 'editor.html', 'arruma.py', 'fatia.py', 'guia.py', 'pedido.py', 'edita.py', 'servidor.py', 'nomes.py', 'olhos.py', 'ia.py') if os.path.exists(f)]
cod = '\n'.join("open(M + '/%s', 'wb').write(base64.b64decode('%s'))" % (f, base64.b64encode((open(f, 'rb').read() if f.endswith('.pt') else open(f, 'rb').read().replace(b'\r\n', b'\n'))).decode() ) for f in ARQ)
C1 = r'''#@title 1. Ligar (uma vez por sessão, uns 4 minutos) { display-mode: "form" }
import subprocess, os, base64
if subprocess.run('nvidia-smi', shell=True, capture_output=True).returncode:
    raise SystemExit('Sem placa de vídeo. Vá em Runtime > Change runtime type > G4 (ou H100), e rode de novo.')
D = '/content/see-through'; M = '/content/plasmia/app'; os.makedirs(D, exist_ok=True); os.makedirs(M, exist_ok=True)
@@COD@@
open('/content/instala.sh', 'w').write(r"""
set -e
cd /content/see-through
[ -d repo ] || git clone -q https://github.com/shitagaki-lab/see-through.git repo
git -C repo checkout -q fc4440db7c076518e313f378e28b1504e9886a95
command -v uv >/dev/null || pip install -q uv
echo '1/3 bibliotecas...'
uv venv -q --allow-existing --python 3.12 venv
uv pip install -q --python venv/bin/python torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
grep -v -E '^(convnext_perceptual_loss|lpips|PyQt6|PyQt6-Qt6|qtpy|ipykernel|pytest)' repo/requirements.txt | sed 's#^-e ./common#-e ./repo/common#; s#^-e ./annotators#-e ./repo/annotators#' > req.txt
uv pip install -q --python venv/bin/python -r req.txt
uv pip install -q --python venv/bin/python --no-deps spandrel==0.4.1
pip install -q psd-tools==1.28.0 diffusers==0.43.0 accelerate==1.16.0 timm einops kornia
rm -rf repo/assets; cp -r repo/common/assets repo/assets
echo '2/3 modelos...'
export HF_HOME=$PWD/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1
(nohup venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('layerdifforg/seethroughv0.0.1_layerdiff3d')" > /content/baixa_artigo.log 2>&1 &)      # o modelo do artigo entra como mais uma rodada
venv/bin/python -c "
from huggingface_hub import snapshot_download as s
s('layerdifforg/seethroughv0.0.2_layerdiff3d'); s('24yearsold/seethroughv0.0.1_marigold'); s('skytnt/anime-seg', allow_patterns=['isnetis.ckpt'])" 2>&1 | grep -v HF_TOKEN || true
echo '3/3 IAs de contorno, busca e preenchimento...'
HF_HOME=/content/hf python3 -c "
from huggingface_hub import snapshot_download as s
for m in ('facebook/sam2.1-hiera-large', 'IDEA-Research/grounding-dino-base', 'SmilingWolf/wd-eva02-large-tagger-v3', 'black-forest-labs/FLUX.2-klein-4B'): s(m, ignore_patterns=['*.pt', '*.bin', '*.gguf', '*.onnx', '*.msgpack', 'flux-2-klein*.safetensors'])" 2>&1 | grep -v HF_TOKEN || true
# a IA que melhor completa o escondido e grande (60 GB): baixa por tras enquanto voce ja usa a pagina
(HF_HOME=/content/hf nohup python3 -c "
from huggingface_hub import snapshot_download as s, hf_hub_download as h
h('lightx2v/Qwen-Image-Edit-2511-Lightning', 'Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors'); s('Qwen/Qwen-Image-Edit-2511')" > /content/baixa_qwen.log 2>&1 &)
echo "PRONTO em $SECONDS s"
""")
p = subprocess.Popen(['bash', '/content/instala.sh'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for l in p.stdout: print(l, end='')
if p.wait(): raise SystemExit('DEU ERRO: veja acima.')
'''.replace('@@COD@@', cod)
C2 = r'''#@title 2. Abrir o Plasmia { display-mode: "form" }
guardar_no_drive = False #@param {type:"boolean"}
import os, sys, secrets
if not globals().get('mg'):
    sys.path.insert(0, '/content/plasmia/app'); import servidor
    def chave():                                               # SAM 3: so liga se voce puser o HF_TOKEN nos Secrets do Colab
        try: from google.colab import userdata; return dict(HF_TOKEN=userdata.get('HF_TOKEN'))
        except Exception: return {}
    D = '/content/see-through'; env = dict(os.environ, HF_HOME=D + '/hf_cache', TORCH_HOME=D + '/torch_cache', MPLBACKEND='agg')
    mg = servidor.Plasmia('/content/plasmia/abas', [D + '/venv/bin/python', '/content/plasmia/app/motor.py'], env, motores=1, ajuda=['python3', '/content/plasmia/app/ia.py'], env_ajuda=dict(os.environ, HF_HOME='/content/hf', **chave()))
    senha = secrets.token_urlsafe(6); app = servidor.pagina(mg, senha, share=True)
if guardar_no_drive and not mg.guarda:                         # o Google pede a sua autorizacao
    from google.colab import drive; drive.mount('/content/drive'); mg.guardar_em('/content/drive/MyDrive/Plasmia/exemplos')
from IPython.display import HTML, display
display(HTML(f'<p style="font-size:20px"><a href="{app.share_url}" target="_blank">Abrir o Plasmia</a></p><p style="font-size:16px">Usuário: <b>plasmia</b> &nbsp; Senha desta sessão: <b>{senha}</b><br>{app.share_url}</p>'))
'''
C3 = r'''#@title 3. Deixar ligado (desliga sozinho depois de 1 hora sem uso) { display-mode: "form" }
import time
from google.colab import runtime
while time.time() - mg.uso < 3600 or mg.fila or mg.atual: time.sleep(20)
runtime.unassign()
'''
co = lambda s: {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [], "source": s}
cs = [{"cell_type": "markdown", "metadata": {}, "source": "# Plasmia\nImagem de personagem → camadas → editor → PSD. Usa o [See-through](https://github.com/shitagaki-lab/see-through) por dentro.\n\n**Runtime > Run all**, espere uns 5 minutos e clique em **Abrir o Plasmia**. O link funciona em qualquer aparelho enquanto estiver ligado.\n\nO Colab apaga tudo ao desligar: use **Salvar projeto** no editor pra continuar outro dia, ou marque **guardar_no_drive** na célula 2 pra copiar as abas e as suas correções pro Drive.\n\n**SAM 3 (opcional):** na chave da barra esquerda do Colab (Secrets), crie `HF_TOKEN` com um token de leitura do Hugging Face e ligue o acesso deste caderno. Sem ele, a busca usa Grounding DINO + SAM 2.1.\n\nPra desligar antes: **Runtime > Disconnect and delete runtime**."}, co(C1), co(C2), co(C3)]
json.dump({"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "G4", "machine_shape": "hm"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cs}, open(sys.argv[1], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

if len(sys.argv) > 2:                                          # uma celula so, pra subir ao lado de uma sessao ja ligada
    i, f = C1.index("M = '/content/plasmia/app'"), C1.index("open('/content/instala.sh'")
    open(sys.argv[2], 'w', encoding='utf-8').write("import os, base64, subprocess\nD = '/content/see-through'; " + C1[i:f] + "subprocess.run('pip install -q psd-tools==1.28.0', shell=True)\n" + C2.split('\n', 1)[1])
