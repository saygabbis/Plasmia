# Plano do Plasmia (23/12/2026)

O Plasmia é um fork do See-through. As peças são as do modelo, sem retoque. O nosso trabalho é a plataforma que controla os dois modelos.

Regra que vale sempre: nada mexe nas peças sem a pessoa pedir. O teste `teste_puro.py` confere que a camada entregue é igual à do modelo, pixel por pixel.

## Como funciona
1. `motor.py` roda o v0.0.2, o v0.0.1 ou os dois, com a profundidade, a ordem e a divisão esquerda/direita do código oficial.
2. `servidor.py` põe cada resultado numa aba (`Plasmia.entrega`).
3. `guia.py` põe as marcas dentro da geração: em cada passo, a previsão da peça marcada recebe o desenho original, e as outras peças que copiaram aquele pedaço ficam vazias ali. O que está escondido por baixo não é tocado.
4. `pedido.py` entende nomes e frases em português; `edita.py` faz os pedidos da barra e do lápis.
5. `editor.html` é a página. `ia.py`, `fatia.py`, `arruma.py` e `olhos.py` servem aos botões de edição.

## Tirado do recorte em 23/12/2026
A mistura dos dois modelos, as três rodadas, a correção de cor, a íris inteira e o completar automático pioravam as peças. Está no histórico do Git, até o commit 6c2daf3.

## Como a gente trabalha
1. O pedido vira uma mudança na plataforma, nunca um retoque escondido nas peças.
2. Testes com motor de mentira no PC (`testes/roda_testes.sh`).
3. Prova com as IAs de verdade, sempre ao lado do recorte sem marca, olhando peça por peça.
4. Branch `em-teste` primeiro; `main` só depois da prova.

## Falta
- Ver na placa o que está “Em teste” no `NOVIDADES.md`.
- Saia gerada pelo lápis: a parte nova parece uma segunda camada. Ideia: pedir a continuação com a borda de baixo dentro da área redesenhada.
- “Faltou a clara do olho” quando ela já existe cria uma peça a mais. Ideia: avisar que já existe.
- Treino do modelo: só depois de avisar o custo.
