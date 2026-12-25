# Novidades do Plasmia

O Plasmia é um fork do See-through. As peças são as do modelo deles, sem retoque. O que mudou é a plataforma em volta: uma página pra rodar os dois modelos, comparar, editar as camadas e baixar o PSD.

## Em teste (branch `em-teste`)
- **Marcas provadas nos dois modelos**, na A100, em resolução normal. O modelo do artigo passou a receber os nomes das marcas e do texto, e não repete mais a peça marcada (a saia saía duas vezes).
- **Nome escrito que não vira caco.** “Quadril” saía como um risquinho quando a saia já estava em outra peça. Agora o nome vai pra peça que o modelo separou, ou um aviso diz que não achou.
- **“Essa parte é o cinto”** recorta e dá nome ao que foi desenhado, mesmo que o nome não esteja no vocabulário. Antes a IA inventava um cinto.
- **IA de desenho sem ida e volta na memória.** Quando não cabe tudo na placa, uma cópia fixa fica na memória comum. Falta medir com o modelo de verdade.
- **Refazer numa cor escura** pede pra manter traço, dobras e sombra. Falta ver o resultado.
- **O link não cai mais** quando uma célula do Colab é interrompida.

## 23/12/2026, segunda versão: instruir o recorte
- **As marcas guiam o modelo.** O que você marca com pontos ou lápis e dá nome entra na geração do próprio See-through, passo a passo, como certeza. Se você diz que a saia faz parte da roupa de cima, ela sai na roupa de cima. Duas marcas do mesmo tipo (perna esquerda e perna direita) viram duas camadas.
- **Instruções escritas antes do recorte.** Escreva “quadril, perna esquerda e perna direita” e a IA procura cada peça e avisa o modelo.
- **Barra de pedir (Ctrl+Espaço).** Com uma camada selecionada, ou sem nenhuma, escreva o que fazer: “ficou junto esquerda e direita”, “faltou a clara do olho”, “separa em quadril e pernas”, “tira o excesso”.
- **O que faltou vem do próprio See-through.** Ele roda de novo só pra aquela peça.
- **Lápis (B).** Desenhe por alto a forma do que falta, do que sobra ou do que é cada peça. Contorno fechado se enche sozinho.
- **Expandir antes de recortar.** Continua funcionando depois também, e o próximo recorte usa a imagem expandida.
- **Nível de esforço e opções explicadas.** Cada opção diz o que faz. Entraram a força das instruções e o detalhe da profundidade.
- **Corrigido:** a opção “Tirar o fundo antes” não fazia nada.
- Sem marca e sem texto, o recorte continua igual ao do modelo, pixel por pixel.

## 23/12/2026
- **Peças puras.** O recorte entrega as camadas exatamente como o See-through fez. A versão anterior misturava pedaços dos modelos, repintava e completava sozinha, e as peças saíam piores que as originais. Isso saiu.
- **Escolha do modelo.** O atual (v0.0.2), o do artigo (v0.0.1) ou os dois. Com os dois, cada um abre numa aba, pra comparar lado a lado.
- **Painel mais simples.** Modelo, fundo, esquerda e direita, resolução, passos e semente.
- **Edição só quando você pede.** Dividir em partes, completar, refazer, mechas, franja e laterais continuam nos botões. Nenhum roda sozinho.
- **PSD como entrada.** Um PSD abre com as camadas dele.

## Plataforma
- Abas com fila, desfazer e refazer, rascunho rápido e projeto que dá pra salvar e abrir outro dia.
- Unir, dividir, mover pedaço, renomear e apagar camadas. Baixa em PSD ou PNGs.
- Um PNG com fundo transparente abre direto como peça.
- Se um dos modelos falhar numa imagem, o resultado do outro continua valendo.
