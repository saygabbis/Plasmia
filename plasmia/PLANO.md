# Plano do Plasmia (22/12/2026)

O Plasmia é um fork do See-through. O modelo é o deles; nós melhoramos o que ele entrega e completamos o que falta. Nada do Magma antigo entra.

Regra que vale sempre: usar as peças do jeito que o See-through produz. Só mexer onde o original erra, e comparar com o original puro antes de aprovar.

## Feito
1. Fork com o histórico do original.
2. Três rodadas (768, 1024, 1280) e escolha da melhor para o corpo e para a cabeça (`escolhe.py`).
3. Montagem que respeita a forma das peças (`arruma.py`).
4. Braços, pernas, botas e sapatos em esquerda e direita. Perna cruzada que sairia em pedaços fica junta.
5. Íris inteira (`olhos.py`).
6. Franja e laterais em separado, pelo botão (`arruma.laterais`).
7. Completar só o que termina em corte seco (`Aba.cortada`).
8. Parte de dentro do chapéu (`Aba.forro`).
9. Bolsa inteira e solta do braço, fone inteiro (`Aba.desgruda`).
10. Mão de trás no braço certo (`Aba.maos`) e lascas na peça dona (`Aba.encaixa`).
11. Dedos escondidos da mão de trás (`Aba.mao_espelho`): vêm da outra mão, espelhada e encaixada por baixo do que a tampa.
12. Pernas cruzadas em duas camadas (`Aba.pernas`), a partir do sapato de cada uma.
13. Fone com as partes dos dois lados (`Aba.agrega`) e mecha presa nos óculos de volta pro cabelo (`Aba.expulsa`).
14. Enfeites do cabelo em camada própria (`Aba.enfeites`): só os que têm cor que não existe no cabelo em volta.
15. Lasca de roupa no braço volta pra roupa (`Aba.raspas`). O que a mão segura não vira mais "sobra do fundo".
16. IA de completar (Qwen) provada com 80 GB de memória, o tamanho da A100: pico de 55 GB.

## Falta
17. Enfeite muito pequeno ou da cor do cabelo ainda fica no cabelo.
18. Perna de trás: a parte tampada pela perna da frente não é desenhada (a IA punha volume que não existe).
19. Treino do modelo: só depois de avisar o custo.
