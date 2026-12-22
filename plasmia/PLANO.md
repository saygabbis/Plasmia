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

## Falta
11. Dedos escondidos da mão de trás da Teto: a IA de apoio desenha uma segunda mão grudada. Precisa de outro caminho (pose da mão ou desenhar por cima).
12. Pernas cruzadas do Rabo em duas camadas: o corte automático parte a perna de trás, então ficam juntas.
13. Óculos: o cristal azul do cabelo ainda sai em dois pedaços, e os óculos levam junto uma tira ciano.
14. Cabelo com os enfeites grudados (estrelas, presilhas pequenas).
15. Treino do modelo: só depois de avisar o custo.
