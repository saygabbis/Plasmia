# Plasmia

Fork do [See-through](https://github.com/shitagaki-lab/see-through) (shitagaki-lab), que separa um desenho de personagem em camadas prontas pra animar.

O modelo e o código de base são os do projeto original, e as peças saem como ele faz. O Plasmia é a plataforma em volta: roda os dois modelos (v0.0.2 e v0.0.1), compara lado a lado, edita as camadas e baixa o PSD.

- Leia-me do projeto original: [README_original.md](README_original.md)
- Licença: Apache 2.0, a mesma do original ([LICENSE](LICENSE))

## Como usar
Abra [`plasmia/Plasmia.ipynb`](plasmia/Plasmia.ipynb) no Google Colab, rode tudo e clique em **Abrir o Plasmia**. Precisa de uma placa com bastante memória: foi testado na G4 (95 GB) e na A100 (80 GB).

O que mudou em relação ao original está em [`plasmia/NOVIDADES.md`](plasmia/NOVIDADES.md), e o que falta em [`plasmia/PLANO.md`](plasmia/PLANO.md).
