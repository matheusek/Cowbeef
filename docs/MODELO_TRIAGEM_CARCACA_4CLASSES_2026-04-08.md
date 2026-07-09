# Modelo de Triagem de Carcaca 4 Classes

Salvo em 2026-04-08.

## Objetivo

Modelo inicial de triagem da runtime da CVU300, rodado antes da segmentacao de gordura, com 4 saidas:

- `SC` = sem carcaca
- `CE` = carcaca esquerda
- `CD` = carcaca direita
- `CV` = carcaca virada

## Modelo aprovado

Modelo correto aprovado para a runtime:

- tipo: `SGDClassifier`
- loss: `log_loss`
- class_weight: `balanced`
- inferencia final na runtime por:
  - normalizacao por `mean/scale`
  - produto matricial `coef @ x + intercept`
  - `argmax`

Motivo da escolha:

- funciona bem no dataset atual
- continua leve
- nao exige instalar libs novas na CVU300
- pode ser carregado por `numpy` a partir de um `.npz`

## Modelo que nao ficou como final

O modelo por centroide/cosseno testado antes nao ficou como definitivo.

Motivo:

- pior separacao em cenarios novos de `CV`
- piora dos erros operacionais quando entraram as imagens da pasta `Fotos CV`

## Dataset usado

Base principal:

- `banco de dados/Separação de Carcaças - CE_CD_CV_SC`

Fonte extra usada como `CV`:

- `banco de dados/Fotos CV`

Observacao importante:

- na pasta `Fotos CV`, o nome do arquivo foi ignorado
- todas as imagens dessa pasta foram tratadas como classe `CV`
- o rotulo valido foi o nome da pasta, nao o sufixo do arquivo

## Quantidade de imagens

Total usado no treino final:

- `SC = 119`
- `CE = 350`
- `CD = 350`
- `CV = 420`

Detalhe de `SC`:

- `7` originais
- `112` augmentations

Detalhe de `CV`:

- `319` da pasta `Carcaça CV`
- `101` da pasta `Fotos CV`

## Features usadas

O modelo nao usa mascara da carcaca para decidir a triagem.

Ele trabalha direto na imagem inteira, redimensionada, com:

- grayscale achatado
- gradiente horizontal
- gradiente vertical
- medias por linha
- medias por coluna
- medias de bandas:
  - topo
  - base
  - esquerda
  - direita
- histogramas RGB normalizados

Parametros:

- resize: `28 x 64`
- histogram bins: `12`

## Validacao usada

Foi usado split por grupos de origem, para evitar vazamento entre treino e teste.

Especialmente importante para `SC`, porque essa classe possui augmentations de poucas imagens-base.

## Resultado de referencia

Relatorio final:

- `resultados/triagem_carcaca_4classes_modelo_final_2026-04-08`

Metricas do holdout:

- `test_acc = 0.9959`
- `test_macro_f1 = 0.9964`

Erros criticos de referencia:

- `CE -> CV = 0`
- `CD -> CV = 0`
- `CE -> SC = 0`
- `CD -> SC = 0`
- `CV -> CE/CD = 0`
- `CV -> SC = 0`

No holdout final, o unico erro remanescente foi:

- `CE -> CD = 1`

## Arquivos salvos

Script de treino final:

- `scripts/treinar_modelo_triagem_carcaca_4classes.py`

Modelo final salvo:

- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`

Relatorio:

- `resultados/triagem_carcaca_4classes_modelo_final_2026-04-08/metricas.txt`
- `resultados/triagem_carcaca_4classes_modelo_final_2026-04-08/matriz_confusao_test.csv`
- `resultados/triagem_carcaca_4classes_modelo_final_2026-04-08/predicoes_teste.csv`

## Integracao na runtime

A runtime da CVU300 foi ajustada para usar este modelo antes da gordura.

Fluxo novo:

- `SC` -> `Classe 08`
- `CV` -> `Classe 07`
- `CE/CD` -> segmenta carcaca + gordura + classifica `01..06`

Arquivo da runtime:

- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
