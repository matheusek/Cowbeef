# Teste de candidatos de triagem contra teste manual real

Data: 2026-07-09

## Objetivo

Medir, contra um teste manual real (nao os 79 conflitos sem gabarito confirmado), se e possivel melhorar a segregacao `CE/CD/CV/SC` treinando no dataset corrigido `Separação de Carcaças - CE_CD_CV_SC_2`, sem instalar bibliotecas novas na CVU300 (inferencia continua sendo `numpy` puro a partir de um `.npz`).

## Dados

Treino:

`banco de dados/Separação de Carcaças - CE_CD_CV_SC_2` (nomes renomeados neste mesmo dia para `CD_0001.png`, `CE_0001.png`, `CV_0001.png`, `SC_0001.png`).

- CD: 395, CE: 353, CV: 406, SC: 350 (total 1.504)

Teste (gabarito real, classificado manualmente por Matheus):

`banco de dados/Teste Manual Segregacao 2026-07-09/amostra_NNN<classe>.ext`

- Amostra original: 200 imagens novas de `09-06 - OK` e `11-06 - OK`, sem sobreposicao com o treino, embaralhadas e com nome cego.
- Reforco manual de CV: +20 imagens (`amostra_201cv` a `amostra_220cv`), separadas a mao pelo Matheus a partir de fotos antigas de abril, tambem sem sobreposicao com o treino.
- 6 imagens do lote original foram descartadas por Matheus durante a classificacao.
- Total classificado: 214 imagens — CD: 85, CE: 108, CV: 21, SC: 0 (o teste nao tem exemplo de SC).
- Correcao pos-avaliacao: `amostra_019` estava rotulada como `CD` na primeira rodada; Matheus corrigiu para `CE` (nome original ja indicava `CE`). Todos os numeros abaixo ja refletem essa correcao.

Gabarito oculto (rastreio pra origem de cada imagem, nao usado na inferencia): `resultados/teste_manual_segregacao_2026-07-09/mapa_verdade_oculta.csv`.

## Metodo

Script: `scripts/testar_candidatos_triagem_teste_manual_2026-07-09.py`

- Reaproveita `estudar_melhorias_triagem_4classes_s6.py` (features) e `testar_treinadores_triagem_4classes_s6.py` (treinadores), so trocando a fonte de treino para `_2` e usando o teste manual real em vez de splits internos.
- Variantes de feature: `baseline`, `baseline_norm`, `baseline_shape`, `baseline_norm_shape`.
- Treinadores: `sgd_log_loss` (o mesmo tipo da runtime atual), `logreg_lbfgs` (`C=0.3/1.0/3.0`), `linear_svc_c1`, `ridge`.
- Seeds: 42, 999, 7 (checagem de estabilidade).
- Todos treinados no dataset `_2` inteiro (sem split, porque o teste manual ja e um conjunto real e independente).

## Resultado: modelo atual da runtime (sem retreinar)

Rodando o `.npz` que esta em producao hoje (`prima_triagem_carcaca_4classes_sgd_runtime.npz`) contra o teste manual:

- Sem guardas: 95.8% (205/214)
- Com guardas: 97.2% (208/214)

Erros com guardas: 5 `CE` previstos como `CV`, 1 `CD` previsto como `CV`.

## Resultado: candidatos treinados no dataset `_2`

22 das 24 combinacoes de feature x treinador chegaram a **100% (214/214)**, com resultado **identico entre as 3 seeds** (min = media = max), ou seja, estavel — diferente da instabilidade por seed observada nos estudos anteriores com o dataset antigo.

Nenhuma dessas 22 combinacoes cometeu o erro critico `CE/CD -> CV`.

As duas excecoes (`ridge` com `baseline` e com `baseline_shape`) ficaram levemente abaixo de 100%, com 1 erro critico `CE/CD -> CV` — consistente com o estudo anterior, que ja apontava `ridge` como mais agressivo/instavel.

(Na primeira rodada, antes da correcao de `amostra_019` de `CD` para `CE`, essas mesmas 22 combinacoes ficavam em 99.53% (213/214), com o unico erro sendo justamente essa imagem — que era um problema de rotulo, nao do modelo.)

## Leitura

O ganho principal veio do dataset corrigido (`_2`, renomeado e sem mistura de nomes), nao de features extras. A feature `baseline` (identica a que ja roda na runtime hoje) ja e suficiente: nao precisou de normalizacao por percentil nem features de silhueta.

Isso quer dizer que da pra melhorar a triagem so retreinando com os dados corretos, sem mudar `extract_triagem_feature` na runtime.

## Candidato exportado

Script: `scripts/exportar_triagem_baseline_logreg_candidate_2026-07-09.py`

`models/prima_triagem_carcaca_4classes_logreg_baseline_candidate.npz`

- Feature: `baseline` (mesma da runtime, resize `28x64`, `hist_bins=12`)
- Treinador: `LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs")`, seed 42
- Treinado nas 1.504 imagens de `Separação de Carcaças - CE_CD_CV_SC_2`
- Verificado carregando o `.npz` salvo e replicando exatamente a matematica de `predict_triagem_model` da runtime: 214/214 (100%) no teste manual, apos a correcao de `amostra_019`.

Escolhi `LogisticRegression` em vez de `SGD` (que empatou em acuracia) porque e determinístico e bate com a recomendacao dos estudos anteriores (24-26/06) de evitar depender do `SGD` como decisao final.

## Cuidado / limite deste teste

- O teste manual **nao tem nenhum exemplo de `SC`** (0 imagens). A fronteira `SC` vs. carcaca nao foi validada aqui — continua dependendo so do dataset de treino e das guardas da runtime.
- O candidato ainda **nao foi promovido** para a runtime. E so um `.npz` candidato ao lado do atual, pronto pra smoke test.

## Proximo passo sugerido

1. Rodar o candidato lado a lado com a runtime atual num smoke test real (mesma logica de guardas), antes de qualquer troca.
2. Se quiser fechar a lacuna de `SC` no teste manual, separar tambem uma amostra real de `SC` (carcaca ausente/vazia) pra validar essa fronteira.
