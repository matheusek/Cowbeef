# Estudo de melhorias da triagem S6 CE/CD/CV/SC

Data: 2026-06-25

## Objetivo

Avaliar caminhos de melhoria para a triagem `CE/CD/CV/SC` usando o banco confiavel revisado manualmente:

`banco de dados/Separação de Carcaças - CE_CD_CV_SC`

Sem espelhamento, porque espelhar tambem espelha o fundo/camera e cria um cenario que nao existe na CVU300.

## Base

Contagem do banco:

- `SC`: 350 arquivos, 137 grupos independentes
- `CE`: 350 arquivos, 350 grupos
- `CD`: 350 arquivos, 350 grupos
- `CV`: 350 arquivos, 350 grupos

Observacao: `SC` tem augmentacoes; por isso a avaliacao foi feita por grupos, para evitar vazamento entre treino e teste.

## Variantes testadas

- `baseline`: feature atual da runtime, resize `28x64`, gray/gradientes/bandas/histogramas RGB.
- `baseline_norm`: baseline + versao com normalizacao por percentis de brilho/contraste.
- `baseline_shape`: baseline + features simples de silhueta/forma, sem alterar geometria.
- `baseline_norm_shape`: baseline + normalizacao + silhueta.

Modos:

- `flat`: classificador unico `SC/CE/CD/CV`.
- `hier`: `SC vs carcaca`, depois `CV vs lateral`, depois `CE vs CD`.

## Saidas

Pasta:

`resultados/estudo_melhorias_triagem_4classes_s6_2026-06-25/`

Arquivos principais:

- `dataset_resumo.csv`
- `avaliacao_repeated_group_split.csv`
- `resumo_avaliacao_repeated_group_split.csv`
- `predicoes_79_conflitos_por_candidato.csv`
- `resumo_predicoes_79_conflitos.csv`
- `hard_seed_check_reduzido.csv`

Script:

`scripts/estudar_melhorias_triagem_4classes_s6.py`

## Resultado nos splits internos

Todas as variantes ficaram com acuracia alta no banco confiavel, aproximadamente `99.2%` a `99.5%`.

Isso indica que a acuracia interna nao e suficiente para escolher o melhor caminho. O ponto decisivo e o comportamento nos casos dificeis reais.

Resumo medio em 10 splits por grupo:

- `baseline flat`: acc `0.995353`, `CE/CD -> CV` medio `0.2`
- `baseline hier`: acc `0.993876`, `CE/CD -> CV` medio `0.5`
- `baseline_norm flat`: acc `0.992770`, `CE/CD -> CV` medio `0.2`
- `baseline_norm hier`: acc `0.993110`, `CE/CD -> CV` medio `0.4`
- `baseline_shape flat`: acc `0.995274`, `CE/CD -> CV` medio `0.3`
- `baseline_shape hier`: acc `0.994596`, `CE/CD -> CV` medio `0.5`
- `baseline_norm_shape flat`: acc `0.992118`, `CE/CD -> CV` medio `0.2`
- `baseline_norm_shape hier`: acc `0.994577`, `CE/CD -> CV` medio `0.3`

## Resultado nas 79 imagens dificeis

As 79 imagens nao tem rotulo final confirmado. Elas servem como conjunto operacional dificil: imagens que aparecem na vida real e que a S6 atual chamou de `CV`.

Predicoes treinando em todo o banco confiavel:

| Variante | Modo | SC | CE | CD | CV |
|---|---:|---:|---:|---:|---:|
| baseline | flat | 3 | 41 | 10 | 25 |
| baseline | hier | 0 | 35 | 6 | 38 |
| baseline_norm | flat | 0 | 14 | 3 | 62 |
| baseline_norm | hier | 0 | 13 | 13 | 53 |
| baseline_shape | flat | 0 | 20 | 2 | 57 |
| baseline_shape | hier | 0 | 41 | 12 | 26 |
| baseline_norm_shape | flat | 0 | 26 | 14 | 39 |
| baseline_norm_shape | hier | 0 | 13 | 10 | 56 |

## Checagem de estabilidade por seed

A runtime atual usa o mesmo tipo de modelo `SGDClassifier`.

Na checagem reduzida, o `baseline flat` com seed `42` classificou as 79 imagens dificeis como:

- `CV`: 79
- `CE/CD`: 0
- `SC`: 0

Com seed `999`, usando o mesmo baseline:

- `CV`: 25
- `CE/CD`: 51
- `SC`: 3

Isso mostra que a fronteira do `SGD` atual esta instavel nesses casos dificeis. O problema nao e apenas falta de pre-processamento; o treinamento tambem precisa ficar mais robusto/estavel.

A variante `baseline_norm_shape flat` foi mais equilibrada nessa checagem:

- seed `42`: `CV=44`, `CE/CD=34`, `SC=1`
- seed `999`: `CV=39`, `CE/CD=40`, `SC=0`

## Conclusao

Nao recomendo promover modelo novo ainda.

O melhor caminho tecnico agora e:

1. Manter o banco 350/classe como base confiavel.
2. Adicionar pre-processamento seguro: normalizacao por percentis + features de silhueta, sem espelhamento.
3. Evitar depender do `SGD` atual como decisao final unica, porque ele e sensivel ao seed nos casos de fronteira.
4. Testar um classificador linear mais estavel/deterministico, por exemplo `LogisticRegression` com solver deterministico, ou congelar uma estrategia de ensemble entre seeds.
5. Rotular operacionalmente parte das 79 imagens dificeis como `CE`, `CD`, `CV` ou `EXCLUIR`, porque elas sao exatamente os casos que a CVU300 vai ver.

## Recomendacao pratica

Proximo experimento recomendado:

- usar features `baseline_norm_shape`;
- treinar um modelo linear mais estavel que o `SGD`;
- avaliar contra:
  - splits por grupo do banco 350/classe;
  - as 79 imagens dificeis ja separadas;
  - uma amostra nova de 09/06 e 11/06 rotulada operacionalmente.

So depois disso faz sentido gerar um `.npz` candidato para runtime.
