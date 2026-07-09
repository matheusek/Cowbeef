# Teste de treinadores para triagem S6 CE/CD/CV/SC

Data: 2026-06-25

## Objetivo

Testar caminhos de melhoria do treino da triagem 4 classes usando apenas modelos exportaveis para inferencia com `numpy` na CVU300.

O treino offline pode usar `sklearn`, mas a CVU300 nao deve precisar instalar bibliotecas novas.

## Base

Dataset confiavel:

`banco de dados/Separação de Carcaças - CE_CD_CV_SC`

Rotulo usado: pasta, nunca nome do arquivo.

Classes:

- `Carcaça SC` -> `SC`
- `Carcaça CE` -> `CE`
- `Carcaça CD` -> `CD`
- `Carcaça CV` -> `CV`

## Variantes de feature

- `baseline`: feature atual da runtime.
- `baseline_norm_shape`: baseline + normalizacao por percentis + features simples de silhueta.

Sem espelhamento.

## Treinadores testados

- `sgd_log_loss`: caminho atual.
- `logreg_lbfgs_c03`: regressao logistica linear, `C=0.3`.
- `logreg_lbfgs_c1`: regressao logistica linear, `C=1.0`.
- `logreg_lbfgs_c3`: regressao logistica linear, `C=3.0`.
- `linear_svc_c1`: SVM linear.
- `ridge`: ridge classifier.

Todos sao modelos lineares com `coef/intercept`, portanto podem ser exportados para `.npz` e inferidos com `numpy`.

## Saidas

Pasta:

`resultados/teste_treinadores_triagem_4classes_s6_2026-06-25/`

Arquivos principais:

- `avaliacao_treinadores_repeated_group_split.csv`
- `resumo_avaliacao_treinadores.csv`
- `predicoes_79_conflitos_treinadores.csv`
- `resumo_predicoes_79_conflitos_treinadores.csv`
- `cruzamento_79_com_revisao_visual_assistente.csv`

Script:

`scripts/testar_treinadores_triagem_4classes_s6.py`

## Resultado interno no banco 350/classe

Todos os treinadores ficaram muito bons no holdout por grupos.

Pontos relevantes:

- `baseline sgd_log_loss`: acc media `0.995353`
- `baseline logreg_lbfgs_c1`: acc media `0.995107`
- `baseline_norm_shape logreg_lbfgs_c1`: acc media `0.992954`
- `baseline_norm_shape ridge`: acc media `0.996792`

Como as metricas internas sao todas altas, elas nao escolhem sozinhas o melhor modelo. A decisao depende dos casos dificeis reais.

## Resultado nas 79 imagens dificeis

As 79 imagens foram aquelas que a S6 atual classificou como `CV`. Elas representam o problema operacional: carcaças tortas/obliquas que podem aparecer na vida real.

Predicoes relevantes:

| Feature | Treinador | Seed | SC | CE | CD | CV |
|---|---|---:|---:|---:|---:|---:|
| baseline | sgd_log_loss | 42 | 0 | 0 | 0 | 79 |
| baseline | sgd_log_loss | 999 | 3 | 41 | 10 | 25 |
| baseline_norm_shape | logreg C=1 | 42 | 0 | 28 | 7 | 44 |
| baseline_norm_shape | logreg C=1 | 999 | 0 | 28 | 7 | 44 |
| baseline_norm_shape | logreg C=3 | 42 | 0 | 29 | 7 | 43 |
| baseline_norm_shape | logreg C=3 | 999 | 0 | 29 | 7 | 43 |
| baseline_norm_shape | ridge | 42 | 0 | 46 | 20 | 13 |
| baseline_norm_shape | ridge | 999 | 0 | 46 | 20 | 13 |

## Leitura

O `SGD` atual e instavel na fronteira dificil:

- com seed `42`, chama as 79 como `CV`;
- com seed `999`, muda para `51` CE/CD, `25` CV e `3` SC.

Isso e ruim para producao: a fronteira depende demais do treinamento.

A regressao logistica foi estavel:

- resultado igual em seed `42` e `999`;
- nao gerou `SC` falso nas 79;
- reduziu o comportamento extremo de mandar tudo para `CV`.

O `ridge` foi ainda mais agressivo contra falso `CV`, mas gerou avisos de matriz mal condicionada durante o treino e pode liberar CV real demais como CE/CD. Por isso nao e minha primeira escolha.

O `LinearSVC` ficou mais conservador e continuou chamando muitos casos como `CV`, alem de treinar mais devagar.

## Recomendacao

Melhor caminho para o proximo candidato:

- Feature: `baseline_norm_shape`
- Treinador: `LogisticRegression`, `lbfgs`, `class_weight=balanced`
- `C=1.0` ou `C=3.0`

Eu escolheria primeiro `C=1.0`, por ser mais conservador.

Esse caminho:

- nao exige instalar nada na CVU300;
- continua exportavel para `.npz`;
- roda na runtime com `numpy`;
- reduz a dependencia instavel do `SGD`;
- evita o extremo de classificar todos os casos dificeis como `CV`.

## Proximo passo seguro

Criar um modelo candidato separado, sem sobrescrever o atual:

`models/prima_triagem_carcaca_4classes_logreg_norm_shape_candidate.npz`

Depois rodar smoke comparativo:

- modelo atual S6;
- candidato logreg;
- banco 350/classe;
- 79 imagens dificeis;
- amostra real de `09-06` e `11-06`.

So depois disso considerar trocar o modelo da runtime.
