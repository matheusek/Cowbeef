w# Especificacao do Fluxo Completo da CVU300

Salvo em 2026-04-07.

## Objetivo

Definir de ponta a ponta como a runtime da CVU300 deve funcionar quando houver:

- deteccao de `SC` (`sem carcaca`)
- deteccao de `CV` (`carcaca virada`)
- deteccao de `CE` (`carcaca esquerda`)
- deteccao de `CD` (`carcaca direita`)

Esta especificacao separa claramente:

- triagem da cena
- orientacao da peca
- segmentacao visual
- classificacao de gordura
- nomenclatura de arquivos
- saidas Modbus
- CSV
- imagens audit/original

## Motivacao

O fluxo antigo mistura orientacao e classificacao de gordura no mesmo pipeline visual.

Com a mudanca de formato das imagens, a orientacao precisa ser reconsiderada antes de virar regra operacional.

O objetivo do novo desenho e:

- identificar cedo quando nao existe carcaca
- identificar cedo quando a carcaca esta virada
- evitar processamento pesado desnecessario
- evitar classificar gordura em casos que nao devem ser classificados
- manter rastreabilidade consistente em audit, CSV e Modbus

## Conceitos

### Triagem

Triagem e a primeira decisao da runtime sobre o frame.

As saidas desejadas do modelo de triagem sao:

- `SC`
- `CV`
- `CE`
- `CD`

Significado:

- `SC`: nao ha carcaca valida no frame, ou ha qualquer coisa que nao seja carcaca util
- `CV`: ha carcaca, mas ela esta virada e nao deve entrar em classificacao de gordura
- `CE`: ha carcaca valida esquerda
- `CD`: ha carcaca valida direita

### Classificacao de gordura

Classificacao de gordura e uma etapa posterior. Ela so deve acontecer quando a triagem liberar o frame para classificacao anatomica.

As classes de gordura atuais do classificador R1 sao:

- `01-Ausente`
- `02-Escassa`
- `03-Escassa Mais`
- `04-Mediana`
- `05-Uniforme`
- `06-Excessiva`
- `07-Nao Identificada`
- `08-Sem Classificacao`

### Separacao correta

`SC`, `CV`, `CE` e `CD` nao sao classes de gordura.

Eles sao estados de triagem/orientacao.

As classes `01..08` sao a saida final operacional.

## Fluxo Geral Proposto

```text
Frame da camera
  -> modelo de triagem 4 classes
    -> SC
    -> CV
    -> CE
    -> CD

SC
  -> Classe 08
  -> zera gordura/ROIs
  -> salva audit de sem classificacao
  -> grava CSV
  -> publica Modbus

CV
  -> Classe 07
  -> zera gordura/ROIs
  -> salva audit de nao identificada
  -> grava CSV
  -> publica Modbus

CE ou CD
  -> segmenta carcaca
  -> segmenta gordura
  -> calcula total/lados/ROIs
  -> roda classificador de gordura
  -> gera classe 01..06
  -> salva audit/original
  -> grava CSV
  -> publica Modbus
```

## Fluxo Detalhado

### Etapa 1: Captura

A runtime recebe:

- `frame_bgr`
- `frameid`
- `timestamp`

Esses tres itens continuam existindo independentemente da classe final.

### Etapa 2: Triagem

O primeiro processamento real da runtime deve ser o modelo de triagem.

Entrada:

- frame da camera no formato atual de producao

Saida:

- `triagem_sigla` em `{SC, CV, CE, CD}`

Observacao importante:

- como o formato da imagem mudou, esse modelo de triagem/orientacao precisa ser retreinado antes de ser promovido a producao

### Etapa 3: Decisao de Ramo

#### Ramo SC

Quando a triagem retornar `SC`:

- o frame e considerado `sem carcaca`
- o pipeline pesado deve parar ali
- nao segmenta carcaca
- nao segmenta gordura
- nao calcula lados
- nao calcula ROIs
- nao roda classificador de gordura

Saida final:

- `classe_num = 8`
- `classe_texto = Sem_Classificacao`

#### Ramo CV

Quando a triagem retornar `CV`:

- existe carcaca
- mas a carcaca esta virada
- a peca nao deve entrar em classificacao de gordura

Pipeline:

- nao segmenta gordura
- nao roda classificador de gordura
- idealmente tambem nao faz calculos de ROIs

Saida final:

- `classe_num = 7`
- `classe_texto = Nao_Identificada`

#### Ramo CE ou CD

Quando a triagem retornar `CE` ou `CD`:

- a peca segue para o pipeline normal

Pipeline:

- segmenta carcaca
- segmenta gordura
- calcula gordura total
- calcula gordura esquerda
- calcula gordura direita
- calcula `roi_1..roi_4`
- roda classificador por ROI/lados

Saida final:

- classe entre `01` e `06`

## O que acontece em cada ramo

### Caso 1: SC

Interpretacao:

- nao ha carcaca
- ou existe algo no frame, mas nao e uma carcaca valida para o processo

Decisao operacional:

- `Classe 08`
- texto: `Sem_Classificacao`

Processamentos pulados:

- segmentacao de carcaca
- segmentacao de gordura
- calculo de lados
- calculo de ROIs
- classificacao de gordura

Campos numericos:

- todos zerados

### Caso 2: CV

Interpretacao:

- ha carcaca
- mas a peca esta virada

Decisao operacional:

- `Classe 07`
- texto: `Nao_Identificada`

Processamentos pulados:

- segmentacao de gordura
- calculo de gordura total
- calculo de gordura por lado
- calculo de ROIs
- classificador de gordura

Campos numericos:

- todos zerados

### Caso 3: CE

Interpretacao:

- ha carcaca valida
- lado esquerdo identificado

Decisao operacional:

- roda o pipeline normal
- ao final, pode sair `01..06`

### Caso 4: CD

Interpretacao:

- ha carcaca valida
- lado direito identificado

Decisao operacional:

- roda o pipeline normal
- ao final, pode sair `01..06`

## Classificador de Gordura

O classificador de gordura so roda em `CE` e `CD`.

Ele usa:

- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int`
- `roi_2_int`
- `roi_3_int`
- `roi_4_int`
- `roi_1_esquerda_int`
- `roi_2_esquerda_int`
- `roi_3_esquerda_int`
- `roi_4_esquerda_int`
- `roi_1_direita_int`
- `roi_2_direita_int`
- `roi_3_direita_int`
- `roi_4_direita_int`
- orientacao `CE` ou `CD`

## Regra das Classes 01..08

### Classe 01

- `Ausente`

### Classe 02

- `Escassa`

### Classe 03

- `Escassa Mais`

### Classe 04

- `Mediana`

### Classe 05

- `Uniforme`

### Classe 06

- `Excessiva`

### Classe 07

- `Nao_Identificada`
- usar para `CV`

### Classe 08

- `Sem_Classificacao`
- usar para `SC`

## Como o Classificador R1 Decide 01..06

O classificador nao usa apenas `gordura_total`.

Ele:

1. normaliza as ROIs conforme a orientacao
2. monta um `score_gordura`
3. mede desvio entre ROIs
4. mede assimetria entre lados
5. mede inconsistencias entre total, lados e ROIs
6. decide a classe

### Pesos das ROIs

- `ROI 1 = 0.35`
- `ROI 2 = 0.25`
- `ROI 3 = 0.25`
- `ROI 4 = 0.15`

### Pesos dos lados

- lado prioritario = `0.70`
- lado secundario = `0.30`

### Normalizacao por orientacao

#### CE

- usa `70%` do lado esquerdo e `30%` do direito em cada ROI

#### CD

- usa `70%` do lado direito e `30%` do esquerdo em cada ROI

#### CV

- no classificador antigo fazia media esquerda/direita
- no fluxo novo isso nao deve mais acontecer, porque `CV` nao entra no classificador

### Score de gordura

```text
score_gordura =
  roi_1_norm * 0.35 +
  roi_2_norm * 0.25 +
  roi_3_norm * 0.25 +
  roi_4_norm * 0.15
```

### Limiar atual do R1

- `lim_ausente_total = 2.0`
- `lim_ausente_roi = 3.0`
- `lim_escassa = 6.0`
- `lim_escassa_mais = 10.0`
- `lim_mediana = 18.0`
- `lim_uniforme = 26.0`
- `lim_excessiva_roi = 35.0`
- `lim_excessiva_tot = 26.0`

### Regras resumidas

- dados inconsistentes -> `07`
- total muito baixo e todas as ROIs muito baixas -> `01`
- total/score/ROI muito altos -> `06`
- score alto com distribuicao muito regular -> `05`
- score entre `10` e `18` -> `04`
- score entre `6` e `10` -> `03`
- score abaixo de `6` -> `02`

Observacao:

- com a nova segmentacao de gordura, esses thresholds provavelmente precisam de recalibracao
- a implementacao foi portada para teste e bateu `22/22` com o classificador R1 antigo
- isso valida a logica, nao os thresholds

## Saidas Modbus

### Campos que ja existem

- `tempo_analise_ms`
- `orientacao_int`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int`
- `roi_2_int`
- `roi_3_int`
- `roi_4_int`
- `roi_1_esquerda_int`
- `roi_2_esquerda_int`
- `roi_3_esquerda_int`
- `roi_4_esquerda_int`
- `roi_1_direita_int`
- `roi_2_direita_int`
- `roi_3_direita_int`
- `roi_4_direita_int`

### Campos recomendados para acrescentar

- `classe_num`
- opcional: `triagem_int`

Sugestao para `triagem_int`:

- `0 = SC`
- `1 = CE`
- `2 = CD`
- `3 = CV`

### Regras por caso

#### SC

- `triagem_int = 0`
- `orientacao_int = 0` ou manter separado de `triagem_int`
- `classe_num = 8`
- todos os campos de gordura = `0`
- todos os campos de ROI = `0`

#### CV

- `triagem_int = 3`
- `orientacao_int = 3`
- `classe_num = 7`
- todos os campos de gordura = `0`
- todos os campos de ROI = `0`

#### CE

- `triagem_int = 1`
- `orientacao_int = 1`
- `classe_num = 1..6`
- gordura e ROIs calculados normalmente

#### CD

- `triagem_int = 2`
- `orientacao_int = 2`
- `classe_num = 1..6`
- gordura e ROIs calculados normalmente

## Nome dos Arquivos

Sugestao de padrao:

```text
{timestamp}-{triagem_sigla}-{tipo}.png
```

ou, quando houver classe final:

```text
{timestamp}-{triagem_sigla}-{tipo}_{sufixo}.png
```

### Regra para `SC`

Audit:

```text
2026-04-06-06-33-30-315598-SC-AUDIT_SEM_CLASSIFICACAO.png
```

### Regra para `CV`

Audit:

```text
2026-04-06-06-33-30-315598-CV-AUDIT_NAO_IDENTIFICADA.png
```

### Regra para `CE` ou `CD`

Exemplo:

```text
2026-04-06-06-33-30-315598-CE-AUDIT_MEDIANA.png
2026-04-06-06-33-30-315598-CD-AUDIT_ESCASSA.png
2026-04-06-06-33-30-315598-CE-AUDIT_EXCESSIVA.png
```

### Normalizacao do sufixo da classe

- `01-Ausente` -> `AUSENTE`
- `02-Escassa` -> `ESCASSA`
- `03-Escassa Mais` -> `ESCASSA_MAIS`
- `04-Mediana` -> `MEDIANA`
- `05-Uniforme` -> `UNIFORME`
- `06-Excessiva` -> `EXCESSIVA`
- `07-Nao_Identificada` -> `NAO_IDENTIFICADA`
- `08-Sem_Classificacao` -> `SEM_CLASSIFICACAO`

## Quais Imagens Devem Ser Salvas

As flags de automacao continuam:

- `habilita_save_img_orig_int`
- `habilita_save_img_audit_int`

### Regra para `habilita_save_img_orig_int`

Se `1`:

- salvar a imagem original do frame final em todos os casos
- vale para `SC`
- vale para `CV`
- vale para `CE/CD`

### Regra para `habilita_save_img_audit_int`

Se `1`:

- salvar audit em todos os casos

#### Audit para `SC`

O audit deve ser simples:

- texto de `SEM_CLASSIFICACAO`
- sem overlay de gordura
- sem ROIs
- sem percentuais

Opcional:

- borda/legenda discreta indicando que nao ha carcaca valida

#### Audit para `CV`

O audit deve ser simples:

- texto de `NAO_IDENTIFICADA`
- sem overlay de gordura
- sem ROIs
- sem percentuais

Opcional:

- exibir apenas a triagem `CV`

#### Audit para `CE/CD`

O audit deve ser completo:

- overlay da gordura
- contorno da carcaca
- linha central
- ROIs
- percentuais
- orientacao
- classe final

## CSV

O CSV diario deve continuar sendo uma linha por frame final, quando:

- `habilita_save_log_csv_int = 1`

### Regra de gravacao

O CSV deve ser gravado em todos os ramos:

- `SC`
- `CV`
- `CE`
- `CD`

### Campos minimos recomendados

- `timestamp`
- `arquivo_original`
- `arquivo_audit`
- `triagem_sigla`
- `orientacao_sigla`
- `classe_num`
- `classe_texto`
- `motivo_fluxo`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int`
- `roi_2_int`
- `roi_3_int`
- `roi_4_int`
- `tempo_analise_ms`

### Valor de `motivo_fluxo`

Sugestao:

- `sem_carcaca`
- `carcaca_virada`
- `classificacao_normal`

### Regras de valores por ramo

#### CSV para `SC`

- `triagem_sigla = SC`
- `orientacao_sigla = SC`
- `classe_num = 8`
- `classe_texto = Sem_Classificacao`
- `motivo_fluxo = sem_carcaca`
- gordura e ROIs = `0`

#### CSV para `CV`

- `triagem_sigla = CV`
- `orientacao_sigla = CV`
- `classe_num = 7`
- `classe_texto = Nao_Identificada`
- `motivo_fluxo = carcaca_virada`
- gordura e ROIs = `0`

#### CSV para `CE/CD`

- `triagem_sigla = CE` ou `CD`
- `orientacao_sigla = CE` ou `CD`
- `classe_num = 1..6`
- `classe_texto = classe final`
- `motivo_fluxo = classificacao_normal`
- gordura e ROIs preenchidos normalmente

## FTP

As regras existentes continuam:

- se `habilita_send_ftp_int = 1`, enviar apenas os arquivos que foram efetivamente gerados

Logo:

- se original foi salvo, pode enviar original
- se audit foi salvo, pode enviar audit
- se CSV foi salvo, pode enviar CSV

Isso vale para:

- `SC`
- `CV`
- `CE/CD`

## Exemplos de Saida

### Exemplo 1: Frame sem carcaca

Triagem:

- `SC`

Decisao:

- `classe_num = 8`
- `classe_texto = Sem_Classificacao`

Modbus:

- `classe_num = 8`
- `gordura_total_int = 0`
- `gordura_esquerda_int = 0`
- `gordura_direita_int = 0`
- `roi_* = 0`

Audit:

```text
2026-04-06-06-33-30-315598-SC-AUDIT_SEM_CLASSIFICACAO.png
```

CSV:

```text
triagem_sigla=SC
classe_num=8
classe_texto=Sem_Classificacao
motivo_fluxo=sem_carcaca
```

### Exemplo 2: Carcaca virada

Triagem:

- `CV`

Decisao:

- `classe_num = 7`
- `classe_texto = Nao_Identificada`

Modbus:

- `classe_num = 7`
- gordura e ROIs zerados

Audit:

```text
2026-04-06-06-33-30-315598-CV-AUDIT_NAO_IDENTIFICADA.png
```

CSV:

```text
triagem_sigla=CV
classe_num=7
classe_texto=Nao_Identificada
motivo_fluxo=carcaca_virada
```

### Exemplo 3: Carcaca esquerda classificada

Triagem:

- `CE`

Processamento:

- segmenta carcaca
- segmenta gordura
- calcula total/lados/ROIs
- roda classificador

Saida:

- `classe_num = 4`
- `classe_texto = Mediana`

Audit:

```text
2026-04-06-06-33-30-315598-CE-AUDIT_MEDIANA.png
```

CSV:

```text
triagem_sigla=CE
classe_num=4
classe_texto=Mediana
motivo_fluxo=classificacao_normal
gordura_total_int=17
roi_1_int=15
roi_2_int=18
roi_3_int=16
roi_4_int=14
```

### Exemplo 4: Carcaca direita classificada

Triagem:

- `CD`

Saida:

- `classe_num = 2`
- `classe_texto = Escassa`

Audit:

```text
2026-04-06-06-33-30-315598-CD-AUDIT_ESCASSA.png
```

## Pontos Abertos

### 1. Treinamento do modelo

Como o formato da imagem mudou, o modelo de triagem/orientacao precisa ser treinado de novo.

Classes do treino sugeridas:

- `SC`
- `CV`
- `CE`
- `CD`

### 2. `SC` em `orientacao_int`

Definir se:

- `orientacao_int` aceitara `0` para `SC`

ou se:

- `SC` ficara apenas em um novo campo `triagem_int`

### 3. Nome final do audit de `SC`

Sugestao desta especificacao:

- `AUDIT_SEM_CLASSIFICACAO`

Se o Nelson quiser outro texto, esse ponto deve ser fechado antes da implementacao final.

### 4. Original em `SC/CV`

Esta especificacao assume:

- salva original se a flag mandar, mesmo em `SC` e `CV`

Se houver preferencia operacional diferente, isso precisa ser definido.

## Recomendacao de Implementacao

Ordem recomendada:

1. treinar o modelo de triagem `SC/CV/CE/CD`
2. validar o modelo no novo formato de imagem
3. implementar o desvio operacional:
   - `SC -> 08`
   - `CV -> 07`
   - `CE/CD -> pipeline normal`
4. portar o classificador para a runtime
5. fechar a nomenclatura exata dos arquivos audit
6. validar CSV, Modbus e FTP ponta a ponta

## Resumo Final

O desenho desejado para a CVU300 e:

- `SC` = sem carcaca = `Classe 08`
- `CV` = carcaca virada = `Classe 07`
- `CE` e `CD` = pipeline normal de gordura e classe `01..06`

Isso reduz erro operacional, evita processamento desnecessario e organiza melhor o comportamento da runtime.
