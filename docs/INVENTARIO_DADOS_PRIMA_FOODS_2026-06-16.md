# Inventario de dados Prima Foods

Data: 2026-06-16

Objetivo: separar claramente os bancos de imagem, as rotulacoes manuais e os resultados derivados para apoiar a extracao de features e o treino do novo classificador por zonas dinamicas.

## Bancos principais

### 1. `banco de dados/Abate 18-02-26 - Versão 7C5JT2S4`

- Conteudo: `1136` arquivos
- Tipo: `jpg`
- Uso sugerido: banco base de imagens de abate para estudo visual e extracao de features

### 2. `banco de dados/conferidos_abril_2026`

- Conteudo: `7744` arquivos `png` e `102` arquivos `db`
- Estrutura: dias separados por pasta, por exemplo `21-04 - OK`, `22-04 - OK`, `25-04 - OK`, `28-04 - OK`
- Dentro de cada dia: subpastas por classe manual `01..08`
- Uso sugerido: principal banco supervisionado para treino/validacao por classe final

### 3. `banco de dados/Fotos CV`

- Conteudo: `101` arquivos
- Tipo: `png`
- Uso sugerido: banco de triagem/orientacao, com siglas como `CE`, `CD`, `CV`

### 4. `banco de dados/rotulacao_manual_orientacao_15_2026-03-17`

- Conteudo: `145` arquivos `jpg`, `6` `txt`, `4` `csv`, `3` `md`
- Estrutura: subpastas `lote_extra_30_2026-03-17/imagens`, `lote_focado_atipicos_100_2026-03-17/imagens`, `imagens`
- Uso sugerido: referencia de orientacao manual e material auxiliar de inspeção

### 5. `resultados/base_manual_02_04_2026`

- Conteudo: `2` arquivos
- Uso sugerido: base consolidada/manifesto de imagens manualmente classificadas

## Bancos derivados e estudos

Estes diretorios nao sao fonte primaria; sao saidas de estudo, avaliacao ou auditoria:

- `resultados/`
- `resultados/estudo_4dias_runtime_atual`
- `resultados/estudo_7dias_runtime_atual_2026-05-05`
- `resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd`
- `resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd_features`
- `resultados/zonas_dinamicas_carcaca_2026-06-15*`
- `resultados/zonas_anatomicas7_carcaca_2026-06-15*`
- `resultados/diagnostico_contorno_carcaca_2026-06-15*`
- `resultados/diagnostico_gordura_carcaca_2026-06-16*`

## O que cada grupo deve alimentar

### Triagem

- Fonte: `Fotos CV`
- Saida esperada: `SC`, `CV`, `CE`, `CD`

### Classificacao manual supervisionada

- Fonte: `conferidos_abril_2026`
- Saida esperada: `01..08`

### Extracao anatomica nova

- Fonte: `Abate 18-02-26 - Versão 7C5JT2S4` e dias conferidos
- Saida esperada: features por carcaça, por lado e por zona

### Orientacao

- Fonte: `rotulacao_manual_orientacao_15_2026-03-17`
- Saida esperada: lado/espelhamento e apoio para zonas dinamicas

## Recomendacao de organizacao para o proximo passo

1. Criar um manifesto unico com:
   - caminho da imagem
   - data/dia
   - classe manual
   - sigla `CE/CD/CV/SC`
   - origem do banco
2. Rodar a nova segmentacao so em `CE/CD`
3. Extrair features por zona anatômica
4. Manter `CV` e `SC` fora do classificador de gordura
5. Validar por dia antes de treinar

