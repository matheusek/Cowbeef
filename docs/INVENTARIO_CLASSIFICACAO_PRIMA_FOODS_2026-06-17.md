# Inventario de classificacao Prima Foods

Data: 2026-06-17

## Objetivo

Organizar os conjuntos ja catalogados pelo time da Prima Foods para estudo de classificacao de gordura por classe final `01..06`, mantendo `07` e `08` como casos especiais de triagem.

## Fontes principais

### 31-03 - OK

Pasta:
- `banco de dados/31-03 - OK/Direcionamento da Classificação`

Contagem:
- total: `2075`
- `01- Ausente`: `205`
- `02- Escassa`: `817`
- `03- Escassa Mais`: `653`
- `04- Mediana`: `293`
- `05- Uniforme`: `16`
- `06- Excessiva`: `2`
- `07- Não Identificada`: `89`

### 01-04 - OK

Pasta:
- `banco de dados/01-04 - OK/Direcionamento da Classificação`

Contagem:
- total: `1479`
- `01- Ausente`: `152`
- `02- Escassa`: `705`
- `03- Escassa Mais`: `368`
- `04- Mediana`: `187`
- `05- Uniforme`: `5`
- `07- Não Identificada`: `62`

### 02-04 - OK

Pasta:
- `banco de dados/02-04-avaliados/02-04 - OK/Direcionamento da Classificação`

Contagem:
- total: `1687`
- `01- Ausente`: `541`
- `02- Escassa`: `613`
- `03- Escassa Mais`: `333`
- `04- Mediana`: `143`
- `05- Uniforme`: `5`
- `07- Não Identificada`: `52`

### conferidos_abril_2026

Pasta:
- `banco de dados/conferidos_abril_2026`

Contagem:
- total: `7642`
- `01- Ausente`: `1030`
- `02- Escassa`: `1870`
- `03- Escassa Mais`: `1791`
- `04- Mediana`: `1794`
- `05- Uniforme`: `245`
- `06- Excessiva`: `18`
- `07- Não Identificada`: `884`
- `07- Não identificada`: `2`
- `08- Sem Classificação`: `8`

### Amostras 26-03-2026 / 21-04 - OK

Pasta:
- `banco de dados/Amostras 26-03-2026/21-04 - OK`

Contagem:
- total: `2144`
- `01- Ausente`: `251`
- `02- Escassa`: `354`
- `03- Escassa Mais`: `482`
- `04- Mediana`: `641`
- `05- Uniforme`: `105`
- `06- Excessiva`: `5`
- `07- Não Identificada`: `304`
- `07- Não identificada`: `2`

## Bancos auxiliares

### Fotos CV

Pasta:
- `banco de dados/Fotos CV`

Uso:
- triagem/orientacao
- classe `CV`, nao entra no classificador de gordura

### Rotulacao manual de orientacao

Pasta:
- `banco de dados/rotulacao_manual_orientacao_15_2026-03-17`

Uso:
- suporte a orientacao e analise de casos
- nao e base principal de treino de gordura

## Leitura pratica

1. A base realmente util para classificar `01..06` e o material catalogado do frigorifico em `31-03`, `01-04`, `02-04`, `21-04` e `conferidos_abril_2026`.
2. `05` e principalmente `06` ainda estao muito sub-representadas.
3. `07` e `08` devem ficar fora do classificador de gordura final.
4. `Fotos CV` continua sendo dataset de triagem, nao de gordura.

## Proximo passo recomendado

Montar um manifesto unico com:
- caminho da imagem
- dia/origem
- classe manual
- sigla `CE/CD/CV/SC`
- observacoes de orientacao

Depois disso:
1. extrair features da nova segmentacao
2. treinar um baseline de classificacao `01..06`
3. validar por dia, sem misturar os mesmos grupos no treino e no teste
