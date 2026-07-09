# Plano para ROIs dinamicas na carcaca

Data: 2026-06-15

## Problema atual

A runtime atual calcula as regioes de gordura usando quatro faixas fixas pela altura da imagem:

- `roi_1`: 0% a 25%
- `roi_2`: 25% a 41%
- `roi_3`: 41% a 66%
- `roi_4`: 66% a 100%

Essa divisao e simples e estavel, mas mistura variacao real de carcaca com variacao de enquadramento. Quando a carcaca vem mais alta, baixa, inclinada, maior, menor, mais alongada ou parcialmente deslocada, a mesma faixa percentual da imagem pode representar regioes anatomicas diferentes.

## Objetivo

Criar uma etapa experimental de divisoes dinamicas baseada na mascara da carcaca, sem alterar ainda o fluxo operacional da CVU300.

A meta e aumentar a acuracia da classificacao `01..06` usando regioes mais consistentes da propria carcaca, em vez de depender apenas de ROIs fixas por altura da imagem.

## Principio tecnico

Usar a mascara de carcaca ja calculada pela runtime para obter:

- bbox real da carcaca;
- linha central;
- largura da carcaca por linha;
- bordas esquerda/direita por linha;
- perfil vertical de largura;
- distribuicao da gordura sobre a superficie;
- lado esquerdo/direito relativo ao eixo da carcaca.

A partir disso, gerar ROIs dinamicas por coordenada normalizada da carcaca, e nao por coordenada bruta da imagem.

## Separacao conceitual

Manter separados:

1. Classificacao existente por ROI:
   - hoje usa `roi_1..roi_4`, esquerda/direita e score de gordura;
   - e a base atual da classe final operacional.
2. Nova estimativa fisica/anatomica:
   - calcula gordura sobre regioes dinamicas da carcaca;
   - serve primeiro como estudo offline;
   - so deve substituir ou complementar a runtime depois de validacao.

## Proposta de regioes dinamicas

Comecar com duas familias de features, sem prometer anatomia perfeita no primeiro passo.

### 1. Bandas verticais normalizadas pela carcaca

Em vez de usar a altura total da imagem, usar somente as linhas onde existe carcaca:

- `dyn_band_1`: topo util da carcaca ate 25% do corpo util;
- `dyn_band_2`: 25% a 45%;
- `dyn_band_3`: 45% a 70%;
- `dyn_band_4`: 70% ao fim util.

Isso ja reduz erro causado por margem superior/inferior e deslocamento da carcaca.

### 2. Regioes por forma

Usar o perfil de largura da carcaca para localizar pontos mais estaveis:

- area de maior largura;
- estreitamento superior;
- estreitamento inferior;
- transicoes onde a largura cresce ou cai rapidamente;
- assimetria esquerda/direita ao longo do eixo central.

Essas regioes devem virar features adicionais, por exemplo:

- gordura no terco superior util;
- gordura perto da maior largura;
- gordura na zona inferior;
- gordura nas bordas externas;
- gordura conectada longa por linha;
- uniformidade vertical da gordura;
- diferenca entre lado esquerdo e lado direito.

## Cuidado com a referencia Frivasa

A referencia da Frivasa enfatiza distribuicao anatomica, nao apenas percentual total. Portanto, as divisoes dinamicas devem ajudar principalmente a capturar:

- uniformidade de cobertura;
- concentracao localizada;
- ausencia/presenca de gordura em regioes de referencia;
- transicao entre escassa, escassa mais e mediana.

Nao converter diretamente essas regioes em espessura em mm. A CVU300 ve imagem operacional da carcaca inteira, nao mede diretamente a espessura no contrafile resfriado.

## Risco principal

O maior risco e criar uma divisao "bonita" visualmente, mas que nao melhora a classificacao real.

Por isso, a implementacao deve ser offline primeiro:

1. rodar o pipeline atual;
2. gerar ROIs fixas e dinamicas lado a lado;
3. salvar overlays de comparacao;
4. extrair CSV de features;
5. comparar acuracia por classe;
6. olhar principalmente confusoes `02 x 03 x 04`;
7. so depois integrar na runtime.

## Entregavel recomendado para o proximo estudo

Criar um script experimental, sem mexer na runtime:

- entrada: pasta de imagens rotuladas;
- saida:
  - overlays com mascara da carcaca, gordura, linha central e ROIs dinamicas;
  - CSV com features fixas atuais e features dinamicas;
  - resumo por classe;
  - matriz de confusao comparando modelo atual versus modelo com features dinamicas.

Nome sugerido:

`scripts/estudar_rois_dinamicas_carcaca.py`

Pasta sugerida de saida:

`resultados/rois_dinamicas_carcaca_2026-06-15/`

## Criterio de sucesso

Considerar a mudanca candidata para runtime apenas se houver:

- melhora objetiva em holdout separado;
- reducao de confusao entre `02`, `03` e `04`;
- nenhuma piora relevante em `01`;
- comportamento aceitavel nos poucos exemplos de `05` e `06`;
- overlays visualmente coerentes em casos bons e ruins.

