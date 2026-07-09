# Auditoria triagem S6 - CE/CD vs CV

Data: 2026-06-24

## Objetivo

Verificar se imagens nomeadas/orientadas como CE ou CD estão sendo classificadas pela triagem S6 como CV ou SC antes de usar essas imagens no treino/classificacao de gordura por zonas.

## Entrada

Manifesto auditado:

`resultados/preparacao_treino_gordura_s6_2026-06-23/manifest_amostra_treino_gordura_s6_v1.csv`

Total auditado: 4.050 imagens.

## Saidas

Pasta:

`resultados/auditoria_conflitos_triagem_s6_2026-06-24/`

Arquivos principais:

- `auditoria_triagem_s6.csv`
- `conflitos_nome_cecd_triagem_cvsc.csv`
- `resumo_auditoria_triagem_s6.txt`
- `prancha_conflitos_triagem.jpg`
- `overlays_conflitos/`

## Resultado

Conflitos CE/CD nomeado ou orientado, mas triagem final CV/SC: 79 imagens.

Isso representa aproximadamente:

- 1,95% do manifesto completo
- 2,00% das imagens com CE/CD conhecido no nome/orientacao

Contagem de triagem final na amostra:

- CE: 2.022
- CD: 1.917
- CV: 110
- erro/sem leitura: 1

Conflitos por classe de gordura:

- 01-Ausente: 8
- 02-Escassa: 28
- 03-Escassa Mais: 20
- 04-Mediana: 15
- 05-Uniforme: 7
- 06-Excessiva: 1

Conflitos por banco:

- `09-06 - OK`: 27
- `11-06 - OK`: 43
- `conferidos_abril_2026`: 7
- `Amostras 26-03-2026`: 2

## Observacao visual

A prancha de conflitos mostra que muitos casos de 09/06 e 11/06 tem enquadramento/pose mais dificil. Isso pode indicar:

- imagem realmente virada ou ruim, apesar do nome CE/CD;
- CE/CD valido que a triagem S6 esta confundindo com CV;
- diferenca de iluminacao/camera nos bancos novos.

## Decisao tecnica recomendada

Para o treino de gordura S6, nao usar automaticamente imagens que a triagem final classificou como CV/SC, mesmo que o nome diga CE/CD.

Antes de retreinar a triagem, fazer uma revisao manual dos 79 conflitos e marcar cada um como:

- `excluir_treino_gordura`: imagem virada/ruim ou sem confianca;
- `ce_cd_valido`: imagem boa, triagem errou;
- `duvidosa`: deixar fora do treino por enquanto.

Se houver muitos `ce_cd_valido`, ai sim faz sentido ajustar guard/retrenar triagem. Se a maioria for imagem ruim, o correto e filtrar essas imagens do treino de gordura.

## Problema de arquivo

Uma imagem falhou na leitura:

`banco de dados/11-06 - OK/02- Escassa/2026-06-11-08-31-24-066036-CE-ESCASSA.png`

Erro: `UnidentifiedImageError`.
