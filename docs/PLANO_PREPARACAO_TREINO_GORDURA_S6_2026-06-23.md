# Plano de preparacao do treino de gordura S6

Gerado em 2026-06-23.

## Escopo

- Manifest completo dos bancos classificados por pasta.
- Manifest filtrado para gordura `01..06`.
- Amostra planejada para extracao de features S6 sem ainda rodar segmentacao pesada.

## Bancos considerados

- `banco de dados/conferidos_abril_2026`
- `banco de dados/09-06 - OK`
- `banco de dados/11-06 - OK`
- `banco de dados/31-03 - OK`
- `banco de dados/01-04 - OK`
- `banco de dados/02-04-avaliados`
- `banco de dados/Imagens Amostra 3 - 26-03-2026`
- `banco de dados/Amostras 26-03-2026`

## Contagem completa

| Banco | 01-Ausente | 02-Escassa | 03-Escassa Mais | 04-Mediana | 05-Uniforme | 06-Excessiva | 07-Nao Identificada | 08-Sem Classificacao | SEM_LABEL | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01-04 - OK` | 152 | 705 | 368 | 187 | 5 | 0 | 62 | 0 | 0 | 1479 |
| `02-04-avaliados` | 541 | 613 | 333 | 143 | 5 | 0 | 52 | 0 | 4216 | 5903 |
| `09-06 - OK` | 113 | 447 | 456 | 434 | 15 | 0 | 161 | 0 | 0 | 1626 |
| `11-06 - OK` | 157 | 456 | 432 | 450 | 11 | 0 | 78 | 0 | 0 | 1584 |
| `31-03 - OK` | 205 | 817 | 653 | 293 | 16 | 2 | 89 | 0 | 0 | 2075 |
| `Amostras 26-03-2026` | 251 | 354 | 482 | 641 | 105 | 5 | 306 | 0 | 11 | 2155 |
| `Imagens Amostra 3 - 26-03-2026` | 357 | 1522 | 1021 | 480 | 21 | 2 | 151 | 0 | 57 | 3611 |
| `conferidos_abril_2026` | 1030 | 1870 | 1791 | 1794 | 245 | 18 | 886 | 8 | 0 | 7642 |
| **TOTAL** | **2806** | **6784** | **5536** | **4422** | **423** | **27** | **1785** | **8** | **4284** | **26075** |

## Plano de amostragem inicial

- Usar todas as imagens de `05-Uniforme` e `06-Excessiva` encontradas no manifest.
- Amostrar ate `900` imagens por classe para `01..04`, distribuindo por banco.
- Excluir duplicatas obvias por `stem` apenas nas classes abundantes `01..04`.
- Manter todas as linhas `05/06`, mesmo quando houver repeticao de `stem`, para nao perder classe rara.
- Manter `07` e `08` fora do treino de gordura; usar para triagem/analise separada.

## Diretriz do classificador novo

- O classificador novo deve usar `Z1..Z7` como eixo principal.
- As ROIs fixas antigas da S5 nao entram no CSV de treino novo.
- A predicao antiga `01..06` da runtime tambem nao entra como feature, para nao contaminar o treino.
- O CSV de features deve conter:
  - label manual;
  - triagem/orientacao;
  - gordura total e por lado;
  - `z1_int` ate `z7_int`;
  - features derivadas das zonas, como media, minimo, maximo, desvio, contagens por limiar, grupo nobre `Z3/Z4/Z7`, dianteiro `Z1/Z2`, barriga `Z2/Z6/Z7` e coluna `Z1/Z3/Z4`.

## Tamanho dos conjuntos

- Manifest completo: `26075` imagens.
- Candidatas gordura `01..06`: `19998` imagens.
- Raras `05/06` no manifest de gordura: `450` imagens antes de remover duplicatas.
- Amostra planejada S6: `4050` imagens.
- Parte amostrada de `01..04`: `3600` imagens.
- Duplicatas obvias por nome/stem no manifest completo: `14770` linhas.

## Arquivos gerados

- `manifest_completo.csv`
- `manifest_gordura_01_06.csv`
- `manifest_amostra_treino_gordura_s6_v1.csv`
- `resumo_amostra_treino_gordura_s6_v1.csv`

## Proximo passo

Rodar a extracao de features S6 usando `manifest_amostra_treino_gordura_s6_v1.csv`, com checkpoint incremental e sem salvar overlay para todas as imagens.
