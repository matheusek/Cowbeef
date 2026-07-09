# Inventario de datasets por classe - Prima Foods

Gerado em 2026-06-23. Contagem baseada em imagens `jpg/jpeg/png/bmp/tif/tiff` dentro de `banco de dados/`.

Regra de label: foi usada a ultima pasta com prefixo `01`..`08` no caminho da imagem. Isso considera correcoes em `Direcionamento da Classificacao` como classe final.

| Banco | 01 Ausente | 02 Escassa | 03 Escassa Mais | 04 Mediana | 05 Uniforme | 06 Excessiva | 07 Nao Identificada | 08 Sem Classificacao | Sem Label | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conferidos_abril_2026` | 1030 | 1870 | 1791 | 1794 | 245 | 18 | 886 | 8 | 0 | 7642 |
| `09-06 - OK` | 113 | 447 | 456 | 434 | 15 | 0 | 161 | 0 | 0 | 1626 |
| `11-06 - OK` | 157 | 456 | 432 | 450 | 11 | 0 | 78 | 0 | 0 | 1584 |
| `31-03 - OK` | 205 | 817 | 653 | 293 | 16 | 2 | 89 | 0 | 0 | 2075 |
| `01-04 - OK` | 152 | 705 | 368 | 187 | 5 | 0 | 62 | 0 | 0 | 1479 |
| `02-04-avaliados` | 541 | 613 | 333 | 143 | 5 | 0 | 52 | 0 | 4216 | 5903 |
| `Imagens Amostra 3 - 26-03-2026` | 357 | 1522 | 1021 | 480 | 21 | 2 | 151 | 0 | 57 | 3611 |
| `Amostras 26-03-2026` | 251 | 354 | 482 | 641 | 105 | 5 | 306 | 0 | 11 | 2155 |
| **TOTAL** | **2806** | **6784** | **5536** | **4422** | **423** | **27** | **1785** | **8** | **4284** | **26075** |

## Leitura pratica

- Classes raras devem entrar completas no proximo dataset: `05- Uniforme` e principalmente `06- Excessiva`.
- Classes abundantes (`01`..`04`) podem ser amostradas por dia para evitar dataset muito pesado e desbalanceado.
- `07` e `08` nao devem ser misturadas no treino de gordura `01..06`; elas servem para triagem/fluxo de nao classificacao.
- Registros `SEM_LABEL` precisam de revisao antes de qualquer treino supervisionado.

CSV correspondente: `resultados/inventario_datasets_2026-06-23/contagem_classes_por_banco.csv`
