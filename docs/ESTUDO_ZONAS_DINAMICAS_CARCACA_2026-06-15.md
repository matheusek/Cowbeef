# Estudo de zonas dinamicas da carcaca

Data: 2026-06-15

## Objetivo

Testar uma divisao alternativa da carcaca por zonas dinamicas, usando a propria mascara segmentada, em vez das ROIs fixas atuais por altura da imagem.

Este estudo nao altera a runtime operacional da CVU300.

## Script criado

`scripts/estudar_zonas_dinamicas_carcaca.py`

O script:

- carrega imagens rotuladas;
- segmenta carcaca;
- segmenta gordura com metodo selecionavel;
- calcula linha central;
- separa esquerda/direita;
- calcula ROIs fixas atuais;
- calcula zonas dinamicas;
- salva CSV de features;
- salva overlay com zonas;
- salva overlay com zonas + gordura.

## Divisao testada

As zonas dinamicas sao cortadas por area acumulada da mascara da carcaca:

- `zona_1_superior`: 0% a 20% da area acumulada;
- `zona_2_medio_superior`: 20% a 45%;
- `zona_3_medio_inferior`: 45% a 73%;
- `zona_4_inferior`: 73% a 100%.

Isso difere da divisao operacional atual, que usa cortes fixos na altura da imagem:

- `roi_1`: 0% a 25%;
- `roi_2`: 25% a 41%;
- `roi_3`: 41% a 66%;
- `roi_4`: 66% a 100%.

## Rodada executada

Comando:

```bash
/Users/matheusknop/VISORA/.venv/bin/python scripts/estudar_zonas_dinamicas_carcaca.py --per-class 10 --gordura-metodo relative_warm --output-dir resultados/zonas_dinamicas_carcaca_2026-06-15_bal10_relative_warm
```

Resultado:

- imagens processadas: `70`;
- falhas: `0`;
- classes amostradas: `01` a `07`, com `10` imagens por classe;
- CSV: `resultados/zonas_dinamicas_carcaca_2026-06-15_bal10_relative_warm/features_zonas_dinamicas.csv`;
- resumo: `resultados/zonas_dinamicas_carcaca_2026-06-15_bal10_relative_warm/resumo_zonas_dinamicas.md`;
- overlays so de zonas: `resultados/zonas_dinamicas_carcaca_2026-06-15_bal10_relative_warm/overlays_zonas/`;
- overlays zonas + gordura: `resultados/zonas_dinamicas_carcaca_2026-06-15_bal10_relative_warm/overlays/`.

## Diferenca observada contra ROIs fixas

Media das diferencas entre zona dinamica e ROI fixa correspondente:

| Comparacao | Media delta | Media delta absoluto | Min | Max |
|---|---:|---:|---:|---:|
| `zona_1_superior` vs `roi_1` | `+0.44` | `1.43` | `-7.02` | `+10.79` |
| `zona_2_medio_superior` vs `roi_2` | `+0.36` | `4.83` | `-19.20` | `+21.99` |
| `zona_3_medio_inferior` vs `roi_3` | `-10.20` | `11.51` | `-36.28` | `+15.23` |
| `zona_4_inferior` vs `roi_4` | `-1.31` | `4.14` | `-16.23` | `+13.37` |

Interpretacao:

- a zona superior quase nao muda em media;
- a zona medio-superior muda moderadamente;
- a zona medio-inferior muda bastante, o que indica que a ROI fixa atual provavelmente mistura regioes diferentes conforme a forma/enquadramento da carcaca;
- a zona inferior muda moderadamente.

## Observacao sobre gordura

A segmentacao atual de gordura retorna percentuais altos nessa amostra, inclusive para classes baixas. A propria runtime atual tambem retorna valores altos em pelo menos um caso conferido manualmente.

Portanto, neste momento:

- usar as zonas dinamicas para estudar distribuicao relativa;
- nao tratar `gordura_pct` como percentual fisico final calibrado;
- validar visualmente os overlays antes de integrar qualquer regra nova;
- depois comparar classificador com features fixas versus features dinamicas.

## Conclusao inicial

A divisao dinamica por area acumulada da carcaca esta funcionando e gera artefatos auditaveis. Ela muda de forma material a leitura da regiao medio-inferior, que e candidata forte para melhorar a separacao entre `02`, `03` e `04`.

O proximo passo recomendado e revisar visualmente os overlays so de zonas e, em seguida, treinar uma comparacao offline:

- modelo com features atuais fixas;
- modelo com features dinamicas;
- modelo combinado.

So depois disso faz sentido discutir integracao na runtime da CVU300.

## Atualizacao: mapa anatomico Z1..Z7

Apos revisao visual com o usuario, o alvo correto passou a ser o mapa anatomico de acabamento, nao apenas quatro faixas dinamicas.

Foi adicionada ao script a opcao:

```bash
--layout anatomico7
```

Tambem foi adicionada a opcao:

```bash
--coluna-side esquerda
```

ou:

```bash
--coluna-side direita
```

para controlar qual lado do stream representa coluna/dorsal.

Primeiro smoke test executado:

```bash
/Users/matheusknop/VISORA/.venv/bin/python scripts/estudar_zonas_dinamicas_carcaca.py --layout anatomico7 --coluna-side esquerda --max-images 2 --gordura-metodo relative_warm --output-dir resultados/zonas_anatomicas7_carcaca_2026-06-15_smoke_esq
```

Resultado:

- imagens processadas: `2`;
- falhas: `0`;
- overlays: `resultados/zonas_anatomicas7_carcaca_2026-06-15_smoke_esq/overlays_zonas/`.

Zonas usadas no layout `anatomico7`:

- `Z1`: paleta/acem/pescoco, lado coluna/dorsal inferior;
- `Z2`: peito, lado barriga/ventral inferior, ate o risco branco;
- `Z3`: contrafile, lado coluna/dorsal medio, com inicio no risco branco;
- `Z4`: picanha, lado coluna/dorsal superior-medio;
- `Z5`: coxao, topo da carcaca;
- `Z6`: costelas/vazio, lado barriga/ventral medio;
- `Z7`: maminha/virilha, lado barriga/ventral superior-medio.

## Atualizacao: baseline visual aprovado em 2026-06-23

Apos os testes de replay contra o lote de referencia `inspecao_20_random_cecd_2026-06-22`, a variante visualmente aprovada pelo usuario para continuar o estudo de gordura foi:

`resultados/replay_inspecao_20_random_cecd_2026-06-23_orange_edge_safe`

Essa variante preserva:

- a mascara de carcaca do lote de referencia;
- a divisao anatomica `Z1..Z7`;
- o espelhamento CE/CD:
  - em `CD`, costela/vazio (`Z6`) e picanha (`Z4`) ficam no lado esquerdo da imagem;
  - em `CE`, costela/vazio (`Z6`) e picanha (`Z4`) ficam no lado direito da imagem.

A mudanca principal esta apenas na mascara de gordura. Foi adicionado um resgate para gordura amarelada/alaranjada de borda, observado principalmente na lateral da carcaca entre as regioes de picanha/contrafile. Esse caso escapava da mascara anterior por ter cromaticidade e dominancia vermelha maiores do que a gordura esbranquicada classica.

Comparacao contra o baseline `inspecao_20_random_cecd_2026-06-22` no lote de 20 imagens:

- carcaca: sem alteracao nos pixels de carcaca nos casos comparados;
- gordura: aumento medio aproximado de `+2.44` pontos percentuais;
- maior diferenca observada: aproximadamente `+5.04` pontos percentuais.

Interpretacao:

- a variante `orange_edge_safe` ficou visualmente melhor para recuperar gordura lateral amarelada;
- ela ainda e experimental e nao foi integrada na runtime operacional da CVU300;
- antes de integrar, deve ser validada em lote maior e comparada contra as classes conferidas manualmente pela Prima Foods.
