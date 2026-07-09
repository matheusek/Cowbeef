# Teste segregador triagem S6

Data: 2026-06-26

## Ideia testada

Comparar:

1. classificador direto `SC / CE / CD / CV`;
2. segregador em duas etapas:
   - etapa 1: `SC / CV / CE_CD`;
   - etapa 2, se `CE_CD`: `CE / CD`.

O teste foi experimental e nao alterou runtime nem modelos.

## Dataset

Base:

`banco de dados/Separação de Carcaças - CE_CD_CV_SC_2`

Rotulo por pasta:

- `Carcaça SC`: 350 imagens, 137 grupos
- `Carcaça CE`: 353 imagens, 353 grupos
- `Carcaça CD`: 398 imagens, 398 grupos
- `Carcaça CV`: 424 imagens, 424 grupos

## Saidas

Pasta:

`resultados/teste_segregador_triagem_s6_2026-06-26/`

Arquivos principais:

- `dataset_resumo.csv`
- `avaliacao_segregador_repeated_group_split.csv`
- `resumo_avaliacao_segregador.csv`
- `predicoes_79_segregador.csv`
- `resumo_predicoes_79_segregador.csv`
- `cruzamento_79_com_revisao_visual_assistente.csv`

Script:

`scripts/testar_segregador_triagem_s6.py`

## Resultado interno

No holdout por grupos, direto e segregador ficaram parecidos.

Melhor ponto do segregador para reduzir falso `CV`:

- `baseline_norm_shape + segregador + C=0.3`
- `CE/CD -> CV` medio: `0.1`
- `CE/CD -> CV` maximo: `1`

O direto equivalente:

- `baseline_norm_shape + direct4 + C=0.3`
- `CE/CD -> CV` medio: `0.4`
- `CE/CD -> CV` maximo: `1`

Ou seja: o segregador reduziu falso `CV` internamente, mas o ganho nao foi gigantesco.

## Resultado nas 79 imagens dificeis

Com a base `_2`, os modelos quase nao chamam mais as 79 imagens dificeis de `CV`.

Exemplo com `baseline_norm_shape + C=1.0`:

| Modo | SC | CE | CD | CV |
|---|---:|---:|---:|---:|
| direto 4 classes | 0 | 54 | 21 | 4 |
| segregador | 0 | 54 | 22 | 3 |

Isso mostra que a base `_2` ja deslocou bastante a fronteira para aceitar laterais dificeis como inspecionaveis.

## Cuidado

No cruzamento com a revisao visual preliminar:

`baseline_norm_shape + segregador + C=1.0`

- em `LATERAL_DIFICIL_REVISAR`: 48/48 viraram `CE/CD`;
- em `CV_PROVAVEL`: 28/31 tambem viraram `CE/CD`, e só 3/31 ficaram `CV`.

Isso pode ser bom se esses casos forem operacionalmente inspecionaveis. Mas pode ser perigoso se parte deles realmente deveria ser `CV`.

## Conclusao

O segregador parece viavel e simples para producao, porque ainda pode virar dois modelos lineares `.npz` com inferencia em `numpy`.

Mas o resultado indica que o maior ganho veio da base `_2`, nao necessariamente da arquitetura em duas etapas. A base nova ja ensinou o modelo a parar de mandar quase tudo para `CV`.

Minha recomendacao:

1. manter o segregador como candidato serio;
2. antes de promover, revisar uma pequena amostra dos casos que ele mudou de `CV` para `CE/CD`;
3. se a regra operacional for "se da para inspecionar gordura, e CE/CD", o segregador faz sentido;
4. se quiser ser mais conservador com `CV`, usar `C=0.3` ou colocar uma margem minima na etapa `CE_CD` vs `CV`.
