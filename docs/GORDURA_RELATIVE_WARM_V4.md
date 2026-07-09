# Metodo de gordura validado na runtime CVU300

Salvo em 2026-04-06.

## Status

- Metodo aprovado visualmente: `relative_warm_v4`
- Pasta de referencia: `resultados/gordura_estudo_2026-04-03_relative_warm_v4/grabcut_crop`
- Runtime alinhada: `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
- Validacao complementar em 2026-04-06: `resultados/gordura_teste_2026-04-06_mid_surface_component_v3_fastgate/grabcut_crop`
- Atualizacao em 2026-04-06: a runtime passou a usar a variante com guardas de superficie rasa no topo e no meio, mantendo o nucleo `relative_warm_v4`

## Conjunto usado

- Imagens de entrada: `banco de dados/gordura`
- Saidas salvas no estudo: mascara da carcaca, mascara da gordura, overlay e painel
- Resumo tabular: `resultados/gordura_estudo_2026-04-03_relative_warm_v4/grabcut_crop/resumo.csv`
- Total de imagens resumidas: 22

## Como a gordura foi pega

1. A carcaca e segmentada primeiro, para que a gordura seja procurada apenas dentro da area util.
2. Dentro da carcaca, o metodo calcula sinais relativos por pixel:
   - brilho em `Y`
   - cromaticidade por distancia de `Cb/Cr` ao neutro
   - dominancia vermelha via `red_delta`
   - calor tonal via `Lab b` e relacao `g - b`
   - intensidade em `HSV V` e `HLS L`
   - saturacao normalizada
3. Esses sinais entram num score ponderado que favorece regioes mais claras, pouco cromaticas, menos vermelhas e relativamente quentes.
4. Antes de crescer a mascara, a carne vermelha e removida com uma regra explicita de exclusao.
5. O miolo da gordura nasce por quantis relativos dentro da propria carcaca:
   - `seed`: pixels mais fortes no score
   - `support`: regiao mais ampla permitida para crescimento
6. A gordura principal e obtida por crescimento iterativo `seed -> support`.
7. Um rescue conectado `warm_near` recupera gordura quente e clara que ficou perto da gordura ja confirmada.
8. Depois entram duas guardas rasas para reduzir falso positivo de carne superficial:
   - `top_surface_veto`: remove bolhas superficiais do topo que nao tenham sustentacao de gordura interna
   - `mid_surface_component_v3_fastgate`: remove componentes rasos do meio da peca quando eles sao vermelhos, claros e pouco texturizados
9. No fim, componentes muito pequenos sao removidos e o percentual e calculado por:
   - `percentual_gordura = area_gordura / area_carcaca * 100`
10. O mesmo mapa final alimenta total, lados do stream e ROIs.

## Por que esse metodo ficou bom

- A normalizacao e relativa a cada carcaca, entao o algoritmo sofre menos com variacao global de iluminacao.
- O metodo nao depende so de branco puro; ele recupera gordura clara, bege e amarelada com score relativo.
- A exclusao explicita de carne vermelha reduz falso positivo em musculo exposto.
- O `warm_near` ajuda a fechar continuidade anatomica sem abrir tanto em fundo.
- Os vetos rasos de topo e meio seguram carne superficial que parecia gordura por iluminacao.

## Resultado observado

- Faixa de gordura total no resumo: `66.96%` a `75.93%`
- Media no resumo: `69.76%`
- O ganho percebido foi visual, principalmente na cobertura das regioes esbranquicadas sem abrir tanto em fundo escuro ou carne vermelha.
- Na validacao complementar de 2026-04-06, o caso critico `2026-03-27-13-46-55-614375-CV` caiu de `66.59%` para `54.11%` sem piorar o caso `2026-03-27-13-42-35-347957-CV`, que ficou em `60.75%`.

## Limitacoes

- Ainda pode incluir membrana superficial e reflexos fortes.
- Continua sensivel a estouro de iluminacao em algumas areas.
- O resultado e uma estimativa fisica de gordura aparente, nao a classificacao historica por ROI do banco antigo.

## Observacao importante

- Classificacao existente por ROI: logica historica de classes/saidas do processo.
- Nova estimativa fisica de percentual de gordura: calculo visual por area segmentada dentro da carcaca.
- Nao assumir equivalencia direta entre essas duas coisas sem calibracao posterior.
