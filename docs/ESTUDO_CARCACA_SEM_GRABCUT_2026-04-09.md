# Estudo Carcaça Sem GrabCut - 2026-04-09

Objetivo:
- testar linhas de segmentação de carcaça sem `grabCut`
- medir tempo de carcaça e pipeline completo
- salvar apenas overlays para inspeção posterior

Base usada:
- `banco de dados/gordura` (`22` imagens)

Scripts:
- estudo principal: [estudo_carcaca_sem_grabcut.py](/Users/matheusknop/Downloads/Prima%20Foods/scripts/estudo_carcaca_sem_grabcut.py)
- base de utilidades: [testar_percentual_gordura.py](/Users/matheusknop/Downloads/Prima%20Foods/scripts/testar_percentual_gordura.py)

Limitação do ambiente:
- `scikit-image` não estava disponível
- por isso não foram rodados `random walker`, `active contour` e `Chan-Vese` clássicos
- em vez disso foram testadas aproximações viáveis com `numpy + scipy`:
  - `fundo + crescimento conectado`
  - `watershed com marcadores`
  - `silhueta por linha`
  - `snap de contorno`

## Rodada 1

Saída:
- [estudo_carcaca_sem_grabcut_2026-04-09](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_2026-04-09)
- [benchmark_resumo.csv](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_2026-04-09/benchmark_resumo.csv)

Métodos:
- `heuristica`
- `fastpass`
- `fundo_conectado`
- `watershed_seed`
- `silhueta_linhas`
- `silhueta_snap`

Leitura crítica:
- `heuristica`
  - rápida
  - mas estoura demais para o fundo em praticamente todo o lote
- `fundo_conectado`
  - melhor que a heurística na borda
  - ainda cresce demais e fica larga demais
- `fastpass`
  - custo bom
  - mas corta barriga/lateral em muitos casos
- `silhueta_linhas`
  - custo bom
  - melhora a forma
  - mas continua apertando demais a peça
- `silhueta_snap`
  - custo maior
  - não compensou frente à silhueta simples
- `watershed_seed`
  - melhor compromisso da rodada 1
  - ainda com alguns vazamentos e alguns casos de máscara grande

## Rodada 2

Saída:
- [estudo_carcaca_sem_grabcut_stage2_2026-04-09](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09)
- [benchmark_resumo.csv](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09/benchmark_resumo.csv)

Métodos:
- `watershed_seed`
- `watershed_snap`
- `watershed_precut`
- `silhueta_linhas`
- `silhueta_precut`

Resumo objetivo:
- `watershed_precut`
  - melhor método sem `grabCut` deste estudo
  - média de carcaça: `526.89 ms`
  - média de pipeline: `2183.48 ms`
  - sem toque nas laterais no lote (`left_touch_mean = 0`, `right_touch_mean = 0`)
  - só `1/22` caso de área grande demais pelo critério simples
- `watershed_seed`
  - segundo melhor
  - média de carcaça: `617.07 ms`
  - ainda vaza mais nas laterais
- `watershed_snap`
  - não melhorou o suficiente para justificar o tempo extra
- `silhueta_precut`
  - muito limpa nas bordas
  - mas apertou demais a carcaça
- `silhueta_linhas`
  - continuou cortando barriga e lateral

## Conclusão

Conclusão técnica:
- sem `grabCut`, a linha que mais vale continuar é `watershed_precut`
- ela foi a única que ficou ao mesmo tempo:
  - relativamente rápida
  - sem tocar nas bordas laterais
  - sem colapsar a peça inteira no lote

Mas a conclusão final do estudo não foi “substituir o melhor `grabCut`”.

Comparando com a referência atual baseada em `grabCut`:
- referência atual aceita: `grabcut_crop_bgmodel_grabcut_fullres` com `precut`
- tempo médio dela no lote: `2024.03 ms`
- o melhor sem `grabCut` (`watershed_precut`) ficou bem mais rápido (`526.89 ms`)
- porém ainda não há evidência suficiente de que ficou mais anatômico que a referência de `grabCut` nos casos críticos

Leitura prática:
- `watershed_precut` virou o melhor candidato sem `grabCut`
- ele merece continuar no estudo
- mas ainda não justificou trocar a referência atual de produção/estudo

Casos críticos para inspeção:
- [13-46-55 watershed_precut](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09/watershed_precut/2026-03-27-13-46-55-614375-CV__overlay_gordura.png)
- [13-46-23 watershed_precut](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09/watershed_precut/2026-03-27-13-46-23-078254-CV__overlay_gordura.png)
- [13-42-35 watershed_precut](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09/watershed_precut/2026-03-27-13-42-35-347957-CV__overlay_gordura.png)
- [13-28-01 watershed_precut](/Users/matheusknop/Downloads/Prima%20Foods/resultados/estudo_carcaca_sem_grabcut_stage2_2026-04-09/watershed_precut/2026-03-27-13-28-01-925699-CE__overlay_gordura.png)

