# Teste exploratorio de percentual de gordura

Metodo atual:
- segmentacao da carcaca por nucleo de tecido + expansao controlada para cobrir a peca inteira
- gordura aparente estimada por brilho local, baixa cromaticidade e componente amarela
- linha central calculada pelo meio entre as bordas esquerda/direita suavizadas da mascara
- orientacao lateral por heuristica anatomica: `CARCACA_VIRADA` por carcaca fina + costela marcada; `CE/CD` por assimetria inferior
- resultado ainda e sensivel a iluminacao, reflexo e membrana superficial

Resumo:
- `_TZ-0300_2026_02_18_06-27-08.165013_r1-1_r2-1_r3-1_r4-3_r5-2_Nao-Identificada.jpg` -> total=44.79% | orientacao_exp=CARCACA VIRADA (+0.5px) | esquerda=44 | direita=46 | modbus_ints: roi_1=73, roi_2=63, roi_3=41, roi_4=26
- `_TZ-0300_2026_02_18_09-10-25.684571_r1-1_r2-1_r3-3_r4-3_r5-2_Nao-Identificada.jpg` -> total=43.30% | orientacao_exp=CARCACA DIREITA (-1.5px) | esquerda=24 | direita=62 | modbus_ints: roi_1=59, roi_2=53, roi_3=47, roi_4=32
- `_TZ-0300_2026_02_18_09-51-36.109368_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=78.92% | orientacao_exp=CARCACA ESQUERDA (+2.0px) | esquerda=69 | direita=89 | modbus_ints: roi_1=90, roi_2=90, roi_3=76, roi_4=68
- `_TZ-0300_2026_02_18_06-11-57.250956_r1-1_r2-1_r3-1_r4-1_r5-1_Ausente.jpg` -> total=79.42% | orientacao_exp=CARCACA ESQUERDA (+1.4px) | esquerda=70 | direita=89 | modbus_ints: roi_1=94, roi_2=81, roi_3=80, roi_4=72
- `_TZ-0300_2026_02_18_08-54-22.712703_r1-3_r2-3_r3-3_r4-2_r5-1_Excessiva.jpg` -> total=88.22% | orientacao_exp=CARCACA DIREITA (-1.6px) | esquerda=85 | direita=92 | modbus_ints: roi_1=92, roi_2=93, roi_3=89, roi_4=83
- `_TZ-0300_2026_02_18_09-21-41.734975_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=74.00% | orientacao_exp=CARCACA DIREITA (+0.1px) | esquerda=70 | direita=78 | modbus_ints: roi_1=82, roi_2=79, roi_3=72, roi_4=67
- `_TZ-0300_2026_02_18_07-49-37.845622_r1-3_r2-3_r3-3_r4-3_r5-1_Excessiva.jpg` -> total=79.82% | orientacao_exp=CARCACA ESQUERDA (-0.8px) | esquerda=85 | direita=75 | modbus_ints: roi_1=96, roi_2=95, roi_3=83, roi_4=63
- `_TZ-0300_2026_02_18_09-08-06.382527_r1-2_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=77.37% | orientacao_exp=CARCACA ESQUERDA (+1.7px) | esquerda=67 | direita=88 | modbus_ints: roi_1=88, roi_2=72, roi_3=76, roi_4=72
- `_TZ-0300_2026_02_18_07-42-09.342347_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=81.17% | orientacao_exp=CARCACA ESQUERDA (-1.2px) | esquerda=75 | direita=87 | modbus_ints: roi_1=90, roi_2=91, roi_3=89, roi_4=65
- `_TZ-0300_2026_02_18_07-17-34.309017_r1-1_r2-1_r3-1_r4-1_r5-1_Ausente.jpg` -> total=75.48% | orientacao_exp=CARCACA ESQUERDA (-1.2px) | esquerda=70 | direita=81 | modbus_ints: roi_1=93, roi_2=83, roi_3=86, roi_4=57
- `_TZ-0300_2026_02_18_06-17-58.638192_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=84.14% | orientacao_exp=CARCACA DIREITA (-2.5px) | esquerda=84 | direita=84 | modbus_ints: roi_1=92, roi_2=97, roi_3=88, roi_4=70
- `_TZ-0300_2026_02_18_10-12-12.974474_r1-3_r2-3_r3-2_r4-1_r5-1_Mediana.jpg` -> total=85.92% | orientacao_exp=CARCACA DIREITA (-0.4px) | esquerda=82 | direita=90 | modbus_ints: roi_1=93, roi_2=96, roi_3=86, roi_4=75
- `_TZ-0300_2026_02_18_10-12-24.160622_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=82.29% | orientacao_exp=CARCACA ESQUERDA (+0.1px) | esquerda=85 | direita=79 | modbus_ints: roi_1=95, roi_2=88, roi_3=87, roi_4=68
- `_TZ-0300_2026_02_18_06-38-40.168334_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=83.41% | orientacao_exp=CARCACA DIREITA (+0.4px) | esquerda=82 | direita=85 | modbus_ints: roi_1=94, roi_2=95, roi_3=88, roi_4=70
- `_TZ-0300_2026_02_18_07-38-38.325970_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=85.90% | orientacao_exp=CARCACA ESQUERDA (-0.1px) | esquerda=80 | direita=92 | modbus_ints: roi_1=89, roi_2=95, roi_3=87, roi_4=79
- `_TZ-0300_2026_02_18_06-05-07.556241_r1-2_r2-1_r3-2_r4-1_r5-1_Escassa.jpg` -> total=82.18% | orientacao_exp=CARCACA ESQUERDA (-0.0px) | esquerda=71 | direita=93 | modbus_ints: roi_1=92, roi_2=85, roi_3=93, roi_4=69
- `_TZ-0300_2026_02_18_10-02-49.364239_r1-3_r2-2_r3-2_r4-2_r5-1_Escassa-Mais.jpg` -> total=89.39% | orientacao_exp=CARCACA DIREITA (+0.6px) | esquerda=84 | direita=94 | modbus_ints: roi_1=95, roi_2=95, roi_3=93, roi_4=80
- `_TZ-0300_2026_02_18_06-29-17.063778_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=74.62% | orientacao_exp=CARCACA ESQUERDA (+1.3px) | esquerda=65 | direita=85 | modbus_ints: roi_1=91, roi_2=85, roi_3=83, roi_4=57
- `_TZ-0300_2026_02_18_07-31-26.743112_r1-2_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=76.74% | orientacao_exp=CARCACA ESQUERDA (+0.4px) | esquerda=75 | direita=78 | modbus_ints: roi_1=74, roi_2=92, roi_3=74, roi_4=75
- `_TZ-0300_2026_02_18_09-51-47.679683_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=75.14% | orientacao_exp=CARCACA DIREITA (-1.5px) | esquerda=75 | direita=76 | modbus_ints: roi_1=83, roi_2=87, roi_3=71, roi_4=67
- `_TZ-0300_2026_02_18_10-11-15.586881_r1-2_r2-3_r3-2_r4-3_r5-1_Mediana.jpg` -> total=82.11% | orientacao_exp=CARCACA ESQUERDA (-1.4px) | esquerda=80 | direita=85 | modbus_ints: roi_1=91, roi_2=89, roi_3=79, roi_4=75
- `_TZ-0300_2026_02_18_08-41-05.402159_r1-3_r2-2_r3-2_r4-1_r5-1_Escassa-Mais.jpg` -> total=86.18% | orientacao_exp=CARCACA DIREITA (+0.4px) | esquerda=81 | direita=92 | modbus_ints: roi_1=96, roi_2=89, roi_3=92, roi_4=75
- `_TZ-0300_2026_02_18_09-31-54.002198_r1-2_r2-3_r3-2_r4-3_r5-1_Mediana.jpg` -> total=89.02% | orientacao_exp=CARCACA ESQUERDA (+1.6px) | esquerda=88 | direita=90 | modbus_ints: roi_1=92, roi_2=95, roi_3=89, roi_4=84
- `_TZ-0300_2026_02_18_07-34-56.621790_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=79.73% | orientacao_exp=CARCACA DIREITA (-1.5px) | esquerda=73 | direita=86 | modbus_ints: roi_1=79, roi_2=81, roi_3=86, roi_4=73
- `_TZ-0300_2026_02_18_08-48-29.185214_r1-1_r2-3_r3-2_r4-3_r5-1_Mediana.jpg` -> total=78.50% | orientacao_exp=CARCACA DIREITA (-0.1px) | esquerda=78 | direita=79 | modbus_ints: roi_1=82, roi_2=89, roi_3=92, roi_4=64
- `_TZ-0300_2026_02_18_07-41-34.309638_r1-3_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=87.28% | orientacao_exp=CARCACA DIREITA (-0.5px) | esquerda=87 | direita=88 | modbus_ints: roi_1=92, roi_2=88, roi_3=87, roi_4=85
- `_TZ-0300_2026_02_18_10-10-41.168077_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=80.31% | orientacao_exp=CARCACA DIREITA (-4.8px) | esquerda=73 | direita=88 | modbus_ints: roi_1=86, roi_2=87, roi_3=82, roi_4=71
- `_TZ-0300_2026_02_18_08-22-59.412189_r1-2_r2-3_r3-2_r4-1_r5-1_Mediana.jpg` -> total=75.50% | orientacao_exp=CARCACA ESQUERDA (+0.8px) | esquerda=67 | direita=84 | modbus_ints: roi_1=91, roi_2=91, roi_3=81, roi_4=56
- `_TZ-0300_2026_02_18_10-25-08.518649_r1-2_r2-3_r3-2_r4-3_r5-1_Mediana.jpg` -> total=81.01% | orientacao_exp=CARCACA DIREITA (-0.9px) | esquerda=76 | direita=86 | modbus_ints: roi_1=94, roi_2=90, roi_3=80, roi_4=69
- `_TZ-0300_2026_02_18_07-12-06.877726_r1-2_r2-1_r3-1_r4-1_r5-1_Ausente.jpg` -> total=73.05% | orientacao_exp=CARCACA ESQUERDA (-1.1px) | esquerda=61 | direita=85 | modbus_ints: roi_1=75, roi_2=86, roi_3=85, roi_4=57
- `_TZ-0300_2026_02_18_06-41-07.731613_r1-3_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=77.10% | orientacao_exp=CARCACA DIREITA (-1.0px) | esquerda=73 | direita=82 | modbus_ints: roi_1=85, roi_2=72, roi_3=76, roi_4=75
- `_TZ-0300_2026_02_18_08-42-26.822975_r1-2_r2-1_r3-2_r4-3_r5-1_Escassa.jpg` -> total=85.19% | orientacao_exp=CARCACA DIREITA (-0.7px) | esquerda=84 | direita=87 | modbus_ints: roi_1=91, roi_2=96, roi_3=89, roi_4=76
- `_TZ-0300_2026_02_18_06-27-19.760198_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=88.02% | orientacao_exp=CARCACA ESQUERDA (+1.9px) | esquerda=86 | direita=91 | modbus_ints: roi_1=93, roi_2=83, roi_3=97, roi_4=82
- `_TZ-0300_2026_02_18_10-31-28.446685_r1-1_r2-2_r3-2_r4-1_r5-1_Escassa-Mais.jpg` -> total=86.53% | orientacao_exp=CARCACA ESQUERDA (-0.1px) | esquerda=77 | direita=96 | modbus_ints: roi_1=85, roi_2=95, roi_3=88, roi_4=82
- `_TZ-0300_2026_02_18_06-08-03.018191_r1-2_r2-1_r3-2_r4-1_r5-1_Escassa.jpg` -> total=84.88% | orientacao_exp=CARCACA ESQUERDA (+0.1px) | esquerda=79 | direita=91 | modbus_ints: roi_1=93, roi_2=91, roi_3=92, roi_4=75
- `_TZ-0300_2026_02_18_06-06-05.892390_r1-1_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=81.25% | orientacao_exp=CARCACA DIREITA (-2.4px) | esquerda=85 | direita=78 | modbus_ints: roi_1=86, roi_2=90, roi_3=87, roi_4=71
- `_TZ-0300_2026_02_18_09-05-00.401728_r1-2_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=83.65% | orientacao_exp=CARCACA ESQUERDA (-1.0px) | esquerda=79 | direita=89 | modbus_ints: roi_1=95, roi_2=83, roi_3=87, roi_4=74
- `_TZ-0300_2026_02_18_07-48-27.751150_r1-2_r2-3_r3-3_r4-2_r5-1_Uniforme.jpg` -> total=86.88% | orientacao_exp=CARCACA DIREITA (+0.5px) | esquerda=85 | direita=88 | modbus_ints: roi_1=93, roi_2=95, roi_3=89, roi_4=78
- `_TZ-0300_2026_02_18_09-37-59.825893_r1-1_r2-1_r3-3_r4-3_r5-2_Nao-Identificada.jpg` -> total=49.33% | orientacao_exp=CARCACA VIRADA (+1.2px) | esquerda=50 | direita=49 | modbus_ints: roi_1=71, roi_2=58, roi_3=51, roi_4=34
- `_TZ-0300_2026_02_18_07-56-38.378815_r1-2_r2-1_r3-2_r4-1_r5-1_Escassa.jpg` -> total=79.91% | orientacao_exp=CARCACA DIREITA (+0.2px) | esquerda=77 | direita=83 | modbus_ints: roi_1=90, roi_2=96, roi_3=79, roi_4=67
- `_TZ-0300_2026_02_18_08-14-47.890349_r1-3_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=79.52% | orientacao_exp=CARCACA ESQUERDA (+1.3px) | esquerda=66 | direita=94 | modbus_ints: roi_1=88, roi_2=86, roi_3=89, roi_4=68
- `_TZ-0300_2026_02_18_06-39-44.983313_r1-1_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=91.87% | orientacao_exp=CARCACA ESQUERDA (+0.6px) | esquerda=89 | direita=95 | modbus_ints: roi_1=95, roi_2=94, roi_3=97, roi_4=84
- `_TZ-0300_2026_02_18_08-42-03.691750_r1-1_r2-1_r3-2_r4-3_r5-1_Escassa.jpg` -> total=79.90% | orientacao_exp=CARCACA ESQUERDA (-0.5px) | esquerda=80 | direita=79 | modbus_ints: roi_1=93, roi_2=95, roi_3=85, roi_4=65
- `_TZ-0300_2026_02_18_07-34-09.966446_r1-1_r2-3_r3-2_r4-2_r5-1_Mediana.jpg` -> total=78.92% | orientacao_exp=CARCACA DIREITA (-1.9px) | esquerda=78 | direita=80 | modbus_ints: roi_1=85, roi_2=86, roi_3=89, roi_4=66
- `_TZ-0300_2026_02_18_06-39-03.299174_r1-3_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=78.71% | orientacao_exp=CARCACA ESQUERDA (+2.7px) | esquerda=81 | direita=76 | modbus_ints: roi_1=86, roi_2=77, roi_3=82, roi_4=72
- `_TZ-0300_2026_02_18_07-11-20.277628_r1-2_r2-1_r3-2_r4-3_r5-1_Escassa.jpg` -> total=83.03% | orientacao_exp=CARCACA ESQUERDA (-0.3px) | esquerda=77 | direita=89 | modbus_ints: roi_1=87, roi_2=89, roi_3=78, roi_4=82
- `_TZ-0300_2026_02_18_07-16-59.139641_r1-1_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=74.79% | orientacao_exp=CARCACA DIREITA (+0.1px) | esquerda=77 | direita=73 | modbus_ints: roi_1=80, roi_2=84, roi_3=81, roi_4=64
- `_TZ-0300_2026_02_18_07-09-58.683734_r1-1_r2-1_r3-2_r4-3_r5-1_Escassa.jpg` -> total=77.09% | orientacao_exp=CARCACA DIREITA (-1.9px) | esquerda=80 | direita=74 | modbus_ints: roi_1=69, roi_2=95, roi_3=80, roi_4=73
- `_TZ-0300_2026_02_18_09-38-22.881486_r1-1_r2-1_r3-3_r4-3_r5-2_Nao-Identificada.jpg` -> total=60.28% | orientacao_exp=CARCACA VIRADA (+0.9px) | esquerda=59 | direita=61 | modbus_ints: roi_1=87, roi_2=68, roi_3=47, roi_4=47
- `_TZ-0300_2026_02_18_06-19-32.427315_r1-3_r2-1_r3-2_r4-2_r5-1_Escassa.jpg` -> total=82.35% | orientacao_exp=CARCACA DIREITA (+0.1px) | esquerda=85 | direita=80 | modbus_ints: roi_1=88, roi_2=87, roi_3=84, roi_4=74

ROIs configuraveis no topo do script:
- `ROI_BANDS` define as faixas horizontais em fracao da altura
- `CENTERLINE_*` define como a linha central amarela segue o formato da peca
- `PEITO_*` define as faixas anatomicas usadas para extrair features de orientacao
- `<roi>_int` no CSV e o valor inteiro pronto para Modbus
- `<roi>_esquerda_int` e `<roi>_direita_int` sao os inteiros por lado em cada ROI
- `ORIENTACAO_*` controla os thresholds da heuristica de `CARCACA_VIRADA` e do score lateral `CE/CD`

Arquivos gerados por imagem:
- `<nome>__painel_resultados.png`
