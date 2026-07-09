# Analise CVU300 S5 x S6 - automacoes e contrato operacional

Data: 2026-06-23

Arquivos analisados:

- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S6.py`
- `docs/INSTRUCOES_NELSON_CLP_PRIMA_FOODS.md`
- `docs/VARIAVEIS_MODBUS_PRIMA_FOODS.txt`
- `docs/ESPECIFICACAO_FLUXO_CVU300_TRIAGEM_CLASSIFICACAO_RESUMIDA.md`
- `docs/RELEASE_CVU300_R7C5JT5S6_2026-06-22.md`

## Resumo executivo

A `R7C5JT5S5` deve ser tratada como baseline operacional/rollback.

A `R7C5JT5S6` atual e uma evolucao pequena da S5. Ela preserva FTP, CSV, Modbus/CLP, segmentacao de carcaca, segmentacao de gordura e classificacao `01..06`.

A diferenca principal da S6 atual esta na triagem `SC/CV/CE/CD`: foram adicionados guardas de software anti-falso-SC e anti-falso-CV antes dos retornos precoces.

Atualizacao posterior no mesmo dia: a S6 passou a incorporar zonas anatomicas `Z1..Z7` e gordura `orange_edge_safe`. A segmentacao/classificacao final `01..06` ainda preserva o pipeline/modelos existentes.

## Contrato operacional existente na S5/S6

### Entradas de automacao/interface

As entradas Modbus/automacao efetivamente usadas pela S5/S6 sao:

- `habilita_save_img_orig_int`
- `habilita_save_img_audit_int`
- `habilita_save_log_csv_int`
- `habilita_send_ftp_int`

Todas usam convencao:

- `0`: desabilitado
- `1`: habilitado

Tambem existe variavel de interface local para stream:

- `seleciona_img_stream_int`
  - `0`: stream da imagem de entrada
  - `1`: stream da imagem processada

### Saidas publicadas na interface/Modbus

A runtime publica:

- `tempo_analise_ms`
- `triagem_int`
- `orientacao_int`
- `classe_num`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int` a `roi_4_int`
- `roi_1_esquerda_int` a `roi_4_esquerda_int`
- `roi_1_direita_int` a `roi_4_direita_int`

Mapeamento atual:

- `0 = SC`
- `1 = CE`
- `2 = CD`
- `3 = CV`

Classes finais:

- `01..06`: classificacao de gordura
- `07`: `Nao Identificada`, usada para `CV`
- `08`: `Sem Classificacao`, usada para `SC`

### Arquivos, CSV e FTP

O FTP esta fixo no codigo:

- host: `10.20.1.14`
- user: `user`
- senha: `12345`
- pasta remota: `Server/`
- porta: `2021`

As credenciais e caminho de FTP nao dependem de variaveis de interface.

Se `habilita_save_img_orig_int = 1`, salva original.

Se `habilita_save_img_audit_int = 1`, salva audit.

Se `habilita_save_log_csv_int = 1`, grava CSV diario.

Se `habilita_send_ftp_int = 1`, envia por FTP apenas os arquivos que existirem de fato.

## Fluxo visual atual da S5/S6

Fluxo por frame:

1. recebe frame da camera;
2. rotaciona a imagem de entrada;
3. sincroniza entradas de automacao;
4. roda triagem `SC/CV/CE/CD`;
5. se `SC`, retorna classe `08` sem segmentar carcaca/gordura;
6. se `CV`, retorna classe `07` sem segmentar gordura;
7. se `CE/CD`, segmenta carcaca;
8. segmenta gordura;
9. calcula linha central, lados e ROIs;
10. calcula percentuais;
11. classifica `01..06`;
12. publica Modbus;
13. salva original/audit/CSV se habilitado;
14. envia FTP se habilitado;
15. escreve imagem no stream.

## O que mudou da S5 para a S6 atual

Mudancas confirmadas:

- cabecalho/versionamento passou de `R7C5JT5S5` para `R7C5JT5S6`;
- S6 manteve os mesmos caminhos de modelos `.npz`;
- foram adicionadas constantes de guarda de triagem:
  - `TRIAGEM_GUARDS_ENABLED`
  - `TRIAGEM_GUARD_AREA_RESIZE`
  - `TRIAGEM_GUARD_ANTI_SC_AREA_MIN`
  - `TRIAGEM_GUARD_ANTI_CV_AREA_MIN`
  - `TRIAGEM_GUARD_CV_CD_MARGIN_MAX`
  - `TRIAGEM_GUARD_CE_CD_MARGIN_MAX`
- foram adicionadas funcoes:
  - `triagem_scores_por_classe`
  - `estimar_area_visual_triagem`
  - `aplicar_guardas_triagem`
- a decisao de triagem agora guarda:
  - `triagem_sigla_raw`
  - `triagem_sigla` final apos guardas
  - `triagem_guard_debug`

Sem mudanca confirmada:

- entradas de automacao;
- saidas Modbus;
- nomes de arquivos;
- CSV;
- FTP;
- loop de camera;
- segmentacao de carcaca;
- segmentacao de gordura;
- ROIs atuais;
- classificadores `01..06`.

## Modelos referenciados pela S5/S6

As duas runtimes apontam para os mesmos caminhos:

- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`

Observacao: a release note da S6 informa que o modelo de triagem foi retreinado e salvo no mesmo caminho `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`. Portanto, ao levar a S6 para a CVU300, o bundle deve incluir o script e os modelos `.npz` correspondentes.

## Pontos de atencao antes de promover uma nova S6 com segmentacao nova

As mudancas de estudo recentes foram parcialmente incorporadas na S6:

- incorporado: divisao anatomica dinamica `Z1..Z7`;
- incorporado: espelhamento CE/CD das zonas anatomicas;
- incorporado: gordura com variante `orange_edge_safe`;
- incorporado: audit/stream com labels `Z1..Z7`;
- ainda nao incorporado: troca completa do classificador final para features treinadas em `Z1..Z7`.

Ao integrar isso na S6, preservar o contrato operacional:

- nao renomear entradas Modbus existentes;
- nao remover saidas Modbus existentes;
- manter `SC -> 08` sem gordura;
- manter `CV -> 07` sem gordura;
- manter `CE/CD -> 01..06`;
- manter FTP fixo no codigo, salvo decisao explicita em contrario;
- manter S5 intacta como rollback.

Se forem adicionadas novas saidas para zonas anatomicas, elas devem ser opcionais ou novas variaveis, sem quebrar as atuais `roi_1..roi_4`.

## Divergencias de documentacao

`docs/INSTRUCOES_NELSON_CLP_PRIMA_FOODS.md` descreve uma logica de agrupamento por peca com:

- `sinal_presenca_peca`
- `AMOSTRAS_POR_PECA = 5`

Essa logica nao aparece implementada nas runtimes S5/S6 analisadas. O loop atual processa cada frame/trigger como uma saida final independente.

`docs/VARIAVEIS_MODBUS_PRIMA_FOODS.txt` ainda diz que o CLP decide a classe final. Na S5/S6 atuais, a runtime ja calcula e publica `classe_num`.

Esses dois pontos devem ser tratados antes da instalacao final na CVU300:

1. decidir se a S6 continuara frame a frame ou se sera implementado agrupamento por peca;
2. atualizar a documentacao de Modbus para refletir que a runtime publica a classe final.

## Recomendacao de migracao

Para a proxima S6 com segmentacao nova:

1. manter a S5 intacta;
2. manter a S6 com `Z1..Z7` e `orange_edge_safe`;
3. manter os campos Modbus antigos e as novas saidas `z1_int..z7_int`;
4. gerar lote offline comparando S5/S6 em imagens conferidas;
5. medir tempo por etapa;
6. treinar/validar um classificador novo usando features de `Z1..Z7`;
7. so depois montar bundle CVU300 com script e modelos.
