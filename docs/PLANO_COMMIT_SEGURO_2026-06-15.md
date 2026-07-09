# Plano de commit seguro em 2026-06-15

Este plano foi preparado para organizar o repositorio sem apagar, restaurar, mover, stagear ou commitar arquivos automaticamente.

## Estado atual resumido

- Arquivos modificados versionados: 6
- Arquivos novos visiveis: 94
- Arquivos versionados marcados como deletados: 1353
- `banco de dados/`, `resultados/` e `.idea/` ja estao ignorados pelo `.gitignore`

## Commit 1 recomendado: organizacao segura

Este commit e o menor e mais seguro. Ele registra apenas a reducao de ruido do Git e a documentacao da triagem.

Arquivos:

- `.gitignore`
- `docs/TRIAGEM_REPOSITORIO_2026-06-15.md`
- `docs/PLANO_COMMIT_SEGURO_2026-06-15.md`

Comando sugerido, sem executar automaticamente:

```bash
git add .gitignore docs/TRIAGEM_REPOSITORIO_2026-06-15.md docs/PLANO_COMMIT_SEGURO_2026-06-15.md
git commit -m "Organiza triagem segura do repositorio Prima Foods"
```

## Commit 2 recomendado: runtime e deploy atual

Este commit deve vir depois de confirmar que o runtime oficial e mesmo `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`.

Arquivos candidatos fortes:

- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`
- `docs/BUNDLE_DEPLOY_CVU300_2026-05-05.md`
- `docs/REPO_MAP_2026-05-05.md`
- `deploy/cvu300_runtime_atual_2026-05-05/Arquivo.zip`
- `deploy/cvu300_runtime_atual_2026-05-05/docs/BUNDLE_DEPLOY_CVU300_2026-05-05.md`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_base_svc_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_ordinal_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_specialist_234_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_specialist_45_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/script_prima_foods_ R23894827.py`

Observacao: o nome `script_prima_foods_ R23894827.py` dentro de `deploy/` deve ser confirmado antes do commit, porque tem espaco antes da versao.

## Arquivos modificados que precisam de revisao

Estes arquivos ja eram versionados e estao modificados:

- `.gitignore`
- `AGENTS.md`
- `docs/ESCOPO_CVU300.md`
- `docs/VARIAVEIS_SAIDA_REST_API.md`
- `docs/prima-foods-context-2026-03-12.md`
- `scripts/testar_percentual_gordura.py`

Recomendacao:

- `.gitignore`: incluir no Commit 1.
- `AGENTS.md`: provavel ajuste bom, mas revisar junto com instrucoes do agente.
- `docs/prima-foods-context-2026-03-12.md`: provavel atualizacao importante de contexto, revisar e versionar.
- `docs/ESCOPO_CVU300.md` e `docs/VARIAVEIS_SAIDA_REST_API.md`: revisar porque alteram contrato/documentacao de saida.
- `scripts/testar_percentual_gordura.py`: revisar separadamente; a alteracao e grande e parece experimental.

## Arquivos novos visiveis

### Deploy

- `deploy/cvu300_runtime_atual_2026-05-05/Arquivo.zip`
- `deploy/cvu300_runtime_atual_2026-05-05/docs/BUNDLE_DEPLOY_CVU300_2026-05-05.md`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_base_svc_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_ordinal_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_specialist_234_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_multidia_specialist_45_runtime_current.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `deploy/cvu300_runtime_atual_2026-05-05/script_prima_foods_ R23894827.py`

### Docs

- `docs/BUNDLE_DEPLOY_CVU300_2026-05-05.md`
- `docs/CHECKLIST_IMPLEMENTACAO_RUNTIME_CVU300_2026-04-08.md`
- `docs/ESPECIFICACAO_FLUXO_CVU300_TRIAGEM_CLASSIFICACAO.md`
- `docs/ESPECIFICACAO_FLUXO_CVU300_TRIAGEM_CLASSIFICACAO_RESUMIDA.md`
- `docs/ESTUDO_CARCACA_SEM_GRABCUT_2026-04-09.md`
- `docs/EXEMPLOS_CSV_E_NOMES_IMAGENS_CVU300.md`
- `docs/GORDURA_RELATIVE_WARM_V4.md`
- `docs/INSTRUCOES_DEPLOY_NELSON_CVU300_2026-04-08.md`
- `docs/MODELO_TRIAGEM_CARCACA_4CLASSES_2026-04-08.md`
- `docs/PLANO_COMMIT_SEGURO_2026-06-15.md`
- `docs/REPO_MAP_2026-05-05.md`
- `docs/TRIAGEM_REPOSITORIO_2026-06-15.md`
- `docs/VARIAVEIS_MODBUS_PRIMA_FOODS.txt`
- `docs/VARIAVEIS_MODBUS_PRIMA_FOODS_ENDERECOS_SUGERIDOS.txt`
- `docs/lote_overlay_gordura_20_v15_contorno.txt`

### Models

- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- `models/prima_orientacao_grabcut_crop_et.pkl`
- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_triagem_carcaca_4classes_centroid.npz`
- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`

Observacao: a runtime atual referencia os `.npz` listados no Commit 2. O `.pkl` e o modelo `centroid` devem ser revisados antes de versionar.

### Scripts

- `scripts/analisar_erros_classificador_manual_02_04.py`
- `scripts/analisar_espacos_cor_gordura.py`
- `scripts/analisar_resultado_lote_runtime_manual.py`
- `scripts/analisar_rotulacao_manual_orientacao_runtime.py`
- `scripts/aplicar_classificadores_multidia_31_01.py`
- `scripts/auditar_rotulos_orientacao_db.py`
- `scripts/auditar_runtime_manual_02_04.py`
- `scripts/augmentar_classe_sc.py`
- `scripts/avaliar_blend_stack_raw_fullres.py`
- `scripts/avaliar_blend_stack_raw_fullres_nested.py`
- `scripts/avaliar_hibrido_especialistas_anatomico_fullres.py`
- `scripts/avaliar_hibrido_especialistas_raw_fullres.py`
- `scripts/avaliar_modelos_focados_multidia.py`
- `scripts/avaliar_ordinal_raw_fullres.py`
- `scripts/avaliar_pipeline_especializado_45_6.py`
- `scripts/avaliar_regua_manual_anatomica_fullres.py`
- `scripts/avaliar_regua_manual_anatomica_v2_fullres.py`
- `scripts/avaliar_runtime_selecao_paralelo.py`
- `scripts/benchmark_carcaca_cascata_200ms_atipicos.py`
- `scripts/benchmark_carcaca_exploratorio.py`
- `scripts/benchmark_carcaca_grabcut_plate_seed_atipicos.py`
- `scripts/benchmark_carcaca_grabcut_plate_seed_rotulacao.py`
- `scripts/benchmark_carcaca_hibrido_atipicos.py`
- `scripts/benchmark_carcaca_lab_score_atipicos.py`
- `scripts/benchmark_carcaca_lsh_rotulacao.py`
- `scripts/benchmark_carcaca_otsu_plate_atipicos.py`
- `scripts/benchmark_carcaca_plate_dualbg_rotulacao.py`
- `scripts/benchmark_carcaca_refino_borda_atipicos.py`
- `scripts/benchmark_carcaca_s_rotulacao.py`
- `scripts/benchmark_contorno_novo_db_24_03.py`
- `scripts/buscar_modelos_multidia_classes_raras.py`
- `scripts/buscar_regra_classe5_conservadora.py`
- `scripts/buscar_regra_classe6_conservadora.py`
- `scripts/comparar_base_manual_02_04.py`
- `scripts/comparar_modelos_triagem_4classes.py`
- `scripts/comparar_runtime_base_manual_02_04.py`
- `scripts/consolidar_db_geral_frigorifico_runtime.py`
- `scripts/curar_pseudorotulos_carcaca.py`
- `scripts/estudo_bancos_frigorifico_pdf.py`
- `scripts/estudo_carcaca_2026_03_27.py`
- `scripts/estudo_carcaca_sem_grabcut.py`
- `scripts/estudo_carcaca_variantes_reto_esquerdo.py`
- `scripts/exportar_modelos_runtime_multidia_current.py`
- `scripts/extrair_contorno_carcaca_leve.py`
- `scripts/gerar_overlays_lote_revisao_visual.py`
- `scripts/gerar_pseudorotulos_carcaca.py`
- `scripts/gerar_resultados_runtime_base_manual_02_04.py`
- `scripts/gerar_resultados_runtime_manual_02_04_alt_carcaca.py`
- `scripts/gerar_samples_segmentacao_manual_02_04.py`
- `scripts/preparar_estudo_visual_classes_manual_02_04.py`
- `scripts/preparar_pasta_rotulacao_orientacao_runtime.py`
- `scripts/prima_foods_visual_estimator.py`
- `scripts/run_estudo_4dias_abril_conferidos_runtime_atual.sh`
- `scripts/run_estudo_4dias_runtime_atual.sh`
- `scripts/run_estudo_bancos_frigorifico_2026_04_28.sh`
- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
- `scripts/treinar_classificador_hierarquico_anatomico_fullres.py`
- `scripts/treinar_classificador_manual_02_04.py`
- `scripts/treinar_classificador_raw_anatomico_fullres.py`
- `scripts/treinar_modelo_orientacao_db.py`
- `scripts/treinar_modelo_triagem_carcaca_4classes.py`
- `scripts/visualizar_espacos_cor_rotulacao.py`

## Fora do commit por enquanto

As 1353 delecoes nao devem entrar em nenhum commit sem decisao explicita.

Distribuicao das delecoes:

- `Abate 18-02-26 - Versão 7C5JT2S4/`: 1136 arquivos
- `rotulacao_manual_orientacao_15_2026-03-17/`: 158 arquivos
- `resultados/`: 52 arquivos
- `scripts/`: 3 arquivos
- `amostras/`: 3 arquivos
- `legado/`: 1 arquivo

Tambem ficam fora por enquanto os bancos e resultados locais ignorados:

- `banco de dados/`
- `resultados/`
- `.idea/`

## Proxima decisao

A proxima acao segura e fazer apenas o Commit 1. Depois disso, revisar o Commit 2 olhando o conteudo do runtime e do bundle antes de qualquer commit maior.
