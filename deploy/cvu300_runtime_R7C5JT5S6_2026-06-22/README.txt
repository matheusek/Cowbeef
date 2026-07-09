Prima Foods CVU300 runtime bundle

Release: R7C5JT5S6
Date: 2026-06-22

Conteudo:
- script_prima_foods_7C5JT5S6.py
- models/prima_orientacao_grabcut_crop_logreg_runtime.npz
- models/prima_triagem_carcaca_4classes_sgd_runtime.npz
- models/prima_multidia_base_svc_runtime_current.npz
- models/prima_multidia_ordinal_runtime_current.npz
- models/prima_multidia_specialist_45_runtime_current.npz
- models/prima_multidia_specialist_234_runtime_current.npz
- docs/RELEASE_CVU300_R7C5JT5S6_2026-06-22.md

Uso:
- manter a mesma estrutura de pastas ao copiar para a CVU300
- o script referencia os modelos por caminho relativo em `models/`
- a `R7C5JT5S5` permanece como rollback separado

Observacao:
- este bundle foi montado para ficar autocontido no lado operacional
- nao altera a runtime de rollback
