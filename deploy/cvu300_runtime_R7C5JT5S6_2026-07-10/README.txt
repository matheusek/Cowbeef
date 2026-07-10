Prima Foods CVU300 runtime bundle

Release: R7C5JT5S6
Date: 2026-07-10
Baseado em: deploy/cvu300_runtime_R7C5JT5S6_2026-06-22 (mesma versao de script)

O que mudou em relacao ao bundle de 2026-06-22:
- models/prima_triagem_carcaca_4classes_sgd_runtime.npz trocado: agora e um
  candidato LogisticRegression (feature identica a runtime, so o treinador e
  os pesos mudaram), treinado no dataset corrigido "Separação de Carcaças -
  CE_CD_CV_SC_2". Nome do arquivo mantido de proposito (contrato fixo da
  CVU300), mesmo o conteudo nao sendo mais SGD.
- script_prima_foods_7C5JT5S6.py: guarda anti-falso-CV desativada
  (TRIAGEM_GUARD_ANTI_CV_ENABLED = False). A guarda anti-falso-SC continua
  ativa. Motivo: a guarda antiga foi calibrada pro vies do modelo SGD
  anterior e, com o modelo novo, estava convertendo CV real em CD.
- Nenhuma outra logica (Modbus, FTP, CSV, zonas Z1..Z7, classificacao 1..6)
  foi alterada.

Ver detalhes e numeros de validacao em:
docs/RELEASE_TRIAGEM_LOGREG_CVU300_2026-07-10.md

Conteudo deste bundle:
- script_prima_foods_7C5JT5S6.py
- models/prima_orientacao_grabcut_crop_logreg_runtime.npz
- models/prima_triagem_carcaca_4classes_sgd_runtime.npz
- models/prima_multidia_base_svc_runtime_current.npz
- models/prima_multidia_ordinal_runtime_current.npz
- models/prima_multidia_specialist_45_runtime_current.npz
- models/prima_multidia_specialist_234_runtime_current.npz
- docs/RELEASE_TRIAGEM_LOGREG_CVU300_2026-07-10.md

Uso:
- manter a mesma estrutura de pastas ao copiar para a CVU300 (script na raiz
  do projeto, modelos em models/ no mesmo nivel, igual aos bundles
  anteriores)
- o script referencia os modelos por caminho relativo em `models/` via
  get_path()
- nao ha nenhum arquivo de backup neste bundle de proposito; os backups do
  modelo antigo ficam no repositorio de pesquisa (models/*__backup_*.npz),
  nao precisam ir para a CVU300
- a `R7C5JT5S5` continua no diretorio da CVU300 como rollback direto
- se precisar reverter so o modelo de triagem, usar o backup indicado em
  docs/RELEASE_TRIAGEM_LOGREG_CVU300_2026-07-10.md e voltar
  TRIAGEM_GUARD_ANTI_CV_ENABLED para True
