# Release: modelo de triagem CE/CD/CV/SC trocado para LogisticRegression

Data: 2026-07-10

## O que mudou

Runtime: `scripts/runtime_cvu300/script_prima_foods_7C5JT5S6.py` (mesma versao `R7C5JT5S6`, sem mudanca de logica de negocio/Modbus/FTP).

1. **Modelo de triagem trocado.** `models/prima_triagem_carcaca_4classes_sgd_runtime.npz` agora contem o candidato treinado em `LogisticRegression` (nao mais `SGDClassifier`), treinado no dataset corrigido `Separação de Carcaças - CE_CD_CV_SC_2`.
   - O **nome do arquivo continua o mesmo** (`..._sgd_runtime.npz`) de proposito, porque e o caminho fixo esperado pela CVU300 (ver `docs/INSTRUCOES_DEPLOY_NELSON_CVU300_2026-04-08.md`). O nome ficou desatualizado (diz `sgd`, mas o conteudo e `logreg`) — nao renomeei pra nao mexer no contrato de deploy. Se cham​ar atencao no futuro, o correto e so lembrar que o nome nao reflete mais o treinador.
   - Feature extraida e exatamente a mesma que a runtime ja usava (`extract_triagem_feature`: resize `28x64`, cinza+gradientes+bandas+histograma RGB `12 bins`). Nenhum codigo de feature mudou.
2. **Guarda anti-falso-CV desativada.** Nova flag `TRIAGEM_GUARD_ANTI_CV_ENABLED = False`. A guarda anti-SC continua ativa (`TRIAGEM_GUARDS_ENABLED = True`).

## Por que

Ver `docs/TESTE_CANDIDATOS_TRIAGEM_TESTE_MANUAL_2026-07-09.md` para o experimento completo. Resumo:

- Um teste manual real e novo (214 imagens, classificadas a mao por Matheus, vindas de `09-06 - OK`/`11-06 - OK` + reforco manual de `CV`, sem sobreposicao com o treino) mostrou que o modelo antigo (SGD, dataset antigo) acerta 97.2% com guardas.
- Retreinando a mesma feature no dataset `_2` (corrigido/renomeado nesse mesmo ciclo de trabalho), praticamente qualquer treinador linear bate 100% nesse teste, de forma estavel entre seeds.
- Ao rodar o modelo novo com as guardas antigas ligadas, a guarda anti-falso-CV (calibrada pro vies do SGD antigo) comecou a **converter CV real em CD** (10 dos 21 casos CV do teste manual viraram CD por causa da guarda). Isso e grave porque, pelo fluxo de producao (`INSTRUCOES_DEPLOY_NELSON_CVU300`), `CD` segmenta gordura e classifica `1..6`, enquanto `CV` nao segmenta nada — ou seja, a guarda faria a CVU300 segmentar gordura em carcacas viradas.
- Desativando so essa guarda, o modelo novo volta a 100% no teste manual.

## Validacao

- `resultados/teste_candidatos_triagem_teste_manual_2026-07-09/` — comparacao completa de candidatos.
- Verificacao final (modelo promovido + guarda anti-CV desativada, guarda anti-SC ativa, replicando a matematica exata de `predict_triagem_model`/`aplicar_guardas_triagem`): **214/214 (100%)** no teste manual.
- **Sem exemplo de `SC` no teste manual** — essa fronteira nao foi validada neste ciclo (risco aceito por decisao do Matheus).

## Backup / rollback

Backups criados antes da troca, com timestamp `20260710_102453`:

- `models/prima_triagem_carcaca_4classes_sgd_runtime__backup_20260710_102453.npz`
- `deploy/cvu300_runtime_R7C5JT5S6_2026-06-22/models/prima_triagem_carcaca_4classes_sgd_runtime__backup_20260710_102453.npz`

Para reverter: copiar o backup de volta por cima de `prima_triagem_carcaca_4classes_sgd_runtime.npz` (nos dois lugares) e voltar `TRIAGEM_GUARD_ANTI_CV_ENABLED` para `True` nos dois scripts (`scripts/runtime_cvu300/script_prima_foods_7C5JT5S6.py` e `deploy/cvu300_runtime_R7C5JT5S6_2026-06-22/script_prima_foods_7C5JT5S6.py`).

## Onde isso vive

- **Repositorio de pesquisa** (este repo): `models/`, `scripts/*.py` soltos (estudos/treino/exportacao), `resultados/`, `docs/` — historico completo de experimentos, incluindo modelos candidatos que nunca foram promovidos.
- **Bundle de producao**: `deploy/cvu300_runtime_R7C5JT5S6_2026-06-22/` — copia isolada de script + `models/` que e o que de fato vai (ou ja foi) pra maquina fisica via Nelson, seguindo `docs/INSTRUCOES_DEPLOY_NELSON_CVU300_2026-04-08.md`. Essa troca de modelo foi aplicada nos dois lugares.

## Pendente

- Nao ha exemplo de `SC` no teste manual novo; se quiser fechar essa lacuna, separar uma amostra real de `SC`.
- Bundle de deploy `R7C5JT5S6_2026-06-22` estava desatualizado em relacao ao script fonte atual (faltavam as zonas anatomicas `Z1..Z7` adicionadas em 2026-06-23) mesmo antes desta troca — isso e independente da troca do modelo de triagem, mas vale um release novo do bundle se as zonas `Z1..Z7` forem para producao.
