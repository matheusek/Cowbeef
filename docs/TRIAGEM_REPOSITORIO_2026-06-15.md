# Triagem do repositorio em 2026-06-15

Este arquivo registra a triagem conservadora feita no estado atual do repositorio. Nenhum arquivo foi apagado, restaurado, movido ou adicionado ao stage.

## Resumo do estado antes do ajuste de ignore

- Arquivos versionados modificados: 5
- Arquivos versionados marcados como deletados: 1353
- Arquivos novos nao versionados: 50594
- Tamanho aproximado de `banco de dados/`: 16G
- Tamanho aproximado de `resultados/`: 7.8G
- Tamanho aproximado de `models/`: 7.1M
- Tamanho aproximado de `deploy/`: 6.7M
- Tamanho aproximado de `docs/`: 4.5M
- Tamanho aproximado de `scripts/runtime_cvu300/`: 156K

## Diagnostico

O problema principal nao parece ser codigo quebrado. O problema e separacao fraca entre:

- codigo e documentacao que provavelmente devem ir para Git;
- modelos pequenos usados pela runtime;
- bancos de imagem locais;
- saidas experimentais volumosas;
- arquivos antigos versionados que foram removidos do disco.

O `.gitignore` estava quase vazio, entao o Git mostrava `banco de dados/`, `resultados/` e `.idea/` como milhares de arquivos novos. Isso tornava dificil enxergar o que realmente precisa de decisao.

## Mudanca segura aplicada

O `.gitignore` passou a ignorar:

- `.idea/`
- `banco de dados/`
- `resultados/`

Essas entradas afetam apenas arquivos nao versionados. Elas nao resolvem nem escondem delecoes de arquivos que ja eram rastreados pelo Git.

Resultado apos essa mudanca:

- Arquivos novos nao versionados visiveis: 93
- Distribuicao dos novos visiveis:
  - `scripts/`: 62
  - `docs/`: 14
  - `deploy/`: 9
  - `models/`: 8
- Arquivos versionados marcados como deletados: 1353

## Verificacao da runtime atual

O arquivo `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py` existe no disco, tem cabecalho com versao `R7C5JT5S5` e referencia explicitamente estes modelos:

- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`

O documento `docs/BUNDLE_DEPLOY_CVU300_2026-05-05.md` confirma o mesmo conjunto como conteudo do bundle operacional.

## Arquivos que continuam precisando de decisao

### Candidatos fortes a preservar/versionar

- `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`
- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- documentos novos em `docs/`
- scripts novos em `scripts/` ligados a treino, avaliacao e auditoria
- pacote pequeno em `deploy/cvu300_runtime_atual_2026-05-05/`

### Delecoes que precisam de confirmacao antes de qualquer acao

- `Abate 18-02-26 - Versão 7C5JT2S4/`: 1136 imagens versionadas ausentes no disco
- `rotulacao_manual_orientacao_15_2026-03-17/`: 158 arquivos versionados ausentes no disco
- `resultados/`: 52 arquivos versionados ausentes no disco
- `amostras/`: 3 arquivos versionados ausentes no disco
- `legado/script_prima_foods_cvu300_v1.txt`: ausente no disco
- scripts antigos em `scripts/runtime_cvu300/`: 3 arquivos ausentes no disco

Essas delecoes podem ser intencionais, mas tambem podem ser perda local. Por isso nao foram restauradas nem staged.

## Plano recomendado

1. Confirmar que o runtime atual oficial e `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py`.
2. Decidir se os scripts antigos da runtime devem ser removidos de vez ou recuperados do Git.
3. Versionar primeiro runtime, docs, scripts auxiliares e modelos pequenos necessarios para deploy.
4. Manter `banco de dados/` e `resultados/` fora do Git, usando relatorios/documentos para registrar experimentos importantes.
5. So depois decidir o destino das 1353 delecoes: restaurar do Git ou registrar como remocao intencional.

## Regra de seguranca

Nao usar `git clean`, `git reset --hard`, `git restore` em massa, nem `rm -rf` para essa limpeza sem uma lista fechada de arquivos e confirmacao explicita.
