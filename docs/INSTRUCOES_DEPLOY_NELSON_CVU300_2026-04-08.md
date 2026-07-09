# Instrucoes de Deploy da CVU300

Salvo em 2026-04-08.

## 

1. Fazer backup do script atual da CVU300 antes de substituir.
2. Substituir o runtime pelo arquivo novo.
3. Copiar o modelo para a pasta `models/` com este nome exato:
   - `prima_triagem_carcaca_4classes_sgd_runtime.npz`
4. Garantir que o caminho relativo `models/prima_triagem_carcaca_4classes_sgd_runtime.npz` exista no projeto da CVU300.
5. Criar/mapear duas novas saídas `int` na interface/Modbus:
   - `classe_num`
   - `triagem_int`
6. Não precisa criar novas entradas de interface. As entradas continuam:
   - `habilita_save_img_orig_int`
   - `habilita_save_img_audit_int`
   - `habilita_save_log_csv_int`
   - `habilita_send_ftp_int`
7. Manter as saídas antigas já existentes como estavam.

## Semantica das novas saidas

### `triagem_int`

- `0 = SC`
- `1 = CE`
- `2 = CD`
- `3 = CV`

### `classe_num`

- `1 = Ausente`
- `2 = Escassa`
- `3 = Escassa Mais`
- `4 = Mediana`
- `5 = Uniforme`
- `6 = Excessiva`
- `7 = Nao Identificada`
- `8 = Sem Classificacao`

## Fluxo novo

- `SC -> não segmenta carcaça nem gordura -> classe_num = 8`
- `CV -> não segmenta carcaça nem gordura -> classe_num = 7`
- `CE/CD -> segmenta carcaça e gordura normalmente -> classifica 1..6`

## Nomes das imagens

### SC

- original: `{timestamp}-SC-SEM_CLASSIFICACAO.png`
- audit: `{timestamp}-SC-AUDIT_SEM_CLASSIFICACAO.png`

### CV

- original: `{timestamp}-CV-NAO_IDENTIFICADA.png`
- audit: `{timestamp}-CV-AUDIT_NAO_IDENTIFICADA.png`

### CE/CD

- original: `{timestamp}-CE-{CLASSE}.png` ou `{timestamp}-CD-{CLASSE}.png`
- audit: `{timestamp}-CE-AUDIT_{CLASSE}.png` ou `{timestamp}-CD-AUDIT_{CLASSE}.png`

## O que validar apos deploy

- `SC` gera `triagem_int = 0` e `classe_num = 8`
- `CV` gera `triagem_int = 3` e `classe_num = 7`
- `CE/CD` continuam gerando gordura, ROIs e classe `1..6`
- CSV sai com nome e caminho das imagens
- nomes original e audit saem com a classe no nome
