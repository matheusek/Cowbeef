# Exemplos de CSV e Nomes de Imagens da CVU300

Salvo em 2026-04-08.

## Regra de nomes

### SC

- original: `{timestamp}-SC-SEM_CLASSIFICACAO.png`
- audit: `{timestamp}-SC-AUDIT_SEM_CLASSIFICACAO.png`

### CV

- original: `{timestamp}-CV-NAO_IDENTIFICADA.png`
- audit: `{timestamp}-CV-AUDIT_NAO_IDENTIFICADA.png`

### CE ou CD

- original: `{timestamp}-CE-{CLASSE}.png` ou `{timestamp}-CD-{CLASSE}.png`
- audit:
  - `{timestamp}-CE-AUDIT_ESCASSA.png`
  - `{timestamp}-CD-AUDIT_MEDIANA.png`
  - `{timestamp}-CE-AUDIT_EXCESSIVA.png`

## Campos registrados no CSV

- `timestamp`
- `arquivo_original`
- `caminho_original`
- `arquivo_audit`
- `caminho_audit`
- `tempo_analise_ms`
- `triagem_int`
- `triagem_sigla`
- `orientacao_int`
- `orientacao_str`
- `classe_num`
- `classe_texto`
- `score_gordura`
- `motivo_fluxo`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int` a `roi_4_int`
- `roi_1_esquerda_int` a `roi_4_esquerda_int`
- `roi_1_direita_int` a `roi_4_direita_int`

## Exemplo SC

```text
timestamp=2026-04-08 10:15:22.123456
arquivo_original=2026-04-08-10-15-22-123456-SC-SEM_CLASSIFICACAO.png
caminho_original=/.../auditabilidade/imagens/2026-04-08
arquivo_audit=2026-04-08-10-15-22-123456-SC-AUDIT_SEM_CLASSIFICACAO.png
caminho_audit=/.../auditabilidade/imagens/2026-04-08
tempo_analise_ms=34
triagem_int=0
triagem_sigla=SC
orientacao_int=0
orientacao_str=SC
classe_num=8
classe_texto=08-Sem Classificacao
score_gordura=0.00
motivo_fluxo=sem_carcaca
gordura_total_int=0
gordura_esquerda_int=0
gordura_direita_int=0
roi_1_int=0
roi_2_int=0
roi_3_int=0
roi_4_int=0
```

## Exemplo CV

```text
timestamp=2026-04-08 10:15:25.654321
arquivo_original=2026-04-08-10-15-25-654321-CV-NAO_IDENTIFICADA.png
caminho_original=/.../auditabilidade/imagens/2026-04-08
arquivo_audit=2026-04-08-10-15-25-654321-CV-AUDIT_NAO_IDENTIFICADA.png
caminho_audit=/.../auditabilidade/imagens/2026-04-08
tempo_analise_ms=41
triagem_int=3
triagem_sigla=CV
orientacao_int=3
orientacao_str=CV
classe_num=7
classe_texto=07-Nao Identificada
score_gordura=0.00
motivo_fluxo=carcaca_virada
gordura_total_int=0
gordura_esquerda_int=0
gordura_direita_int=0
roi_1_int=0
roi_2_int=0
roi_3_int=0
roi_4_int=0
```

## Exemplo CE classificada

```text
timestamp=2026-04-08 10:15:31.777888
arquivo_original=2026-04-08-10-15-31-777888-CE-MEDIANA.png
caminho_original=/.../auditabilidade/imagens/2026-04-08
arquivo_audit=2026-04-08-10-15-31-777888-CE-AUDIT_MEDIANA.png
caminho_audit=/.../auditabilidade/imagens/2026-04-08
tempo_analise_ms=168
triagem_int=1
triagem_sigla=CE
orientacao_int=1
orientacao_str=CE
classe_num=4
classe_texto=04-Mediana
score_gordura=14.82
motivo_fluxo=classificacao_normal
gordura_total_int=16
gordura_esquerda_int=18
gordura_direita_int=12
roi_1_int=20
roi_2_int=17
roi_3_int=13
roi_4_int=9
roi_1_esquerda_int=22
roi_2_esquerda_int=19
roi_3_esquerda_int=14
roi_4_esquerda_int=11
roi_1_direita_int=17
roi_2_direita_int=14
roi_3_direita_int=11
roi_4_direita_int=7
```
