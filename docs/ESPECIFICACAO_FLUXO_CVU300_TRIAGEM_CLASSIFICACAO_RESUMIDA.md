# Especificacao Resumida do Fluxo da CVU300

Salvo em 2026-04-07.

## Objetivo

Definir como a runtime da CVU300 deve agir a partir da triagem inicial da imagem:

- `SC` = sem carcaca
- `CV` = carcaca virada
- `CE` = carcaca esquerda
- `CD` = carcaca direita

## Regra Principal

A triagem acontece antes do pipeline de gordura.

Fluxo:

```text
Frame
  -> triagem: SC / CV / CE / CD

SC -> Classe 08 -> nao segmenta carcaca -> nao segmenta gordura
CV -> Classe 07 -> nao segmenta gordura
CE/CD -> pipeline normal -> segmenta carcaca -> segmenta gordura -> classifica 01..06
```

## Significado dos Ramos

### SC

- nao ha carcaca valida no frame
- classe final: `08-Sem_Classificacao`
- nao segmenta carcaca
- nao segmenta gordura
- nao calcula ROIs
- todos os campos de gordura/ROI ficam zerados

### CV

- ha carcaca, mas a peca esta virada
- classe final: `07-Nao_Identificada`
- nao segmenta gordura
- nao calcula ROIs de gordura
- todos os campos de gordura/ROI ficam zerados

### CE

- ha carcaca valida esquerda
- segue pipeline normal
- classe final vem do classificador de gordura: `01..06`

### CD

- ha carcaca valida direita
- segue pipeline normal
- classe final vem do classificador de gordura: `01..06`

## Classes Finais

- `01-Ausente`
- `02-Escassa`
- `03-Escassa Mais`
- `04-Mediana`
- `05-Uniforme`
- `06-Excessiva`
- `07-Nao_Identificada`
- `08-Sem_Classificacao`

Regra:

- `SC` sempre vira `08`
- `CV` sempre vira `07`
- `CE/CD` entram no classificador e podem virar `01..06`

## Entradas da Runtime

- frame da camera
- flags de automacao:
  - `habilita_save_img_orig_int`
  - `habilita_save_img_audit_int`
  - `habilita_save_log_csv_int`
  - `habilita_send_ftp_int`
- modelo de triagem 4 classes:
  - `SC`
  - `CV`
  - `CE`
  - `CD`

## Saidas Modbus

Campos existentes:

- `orientacao_int`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int` a `roi_4_int`
- `roi_1_esquerda_int` a `roi_4_esquerda_int`
- `roi_1_direita_int` a `roi_4_direita_int`
- `tempo_analise_ms`

Campo recomendado:

- `classe_num`

Opcional:

- `triagem_int`
  - `0 = SC`
  - `1 = CE`
  - `2 = CD`
  - `3 = CV`

### Preenchimento por caso

#### SC

- `classe_num = 8`
- gordura e ROIs = `0`
- `orientacao_int = 0` ou usar `triagem_int = 0`

#### CV

- `classe_num = 7`
- gordura e ROIs = `0`
- `orientacao_int = 3`

#### CE/CD

- `classe_num = 1..6`
- gordura e ROIs preenchidos normalmente
- `orientacao_int = 1` ou `2`

## Regra de Nome dos Arquivos

Sugestao:

```text
{timestamp}-{sigla}-AUDIT_{SUFIXO}.png
```

### SC

```text
2026-04-06-06-33-30-315598-SC-SEM_CLASSIFICACAO.png
2026-04-06-06-33-30-315598-SC-AUDIT_SEM_CLASSIFICACAO.png
```

### CV

```text
2026-04-06-06-33-30-315598-CV-NAO_IDENTIFICADA.png
2026-04-06-06-33-30-315598-CV-AUDIT_NAO_IDENTIFICADA.png
```

### CE/CD

Exemplos:

```text
2026-04-06-06-33-30-315598-CE-MEDIANA.png
2026-04-06-06-33-30-315598-CE-AUDIT_MEDIANA.png
2026-04-06-06-33-30-315598-CD-ESCASSA.png
2026-04-06-06-33-30-315598-CD-AUDIT_ESCASSA.png
2026-04-06-06-33-30-315598-CE-EXCESSIVA.png
2026-04-06-06-33-30-315598-CE-AUDIT_EXCESSIVA.png
```

## Quais Imagens Salvar

### Original

Se `habilita_save_img_orig_int = 1`:

- salvar original em `SC`
- salvar original em `CV`
- salvar original em `CE/CD`

### Audit

Se `habilita_save_img_audit_int = 1`:

- `SC`: audit simples com `SEM_CLASSIFICACAO`
- `CV`: audit simples com `NAO_IDENTIFICADA`
- `CE/CD`: audit completo com overlay e classe

## CSV

Se `habilita_save_log_csv_int = 1`, gravar uma linha por frame final.

Campos recomendados:

- `triagem_sigla`
- `orientacao_sigla`
- `classe_num`
- `classe_texto`
- `motivo_fluxo`
- `gordura_total_int`
- `gordura_esquerda_int`
- `gordura_direita_int`
- `roi_1_int` a `roi_4_int`
- `tempo_analise_ms`

### Valores por caso

#### SC

- `triagem_sigla=SC`
- `classe_num=8`
- `classe_texto=Sem_Classificacao`
- `motivo_fluxo=sem_carcaca`
- gordura e ROIs = `0`

#### CV

- `triagem_sigla=CV`
- `classe_num=7`
- `classe_texto=Nao_Identificada`
- `motivo_fluxo=carcaca_virada`
- gordura e ROIs = `0`

#### CE/CD

- `triagem_sigla=CE` ou `CD`
- `classe_num=1..6`
- `classe_texto=classe final`
- `motivo_fluxo=classificacao_normal`

## FTP

Se `habilita_send_ftp_int = 1`, enviar apenas o que foi realmente gerado:

- original, se existir
- audit, se existir
- CSV, se existir

## Pontos Pendentes

- retreinar o modelo de triagem/orientacao no novo formato de imagem
- confirmar se `SC` vai usar `orientacao_int = 0` ou um `triagem_int` separado
- confirmar com o Nelson o nome final do audit de `SC`

## Regra Mais Importante

- `SC` nao processa nada visual e vira `08`
- `CV` nao processa gordura e vira `07`
- `CE/CD` seguem o pipeline normal
