# Escopo CVU300

## Objetivo

Implementar um fluxo de inspecao na CVU300 que, a cada frame recebido da camera:

- analisa a carcaca
- define a orientacao como `CE`, `CD` ou `CV`
- calcula percentuais de gordura
- gera duas imagens
- grava uma linha no CSV diario
- envia duas imagens por FTP

## Regra de Operacao

- O loop do script e orientado a frame.
- Cada iteracao acontece somente quando a camera entrega uma nova imagem.
- O sistema trabalha com uma camera apenas.
- Nao ha integracao por Modbus/protocolo para publicar resultados.
- A saida oficial do processo sera:
  - imagens
  - CSV diario
  - FTP

## Saidas Obrigatorias

### 1. Imagens

Para cada inspecao finalizada, gerar:

- `imagem original`
- `imagem audit`

Pasta local:

- `get_path("auditabilidade/imagens")`

Padrao de nome:

- original: `YYYY-MM-DD-HH-MM-SS-CEouCDouCV-Classe.png`
- audit: `YYYY-MM-DD-HH-MM-SS-CEouCDouCV-Classe-AUDIT.png`

Exemplos:

- `2026-03-17-16-31-22-CE-Escassa.png`
- `2026-03-17-16-31-22-CE-Escassa-AUDIT.png`

### 2. CSV diario

Pasta local:

- `get_path("auditabilidade/csv")`

Nome do arquivo:

- `YYYY-MM-DD-resultados.csv`

Exemplo:

- `2026-03-17-resultados.csv`

Regra de gravacao:

- um arquivo por dia
- modo `append`
- cabecalho so na criacao do arquivo
- cada linha representa uma inspecao finalizada

## Colunas do CSV

```csv
timestamp,nome_original,nome_audit,orientacao_int,orientacao_str,classe_int,classe_str,gordura_total_int,gordura_esquerda_int,gordura_direita_int,roi_1_int,roi_2_int,roi_3_int,roi_4_int,roi_1_esquerda_int,roi_2_esquerda_int,roi_3_esquerda_int,roi_4_esquerda_int,roi_1_direita_int,roi_2_direita_int,roi_3_direita_int,roi_4_direita_int
```

## Significado das Colunas

- `timestamp`: data e hora completa da inspecao
- `nome_original`: nome do arquivo da imagem original
- `nome_audit`: nome do arquivo da imagem audit
- `orientacao_int`: orientacao numerica da carcaca
- `orientacao_str`: orientacao textual da carcaca
- `classe_int`: classe final numerica
- `classe_str`: classe final textual
- `gordura_total_int`: percentual total de gordura
- `gordura_esquerda_int`: percentual de gordura no lado esquerdo do stream
- `gordura_direita_int`: percentual de gordura no lado direito do stream
- `roi_1_int` a `roi_4_int`: percentual total por ROI
- `roi_1_esquerda_int` a `roi_4_esquerda_int`: percentual por ROI no lado esquerdo do stream
- `roi_1_direita_int` a `roi_4_direita_int`: percentual por ROI no lado direito do stream

## Convencoes de Orientacao

- `1 = CE`
- `2 = CD`
- `3 = CV`

## Convencoes de Classe

- `1 = Ausente`
- `2 = Escassa`
- `3 = Escassa-Mais`
- `4 = Mediana`
- `5 = Uniforme`
- `6 = Excessiva`
- `7 = Nao-Identificada`
- `8 = Sem-Classificacao`

## Regra dos Dados por Lado

- Os percentuais `esquerda` e `direita` sao sempre relativos ao `stream`.
- O script de visao nao reinterpreta os lados conforme `CE/CD`.
- A orientacao `CE/CD/CV` e salva separadamente.
- A leitura e uso desses dados ficam para a camada posterior de analise do processo.

## Regra do FTP

Para cada inspecao finalizada, enviar duas imagens, nesta ordem:

1. imagem original
2. imagem audit

## Responsabilidade do Script

O script da CVU300 deve:

- receber o frame
- rodar a analise
- gerar resultados num formato consistente
- salvar as duas imagens
- registrar a linha no CSV diario
- enviar as duas imagens por FTP
- manter o stream da CVU300 funcionando sem quebrar o loop
