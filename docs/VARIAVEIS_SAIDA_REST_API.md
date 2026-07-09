# Variaveis de Saida para REST API

## Tabela

| Grupo | Variavel | Tipo | Valores | Significado |
|---|---|---|---:|---|
| Tempo | `tempo_analise_ms` | `int` | `0..65535` | Tempo da analise visual da imagem em milissegundos |
| Orientacao | `orientacao_int` | `int` | `1` | `CARCACA ESQUERDA` |
| Orientacao | `orientacao_int` | `int` | `2` | `CARCACA DIREITA` |
| Orientacao | `orientacao_int` | `int` | `3` | `CARCACA VIRADA` |
| Totais | `gordura_total_int` | `int` | `0..100` | Percentual total de gordura da carcaca |
| Totais | `gordura_esquerda_int` | `int` | `0..100` | Percentual de gordura no lado esquerdo da divisao central |
| Totais | `gordura_direita_int` | `int` | `0..100` | Percentual de gordura no lado direito da divisao central |
| ROI | `roi_1_int` | `int` | `0..100` | Percentual de gordura da ROI 1 |
| ROI | `roi_2_int` | `int` | `0..100` | Percentual de gordura da ROI 2 |
| ROI | `roi_3_int` | `int` | `0..100` | Percentual de gordura da ROI 3 |
| ROI | `roi_4_int` | `int` | `0..100` | Percentual de gordura da ROI 4 |
| ROI Esquerda | `roi_1_esquerda_int` | `int` | `0..100` | Percentual de gordura da ROI 1 no lado esquerdo |
| ROI Esquerda | `roi_2_esquerda_int` | `int` | `0..100` | Percentual de gordura da ROI 2 no lado esquerdo |
| ROI Esquerda | `roi_3_esquerda_int` | `int` | `0..100` | Percentual de gordura da ROI 3 no lado esquerdo |
| ROI Esquerda | `roi_4_esquerda_int` | `int` | `0..100` | Percentual de gordura da ROI 4 no lado esquerdo |
| ROI Direita | `roi_1_direita_int` | `int` | `0..100` | Percentual de gordura da ROI 1 no lado direito |
| ROI Direita | `roi_2_direita_int` | `int` | `0..100` | Percentual de gordura da ROI 2 no lado direito |
| ROI Direita | `roi_3_direita_int` | `int` | `0..100` | Percentual de gordura da ROI 3 no lado direito |
| ROI Direita | `roi_4_direita_int` | `int` | `0..100` | Percentual de gordura da ROI 4 no lado direito |

## Observacoes

- Todos os campos de gordura sao inteiros de `0` a `100`.
- `tempo_analise_ms` e um inteiro em milissegundos referente ao processamento da analise visual da imagem.
- `orientacao_int` deve ser tratado como enumeracao fixa.
- Os campos `roi_*_int` representam o valor inteiro pronto para integracao com automacao.
- Os campos `roi_*_esquerda_int` e `roi_*_direita_int` permitem separar a leitura por lado da carcaca.

## Exemplo de Payload

```json
{
  "tempo_analise_ms": 137,
  "orientacao_int": 2,
  "gordura_total_int": 88,
  "gordura_esquerda_int": 84,
  "gordura_direita_int": 91,
  "roi_1_int": 90,
  "roi_2_int": 95,
  "roi_3_int": 92,
  "roi_4_int": 86,
  "roi_1_esquerda_int": 87,
  "roi_2_esquerda_int": 93,
  "roi_3_esquerda_int": 92,
  "roi_4_esquerda_int": 84,
  "roi_1_direita_int": 93,
  "roi_2_direita_int": 97,
  "roi_3_direita_int": 92,
  "roi_4_direita_int": 88
}
```
