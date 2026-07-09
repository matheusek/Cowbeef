# Bundle de Deploy CVU300

Data: 2026-05-05

## Objetivo

Preparar um bundle limpo com a runtime local atual usada nos estudos mais recentes.

Observacao importante:

- Este bundle serve para alinhar a CVU300 com a versao local atual do projeto.
- Nao representa uma nova melhoria validada do classificador.
- Os testes recentes nao encontraram uma cabeca nova melhor que o baseline atual nos 7 dias rerodados.

## Conteudo do bundle

Pasta alvo:

- `deploy/cvu300_runtime_atual_2026-05-05`

Arquivos incluidos:

- `script_prima_foods_7C5JT5S5.py`
- `models/prima_orientacao_grabcut_crop_logreg_runtime.npz`
- `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- `models/prima_multidia_base_svc_runtime_current.npz`
- `models/prima_multidia_ordinal_runtime_current.npz`
- `models/prima_multidia_specialist_45_runtime_current.npz`
- `models/prima_multidia_specialist_234_runtime_current.npz`

## Quando usar

Usar este bundle quando a CVU300 estiver atrasada em relacao ao baseline local atual e a prioridade for alinhamento operacional.

## Quando nao usar

Nao usar este bundle como argumento de que uma nova versao melhorou a classificacao.

## Passos resumidos

1. Fazer backup do script atual na CVU300.
2. Copiar o script novo para a pasta operacional.
3. Copiar os arquivos `.npz` para a pasta `models/`.
4. Conferir que os nomes dos arquivos no destino batem exatamente com os nomes abaixo:
   - `prima_orientacao_grabcut_crop_logreg_runtime.npz`
   - `prima_triagem_carcaca_4classes_sgd_runtime.npz`
   - `prima_multidia_base_svc_runtime_current.npz`
   - `prima_multidia_ordinal_runtime_current.npz`
   - `prima_multidia_specialist_45_runtime_current.npz`
   - `prima_multidia_specialist_234_runtime_current.npz`
5. Rodar validacao curta na maquina:
   - `SC`
   - `CV`
   - `CE/CD`
   - confirmacao de escrita de `CSV`
   - confirmacao de nomes das imagens

## Observacao tecnica

O runtime atual referencia explicitamente todos os modelos acima. Para alinhar a maquina com o baseline local atual, o bundle deve ser levado completo.
