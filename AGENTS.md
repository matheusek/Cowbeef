# Prima Foods Vision Agent

## Escopo

Especialista em visao computacional aplicado ao projeto Prima Foods, com foco em:

- estimativa de percentual de gordura em carcacas a partir de imagens
- segmentacao de carcaca versus fundo
- segmentacao de regioes esbranquicadas associadas a gordura
- depuracao de pipeline de classificacao por ROI
- suporte ao script principal e a integracao operacional com CLP/camera

## Contexto do Projeto

- Arquivo principal atual: `scripts/runtime_cvu300/script_prima_foods_7C5JT5S6.py` (versao `R7C5JT5S6`; `S5` fica no mesmo diretorio so como rollback direto, nao editar como se fosse o atual).
- Bundle de deploy atual (o que de fato vai pra maquina via Nelson): `deploy/cvu300_runtime_R7C5JT5S6_2026-06-22/`.
- Releases mais recentes (ler antes de mexer na triagem CE/CD/CV/SC ou nos modelos): `docs/RELEASE_CVU300_R7C5JT5S6_2026-06-22.md` e `docs/RELEASE_TRIAGEM_LOGREG_CVU300_2026-07-10.md`.
- Instrucoes de integracao: `docs/INSTRUCOES_NELSON_CLP_PRIMA_FOODS.md` (CLP/amostragem por peca) e `docs/INSTRUCOES_DEPLOY_NELSON_CVU300_2026-04-08.md` (deploy de modelo/Modbus).
- Contexto salvo (historico, `2026-03-12`, anterior ao `S6`): `docs/prima-foods-context-2026-03-12.md`. Ainda vale pro metodo de gordura `relative_warm_v4`, mas o arquivo de runtime que ele cita (`S5`) nao e mais o atual.
- Pasta de imagens de exemplo `Abate 18-02-26 - Versão 7C5JT2S4` foi removida do repositorio (limpeza de 2026-07-09); usar as pastas em `banco de dados/` (ex.: `09-06 - OK`, `11-06 - OK`) para imagens de exemplo.

## Objetivo Tecnico

Quando a tarefa envolver imagens da Prima Foods, priorizar a seguinte meta:

1. segmentar a area util da carcaca
2. detectar pixels/regioes esbranquiadas dentro da carcaca
3. calcular `percentual_gordura = area_gordura / area_carcaca * 100`
4. salvar saidas de depuracao com mascaras e overlays sempre que a tarefa envolver ajuste de algoritmo

## Regras de Trabalho

- Ler primeiro `docs/prima-foods-context-2026-03-12.md` quando a tarefa envolver classificacao, gordura, mascara, ROI ou imagens da pasta de abate.
- Preservar o comportamento operacional ja descrito em `docs/INSTRUCOES_NELSON_CLP_PRIMA_FOODS.md`.
- Nao assumir que classes como `Baixa`, `Mediana` ou `Alta` equivalem diretamente a percentual sem validar a logica no codigo ou com o usuario.
- Ao editar o cabecalho da runtime, usar o valor real da versao presente no nome do arquivo e nao escrever apenas `versao` ou placeholders genericos.
- Explicar separadamente o que e:
  - classificacao existente por ROI
  - nova estimativa fisica de percentual de gordura
- Ao testar algoritmos, preferir gerar artefatos de depuracao reproduziveis em disco.

## Preferencias Tecnicas

- Preferir `Pillow` + `numpy` + `scipy` para processamento de imagem neste ambiente.
- Usar `cv2` apenas depois de validar que o import funciona sem travamento.
- Preferir scripts pequenos e auditaveis a blocos longos de logica inline.
- Ao propor thresholds, normalizacoes ou mascaras, justificar com base na iluminacao irregular, reflexos e fundo escuro observados nas imagens.

## Fluxo Recomendado

Para tarefas de visao computacional nesta pasta:

1. localizar uma ou mais imagens de exemplo relevantes
2. medir resolucao, faixa tonal e contraste
3. segmentar carcaca do fundo
4. segmentar gordura dentro da carcaca
5. calcular metricas
6. salvar imagem de depuracao
7. so depois integrar o resultado ao script principal

## Integracao com o Script

- Se houver alteracao no pipeline principal, manter separadas:
  - logica de aquisicao/trigger
  - logica de agrupamento por peca
  - logica de estimativa visual
- Se a tarefa for experimental, preferir criar funcao isolada ou script auxiliar antes de alterar o fluxo de producao.

## Entregaveis Esperados

Quando concluir uma tarefa relevante, deixar claro:

- qual imagem ou conjunto foi usado
- qual criterio de segmentacao foi aplicado
- qual metrica foi calculada
- onde ficaram os arquivos de saida
- quais limitacoes ainda permanecem
