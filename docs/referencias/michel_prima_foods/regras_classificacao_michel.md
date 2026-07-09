# Regras de classificacao extraidas do video do Michel

Fonte:
- Video: `WhatsApp Video 2026-06-16 at 09.26.20.mp4`
- Transcricao: `WhatsApp Video 2026-06-16 at 09.26.20_transcricao.md`

Este documento separa o que foi dito explicitamente no video do que e uma leitura operacional para orientar a automacao.

## Premissas gerais

- A decisao e visual, baseada em volume e distribuicao de gordura.
- Nao ha threshold numerico no video.
- As regioes citadas como relevantes sao: paleta, peito, contrafile, picanha, fralda/fraldinha, coxao.
- O Michel trata a presenca de gordura como criterio central; a ausencia de gordura leva a `Ausente`.
- Para `Ausente`, ele menciona usar o espelhamento da carcaca como parte da leitura.

## Regras por classe

### 01 - Ausente

Regra:
- Nao tem nenhuma cobertura de gordura.
- Nao tem volume de gordura.
- A musculatura fica visivel.

Sinal pratico:
- Carcaca praticamente espelhada, sem volume aparente.

### 02 - Escassa

Regra:
- Ja existe alguma cobertura de gordura.
- Basta haver gordura em uma regiao qualquer para sair de `Ausente`.
- Pode aparecer isolada na picanha, na fralda ou no contrafile.

Sinal pratico:
- Tem gordura, mas ainda e pouco volume e com cobertura restrita.

### 03 - Escassa Mais

Regra:
- Trabalha com um volume maior de gordura.
- Picanha, fralda e contrafile ja devem estar pelo menos parcialmente preenchidos.
- Ainda ha falhas, mas com mais gordura do que `Escassa`.

Sinal pratico:
- Regiao circular mais preenchida, com menos vazios.

### 04 - Mediana

Regra:
- Picanha, fralda e contrafile estao totalmente preenchidos.
- A gordura comeca a descer para a paleta.
- Ja aparece gordura no coxao.
- Ha mais regioes compostas por gordura.

Sinal pratico:
- Cobertura mais espalhada e mais consistente do que em `Escassa Mais`.

### 05 - Uniforme

Regra:
- Tem boa presenca de gordura na paleta, contrafile, picanha, fralda, peito e coxao.
- Os cortes estao bastante preenchidos.
- O Michel cita algo como "90% dos cortes" com gordura presente.

Sinal pratico:
- Presenca ampla, com volume bom, mas ainda abaixo de `Excessiva`.

### 06 - Excessiva

Regra:
- Tem as mesmas caracteristicas de presenca da `Uniforme`.
- A diferenca e somente o maior volume de gordura.
- Pode apresentar deformidades visiveis e "buracos" causados pelo excesso de gordura.

Sinal pratico:
- A presenca e parecida com a uniforme, porem mais volumosa e mais deformada.

## Resumo operacional curto

Ordem de decisao visual, do que o Michel descreveu:

1. Sem gordura aparente -> `Ausente`
2. Uma ou poucas regioes com gordura -> `Escassa`
3. Picanha/fralda/contrafile parcialmente preenchidos -> `Escassa Mais`
4. Picanha/fralda/contrafile cheios, gordura descendo para paleta e coxao -> `Mediana`
5. Muito da carcaca ja com gordura em varios cortes -> `Uniforme`
6. Mesma presenca da uniforme, porem com mais volume e deformacoes -> `Excessiva`

## Observacoes para automacao

- O video nao define um limiar fisico em percentual.
- A classificacao depende de distribuicao espacial, nao apenas de area total.
- `Ausente` e a unica classe explicitamente ligada a carcaca sem volume e com espelhamento.
- `Escassa` ja pode surgir com gordura localizada em uma unica regiao.
- `Uniforme` e `Excessiva` sao proximas; a diferenca e mais de volume do que de presenca.

