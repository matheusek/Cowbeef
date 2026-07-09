# Referencia Frivasa para acabamento de carcaca

Fonte:

- PDF online: <https://www.frivasa.com.br/imagens/pecuaristas/classificacaodecarcacafrivasa.pdf>
- Copia local no projeto: `docs/referencias/notas_prima_foods_v1.pdf`

## Ideia central

O material da Frivasa descreve a classificacao de carcaca bovina pelo acabamento de gordura. A classificacao e apresentada como um sistema visual, descritivo e subjetivo, baseado em padroes fotograficos. O proprio material tambem menciona que esse processo pode se tornar mais objetivo com analise computadorizada de video/imagem, mas que isso exige calibracao e manutencao constantes.

Para a Prima Foods, isso e uma boa referencia conceitual para orientar estudos de classificacao visual. Nao deve ser aplicado automaticamente como regra numerica sem validacao no banco real da Prima.

## Classes macro da referencia

A referencia trabalha com classes de acabamento:

- `1-Ausente`
- `2-Escasso`
- `3-Mediano`
- `4-Uniforme`
- `5-Excessivo`

Tambem aparecem subclasses visuais importantes:

- `2-`
- `2º`
- `2+`
- `3-`
- `3º`
- `3+`

## Correspondencia provavel com classes Prima Foods

Esta tabela e uma hipotese de trabalho, nao uma regra operacional validada:

| Prima Foods | Referencia Frivasa provavel | Observacao |
|---|---|---|
| `01-Ausente` | `1-Ausente` | sem gordura subcutanea relevante |
| `02-Escassa` | `2-` ou `2º` | gordura escassa, musculatura ainda muito aparente |
| `03-Escassa Mais` | `2+` | transicao superior da escassa |
| `04-Mediana` | `3-`, `3º` ou `3+` | faixa mediana pode conter subniveis relevantes |
| `05-Uniforme` | `4-Uniforme` | cobertura mais uniforme da carcaca |
| `06-Excessiva` | `5-Excessivo` | excesso e acumulos localizados/importantes |

Ponto importante: a Prima Foods hoje tem `Escassa Mais`, enquanto a referencia Frivasa explicita o subnivel `2+`. Isso sugere que `03-Escassa Mais` pode estar mais perto de `2+` do que de `3-Mediano`, mas isso precisa ser validado contra rotulos reais.

## Criterios visuais uteis para os estudos

O material enfatiza distribuicao anatomica da gordura, nao apenas area branca total. Para os nossos proximos estudos, isso implica olhar para:

- coxao;
- alcatra, picanha, maminha e contrafile;
- ponta-de-agulha;
- paleta, acem e pescoco;
- peito e virilha;
- costelas;
- transicoes entre regioes anatomicas.

Isso reforca que a classificacao final `01..06` nao deve depender apenas de `gordura_total_int`. A distribuicao por regioes e por lado deve continuar sendo usada como feature.

## Espessura de gordura citada pela referencia

O PDF usa espessura de gordura sobre o contrafile, na altura da penultima costela, como criterio de treinamento apos resfriamento. Os intervalos descritos no material ajudam a entender a escala visual:

- `2-`: aproximadamente `0-1 mm`
- `2º`: aproximadamente `1-2 mm`
- `2+`: aproximadamente `2-3 mm`
- `3-`: aproximadamente `3-4 mm`
- `3º`: aproximadamente `4-5 mm`
- `3+`: aproximadamente `5-6 mm`
- `4-Uniforme`: aproximadamente `7-10 mm`
- `5-Excessivo`: `10 mm` ou mais

Limite: a CVU300 ve a carcaca inteira em condicao operacional, nao mede diretamente essa espessura no corte resfriado. Portanto, esses valores servem como referencia de escala, nao como saida direta do algoritmo.

## Implicacao para a CVU300

Separar sempre tres conceitos:

1. Triagem operacional:
   - `SC`, `CE`, `CD`, `CV`.
2. Estimativa fisica visual:
   - area aparente de gordura segmentada sobre area de carcaca.
3. Classe final de acabamento:
   - `01..06` para gordura em `CE/CD`;
   - `07` para `CV`;
   - `08` para `SC`.

O proximo caminho tecnico recomendado e testar features anatômicas inspiradas na referencia Frivasa, sem mexer na runtime primeiro:

- gordura total;
- gordura por regioes anatomicas;
- ausencia/presenca de musculatura aparente por regiao;
- concentracao de gordura em peito, virilha e ponta-de-agulha;
- uniformidade da cobertura;
- assimetria esquerda/direita;
- features especificas para separar `02`, `03` e `04`.

## Uso esperado nos proximos estudos

Usar esta referencia para desenhar experimentos offline:

1. separar imagens `CE/CD` com ground truth confiavel;
2. gerar overlays de carcaca e gordura;
3. extrair features anatomicas;
4. avaliar se `03-Escassa Mais` se comporta como subnivel `2+`;
5. avaliar se `04-Mediana` precisa ser dividida internamente em `3-`, `3º`, `3+` para melhorar o classificador;
6. so depois decidir qualquer alteracao na runtime da CVU300.
