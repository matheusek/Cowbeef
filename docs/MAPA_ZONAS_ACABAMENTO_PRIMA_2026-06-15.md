# Mapa de zonas de acabamento Prima Foods

Data: 2026-06-15

## Referencia visual

O usuario forneceu uma imagem anotada com o mapa de zonas de acabamento. A regra visual usada na referencia e:

- pescoco embaixo;
- coluna/dorsal no lado esquerdo da imagem de referencia;
- barriga/ventral no lado direito da imagem de referencia.

Este mapa substitui, para os proximos estudos, a ideia simples de quatro faixas horizontais.

## Zonas desejadas

| Zona | Nome operacional | Observacao visual |
|---|---|---|
| `Z1` | Paleta / Acem / Pescoco | regiao inferior do lado da coluna/dorsal, abaixo do risco branco de referencia |
| `Z2` | Peito | regiao inferior do lado da barriga/ventral, ate o risco branco rabiscado na referencia |
| `Z3` | Contrafile | comeca no risco branco, no lado da coluna/dorsal |
| `Z4` | Picanha | regiao superior-media do lado da coluna/dorsal, acima do contrafile |
| `Z5` | Coxao | regiao superior da carcaca |
| `Z6` | Costelas / Ponta-de-agulha / Vazio | regiao media do lado da barriga/ventral |
| `Z7` | Maminha / Virilha | regiao superior-media do lado da barriga/ventral, acima da Z6 |

## Divisao geometrica inicial para estudo

Primeira aproximacao computavel:

1. segmentar a mascara da carcaca;
2. calcular linha central;
3. separar lado da coluna/dorsal e lado da barriga/ventral;
4. localizar o corpo util da carcaca;
5. aplicar cortes verticais aproximados:
   - `Z5`: topo da carcaca;
   - `Z4/Z7`: faixa superior-media;
   - `Z3/Z6`: faixa media ate o risco branco;
   - `Z1/Z2`: abaixo do risco branco;
6. dentro das faixas bilaterais:
   - lado coluna/dorsal recebe `Z1`, `Z3`, `Z4`;
   - lado barriga/ventral recebe `Z2`, `Z6`, `Z7`.

## Parametros iniciais

Os cortes iniciais devem ser tratados como chute de estudo, nao como regra final:

- fim de `Z5`: aproximadamente `22%` da altura util da carcaca;
- transicao `Z4/Z7` para `Z3/Z6`: aproximadamente `43%`;
- risco branco de referencia, transicao para `Z1/Z2`: aproximadamente `66%`.

Esses valores devem ser ajustados visualmente nos overlays.

## Ponto critico

O lado da coluna/dorsal pode inverter conforme `CE/CD` e enquadramento. Na leitura que fechamos agora para os overlays CE/CD:

- `CD` -> `--coluna-side esquerda`;
- `CE` -> `--coluna-side direita`.

O script experimental deve permitir escolher os dois lados.

No estudo offline, gerar overlays com os dois lados pode ser util ate validarmos a relacao entre orientacao `CE/CD` e lado anatomico no stream.
