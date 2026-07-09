# Revisao dos conflitos de triagem S6

Data: 2026-06-24

## Entrada

Conflitos auditados:

`resultados/auditoria_conflitos_triagem_s6_2026-06-24/conflitos_nome_cecd_triagem_cvsc.csv`

Total: 79 imagens.

Todos os conflitos desta auditoria tinham nome/orientacao `CE` ou `CD`, mas a triagem S6 retornou `CV`.

## Pacote de revisao

Pasta:

`resultados/revisao_manual_conflitos_triagem_s6_2026-06-24/`

Arquivos:

- `revisao_conflitos_triagem_s6.csv`
- `README.txt`
- `pranchas/pagina_01.jpg` ate `pranchas/pagina_08.jpg`

## Leitura visual preliminar

A revisao visual das pranchas nao encontrou caso obviamente limpo de lateral `CE/CD`.

O padrao visual predominante e:

- carcaca obliqua/virada;
- vista mais frontal ou interna do que lateral limpa;
- pouca confianca para usar como exemplo positivo de `CE/CD` no treino de gordura;
- casos adequados para revisao como `CV` ou exclusao como imagem duvidosa.

Por isso, o CSV foi preenchido com:

`sugestao_inicial = CV_PROVAVEL_OU_DUVIDOSA`

O campo `decisao_manual` ficou em branco de proposito. Ele deve ser preenchido depois da revisao humana.

## Decisao recomendada para treino

Enquanto nao houver revisao manual:

- nao usar essas 79 imagens como `CE/CD` no treino de gordura;
- nao usar essas 79 imagens para reforcar `CE/CD` no treino de triagem;
- se a revisao humana confirmar que sao viradas, mover/adicionar esses exemplos ao conjunto `CV`;
- se alguns forem CE/CD validos, usar esses casos como hard negatives contra falso `CV`.

## Opcoes de decisao manual

Usar uma destas etiquetas no campo `decisao_manual`:

- `CV_REAL`
- `CE_VALIDO`
- `CD_VALIDO`
- `EXCLUIR_DUVIDOSA`

## Observacao tecnica

O erro observado nao parece ser causado pelos guardas da runtime. Nos 79 casos, o modelo cru ja retornou `CV`.

Portanto, a melhoria deve vir principalmente de:

- curadoria desses conflitos;
- exemplos dificeis novos no treino;
- validacao externa por dia/banco, principalmente `09-06 - OK` e `11-06 - OK`.
