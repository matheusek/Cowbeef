# Integracao CLP x Script Prima Foods

Documento de alinhamento para colocacao em producao da logica de amostragem por peca no projeto Prima Foods.

## Variavel de integracao

- Nome da variavel no script/interface: `sinal_presenca_peca`
- Tipo esperado: booleano
- Valor `True`: existe uma peca na janela valida de inspecao
- Valor `False`: nao existe peca na janela valida de inspecao

Essa variavel foi declarada no script para poder ser criada/exportada na interface e vinculada ao Modbus.

## Parametro de amostragem

- Parametro configurado no script: `AMOSTRAS_POR_PECA = 5`
- Significado: quantidade de triggers validos da camera que devem ser usados para fechar o resultado final de uma mesma peca

## Sequencia esperada do CLP

Ordem obrigatoria da integracao:

1. Quando a peca entrar na regiao valida de inspecao, o CLP deve primeiro colocar `sinal_presenca_peca = True`.
2. Somente depois da flag de presenca estar em `True`, o CLP deve enviar os triggers eletricos da camera Basler.
3. Enquanto a mesma peca estiver passando, `sinal_presenca_peca` deve permanecer em `True` durante toda a sequencia de amostragem.
4. Objetivo nominal: enviar `5` triggers eletricos por peca, com espacamento suficiente para capturar amostras diferentes da mesma peca.
5. Quando a peca sair da regiao de inspecao, o CLP deve colocar `sinal_presenca_peca = False`.

Resumo pratico:

- Primeiro sobe a flag `sinal_presenca_peca`
- Depois envia os `5` triggers da camera
- Ao final da passagem da peca, baixa a flag `sinal_presenca_peca`

## Regra funcional desejada no software

1. `True` em `sinal_presenca_peca` abre a janela da peca.
2. Cada trigger fisico da Basler durante a janela gera uma amostra de classificacao.
3. Ao atingir `AMOSTRAS_POR_PECA`, o software fecha a janela e consolida o resultado final da peca.
4. Se a peca sair antes de atingir `AMOSTRAS_POR_PECA`, ou seja, se `sinal_presenca_peca` voltar para `False`, o software fecha a janela com as amostras disponiveis.
5. Depois de fechar a janela da peca, triggers extras da mesma peca devem ser ignorados ate ocorrer uma nova transicao de presenca.

## Importante para o CLP

- O sinal `sinal_presenca_peca` nao e o trigger da camera.
- O trigger da camera continua sendo fisico e separado.
- O `sinal_presenca_peca` serve como habilitacao/logica de janela para agrupar varios triggers na mesma peca.
- O software vai considerar que os triggers enviados com `sinal_presenca_peca = True` pertencem a mesma peca.
- Se o CLP mandar mais de `5` triggers enquanto a mesma peca ainda estiver presente, o software deve ignorar os excedentes depois de fechar a janela.

## Ponto de integracao Modbus

O Nelson deve:

1. Criar/exportar a variavel `sinal_presenca_peca` na interface do projeto.
2. Mapear essa variavel para o ponto Modbus correspondente ao sinal de presenca vindo do CLP.
3. Garantir que o bit mude para `True` na entrada da peca e retorne para `False` na saida da peca.

## Observacao operacional

Essa abordagem foi escolhida para aumentar a confianca do resultado sem alterar o algoritmo original de classificacao por ROI. A consolidacao final sera feita por agrupamento de amostras da mesma peca, e nao por mudanca da tabela/classificador existente.
