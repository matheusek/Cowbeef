# Checklist de Implementacao da Runtime CVU300

Salvo em 2026-04-08.

Objetivo: atualizar a runtime da CVU300 para o fluxo novo de triagem `SC / CV / CE / CD`, preservando a ultima versao validada de segmentacao de carcaca e gordura.

Status em 2026-04-08:

- modelo final de triagem salvo
- runtime ajustada para usar triagem antes da gordura
- classificador `01..08` portado para a runtime

## Base que deve ser preservada

- manter segmentacao de carcaca atual: `grabcut_crop`
- manter segmentacao de gordura atual: `relative_warm_v4`
- manter os guardas atuais da gordura:
  - `warm_near`
  - `top_surface_veto`
  - `mid_surface_component_v3_fastgate`

## Checklist de implementacao

### 1. Triagem inicial

- adicionar modelo de triagem 4 classes:
  - `SC`
  - `CV`
  - `CE`
  - `CD`
- rodar essa triagem antes do pipeline de gordura
- nao depender mais da orientacao antiga para decidir o fluxo principal

### 2. Ramo SC

- se a triagem retornar `SC`:
  - nao segmentar carcaca
  - nao segmentar gordura
  - nao calcular ROIs
  - zerar `gordura_total_int`
  - zerar `gordura_esquerda_int`
  - zerar `gordura_direita_int`
  - zerar `roi_1..roi_4` e lados
  - retornar `classe_num = 8`
  - retornar `classe_texto = Sem_Classificacao`
  - salvar audit simples de `SEM_CLASSIFICACAO`

### 3. Ramo CV

- se a triagem retornar `CV`:
  - nao segmentar gordura
  - nao calcular ROIs de gordura
  - zerar `gordura_total_int`
  - zerar `gordura_esquerda_int`
  - zerar `gordura_direita_int`
  - zerar `roi_1..roi_4` e lados
  - retornar `classe_num = 7`
  - retornar `classe_texto = Nao_Identificada`
  - salvar audit simples de `NAO_IDENTIFICADA`

### 4. Ramos CE e CD

- se a triagem retornar `CE` ou `CD`:
  - segmentar carcaca com o metodo atual
  - segmentar gordura com o metodo atual
  - calcular lados
  - calcular ROIs
  - rodar o classificador de gordura `01..06`
  - salvar audit completo

### 5. Classificador de gordura

- portar para a runtime a logica ja validada no script experimental
- classes finais:
  - `01-Ausente`
  - `02-Escassa`
  - `03-Escassa Mais`
  - `04-Mediana`
  - `05-Uniforme`
  - `06-Excessiva`
  - `07-Nao_Identificada`
  - `08-Sem_Classificacao`

### 6. Saidas Modbus

- manter saidas atuais:
  - `tempo_analise_ms`
  - `orientacao_int`
  - `gordura_total_int`
  - `gordura_esquerda_int`
  - `gordura_direita_int`
  - `roi_1..roi_4`
  - `roi_1..roi_4` esquerda/direita
- adicionar:
  - `classe_num`
- decidir se entra tambem:
  - `triagem_int`

### 7. CSV

- adicionar no CSV:
  - `triagem_sigla`
  - `classe_num`
  - `classe_texto`
  - `motivo_fluxo`
- garantir preenchimento por caso:
  - `SC -> sem_carcaca`
  - `CV -> carcaca_virada`
  - `CE/CD -> classificacao_normal`

### 8. Nome dos arquivos audit

- `SC`:
  - `{timestamp}-SC-SEM_CLASSIFICACAO.png`
  - `{timestamp}-SC-AUDIT_SEM_CLASSIFICACAO.png`
- `CV`:
  - `{timestamp}-CV-NAO_IDENTIFICADA.png`
  - `{timestamp}-CV-AUDIT_NAO_IDENTIFICADA.png`
- `CE/CD`:
  - `{timestamp}-{sigla}-{classe}.png`
  - `{timestamp}-{sigla}-AUDIT_{classe}.png`

### 9. Imagens salvas

- se `habilita_save_img_orig_int = 1`:
  - salvar original em `SC`
  - salvar original em `CV`
  - salvar original em `CE/CD`
- se `habilita_save_img_audit_int = 1`:
  - `SC`: audit simples
  - `CV`: audit simples
  - `CE/CD`: audit completo

### 10. Validacao antes de promover

- validar triagem `SC / CV / CE / CD` em lote separado
- validar que a runtime nao roda gordura em `SC`
- validar que a runtime nao roda gordura em `CV`
- validar que `CE/CD` continuam com a mesma gordura ja aprovada
- validar CSV e nome de audit
- validar saida Modbus

## Ponto critico atual

- o erro mais sensivel do modelo de triagem e:
  - `CV -> CE/CD`
- tambem nao e aceitavel:
  - `CE/CD -> CV`
- entao o modelo de triagem ainda precisa ser reforcado antes de ir para producao

## Proximo passo fora da runtime

- reforcar o dataset do modelo com foco em:
  - `CV` parecida com `CE/CD`
  - `CE/CD` limítrofes que parecem `CV`
- retestar matriz de confusao antes de integrar o modelo novo na runtime
