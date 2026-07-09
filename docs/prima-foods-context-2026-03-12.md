Contexto salvo em 2026-03-12

Assunto:
Prima Foods, estimativa de percentual de gordura na carcaça a partir de imagens.

Arquivos reorganizados:
- /Users/matheusknop/Downloads/Prima Foods/scripts/runtime_cvu300/Script Prima Foods - 09-03-2026 - 7C5JT5S5.py
- /Users/matheusknop/Downloads/Prima Foods/docs/INSTRUCOES_NELSON_CLP_PRIMA_FOODS.md

Pasta com imagens:
- /Users/matheusknop/Downloads/Prima Foods/Abate 18-02-26 - Versão 7C5JT2S4

Imagem de referência aberta/analisada:
- /Users/matheusknop/Downloads/Prima Foods/Abate 18-02-26 - Versão 7C5JT2S4/_TZ-0300_2026_02_18_06-25-46.069137_r1-2_r2-3_r3-2_r4-3_r5-1_Mediana.jpg

Leitura do nome da imagem:
- Classe final no nome: Mediana
- ROIs no nome: r1=2, r2=3, r3=2, r4=3, r5=1

Objetivo do usuário:
- Ter um percentual de gordura na carcaça.
- A gordura corresponde visualmente às regiões brancas/esbranquiçadas.

Observações visuais:
- Carcaça inteira suspensa.
- Iluminação irregular.
- Fundo escuro com faixa clara lateral.
- Parte do branco visível pode ser gordura, mas também pode incluir membrana/tecido conjuntivo e reflexo.

Status técnico:
- `numpy`, `Pillow` e `scipy` funcionam no ambiente.
- `cv2` parece travar/importar com problema neste ambiente, então o caminho mais seguro é usar `Pillow` + `numpy` + `scipy`.

Dimensão da imagem de referência:
- 433 x 992

Próximo passo recomendado:
1. Segmentar a carcaça do fundo.
2. Segmentar áreas esbranquiçadas dentro da carcaça.
3. Calcular `percentual_gordura = area_gordura / area_carcaca * 100`.
4. Salvar imagem de depuração com máscara da carcaça e máscara da gordura.

Observação operacional:
- O usuário disse que iria reiniciar o Codex e pediu para salvar esse contexto em memória.

Atualização em 2026-03-19

Assunto:
- Configuração do FTP no script operacional atual da CVU300.

Decisão confirmada:
- O script atual não deve depender de variáveis de FTP na interface.
- Não usar na interface: `ftp_host`, `ftp_user`, `ftp_pass`, `remote_path`, `ftp_port`, `btn_active_ftp`.
- Os parâmetros de FTP ficam fixos no código.

Parâmetros fixos no código:
- `FTP_HOST = "10.20.1.14"`
- `FTP_USER = "user"`
- `FTP_PASS = "12345"`
- `FTP_REMOTE_DIR = "Server/"`
- `FTP_PORT = 2021`

Variáveis que podem ser usadas na interface/automação:
- `habilita_save_img_orig_int`
- `habilita_save_img_audit_int`
- `habilita_save_log_csv_int`
- `habilita_send_ftp_int`

Regra operacional do FTP:
- Se `habilita_send_ftp_int = 1`, o script envia por FTP apenas os arquivos que tiverem sido gerados.
- `habilita_save_img_orig_int = 1` gera e permite enviar a imagem original.
- `habilita_save_img_audit_int = 1` gera e permite enviar a imagem audit.
- `habilita_save_log_csv_int = 1` gera e permite enviar o CSV diário.

Observação de implementação:
- O script operacional atual foi ajustado para não ler mais credenciais/host/path/porta da interface.
- O script antigo ainda tinha dependência de variáveis de interface para FTP, mas isso não deve ser considerado como padrão atual.

Atualização em 2026-04-06

Assunto:
- Método de gordura `relative_warm_v4` validado visualmente e atualizado na runtime CVU300 com guardas de superfície rasa.

Decisão confirmada:
- O estudo `resultados/gordura_estudo_2026-04-03_relative_warm_v4/grabcut_crop` teve bons resultados visuais para captura das regiões esbranquiçadas de gordura.
- Em 2026-04-06 a função `segmentar_gordura` da runtime `scripts/runtime_cvu300/script_prima_foods_7C5JT5S5.py` foi atualizada para usar o núcleo `relative_warm_v4` com `warm_near`, `top_surface_veto` e `mid_surface_component_v3_fastgate`.
- A validação complementar usada para o ajuste ficou em `resultados/gordura_teste_2026-04-06_mid_surface_component_v3_fastgate/grabcut_crop`.
- Foi salvo um documento de referência em `docs/GORDURA_RELATIVE_WARM_V4.md` explicando como o método foi feito, onde foi testado e quais limitações ainda existem.

Resumo técnico do método:
- segmenta primeiro a carcaça
- calcula score relativo intracarcaça com brilho, baixa cromaticidade, baixa dominância vermelha e calor tonal
- exclui carne vermelha antes da propagação principal
- cresce a gordura por `seed` e `support`
- aplica `warm_near` para recuperar gordura conectada clara/quente
- aplica `top_surface_veto` para segurar bolhas rasas no topo
- aplica `mid_surface_component_v3_fastgate` para segurar carne superficial no meio
- calcula percentual por `area_gordura / area_carcaca * 100`

Observação conceitual:
- manter separado o que é classificação existente por ROI e o que é estimativa física de percentual de gordura

Atualização em 2026-04-08

Assunto:
- modelo de triagem inicial `SC / CE / CD / CV` validado e integrado na runtime da CVU300

Decisão confirmada:
- o modelo correto de triagem não ficou sendo o modelo por centróide/cosseno
- o modelo aprovado foi um classificador linear `SGDClassifier` com `log_loss`, exportado para `.npz` e inferido na runtime só com `numpy`
- a pasta `banco de dados/Fotos CV` foi incorporada como classe `CV`, ignorando o nome dos arquivos e usando o nome da pasta como ground truth
- o modelo final foi salvo em `models/prima_triagem_carcaca_4classes_sgd_runtime.npz`
- a documentação do modelo foi salva em `docs/MODELO_TRIAGEM_CARCACA_4CLASSES_2026-04-08.md`

Resumo técnico do modelo:
- trabalha direto na imagem inteira, antes da segmentação de carcaça
- usa resize fixo `28 x 64`
- usa grayscale, gradientes, médias por linha/coluna, bandas laterais/superior/inferior e histogramas RGB
- a inferência final na runtime é:
  - normalização por `mean/scale`
  - `coef @ x + intercept`
  - `argmax`

Validação de referência:
- relatório final em `resultados/triagem_carcaca_4classes_modelo_final_2026-04-08`
- holdout com:
  - `test_acc = 0.9959`
  - `test_macro_f1 = 0.9964`
- erros críticos zerados nesse holdout:
  - `CE -> CV = 0`
  - `CD -> CV = 0`
  - `CE -> SC = 0`
  - `CD -> SC = 0`
  - `CV -> CE/CD = 0`
  - `CV -> SC = 0`

Fluxo novo da runtime:
- `SC` -> `Classe 08-Sem Classificacao`, sem segmentar carcaça nem gordura
- `CV` -> `Classe 07-Nao Identificada`, sem segmentar gordura
- `CE/CD` -> segmenta carcaça com `grabcut_crop`, segmenta gordura com `relative_warm_v4`, calcula ROIs e classifica `01..06`

Atualização em 2026-04-18

Assunto:
- avaliação offline dos bancos novos `31-03 - OK` e `01-04 - OK` sem usar o nome do arquivo como sinal de classe
- foco adicional em separar melhor `02 / 03 / 04` e incorporar supervisão real de `05 / 06`

Decisões e resultados confirmados:
- foi criado o script `scripts/aplicar_classificadores_multidia_31_01.py` para:
  - ler as imagens dos bancos novos
  - usar a pasta como ground truth
  - rodar triagem + segmentação + extração de features `raw + anatômicas`
  - avaliar cabeças alternativas sem usar o nome do arquivo como feature
- no lote balanceado `resultados/amostras_multidia_31-03_01-04_100ppd_sem_nome.csv` com `974` imagens:
  - `regra_runtime` ficou em `15.71%`
  - `base_svc_raw` ficou em `65.40%`
  - `hybrid_specialists_raw` ficou em `65.50%`
  - `ordinal_logreg` ficou em `64.58%`
- foi salvo um dataset materializado de features extraídas em:
  - `resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd_features/features_extraidas.csv`
- esse dataset CE/CD dos dias novos ficou com:
  - classe `01`: `199`
  - classe `02`: `200`
  - classe `03`: `200`
  - classe `04`: `200`
  - classe `05`: `21`
  - classe `06`: `2`

Teste focado em `02 / 03 / 04`:
- foi criado o script `scripts/avaliar_modelos_focados_multidia.py`
- no holdout `01-04 - OK`:
  - `base_balanced_aug` = `65.10%`
  - `focused_hybrid_v2` = `66.09%`
  - houve ganho pequeno mas real em `02`, `03` e `04`
- no holdout `31-03 - OK`:
  - `base_balanced_aug` = `60.29%`
  - `focused_hybrid_v2` = `59.81%`
  - o ganho não se repetiu de forma robusta

Teste com supervisão adicional de `05 / 06`:
- a supervisão de `05 / 06` foi incorporada ao pipeline offline usando as pastas do frigorífico
- mesmo assim, nos holdouts:
  - `05` continuou sem generalização útil
  - `06` continuou sem generalização útil
- conclusão prática:
  - o gargalo atual não é só ausência de código
  - ainda falta volume e diversidade real para `05`, e principalmente para `06`

Arquivos de saída desta rodada:
- `resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd/`
- `resultados/inferencia_multidia_31-03_01-04_raw_anatomico_2026-04-18_100ppd_features/`
- `resultados/modelos_focados_multidia_2026-04-18/`
- `resultados/modelos_focados_multidia_2026-04-18_v2/`

Observação importante sobre artefatos visuais:
- nesta rodada de inferência/modelagem foram salvos CSVs e resumos, mas não foram salvas imagens de overlay
- se precisar revisar visualmente os casos desta rodada, será necessário gerar uma passada específica com `audit/overlay`
