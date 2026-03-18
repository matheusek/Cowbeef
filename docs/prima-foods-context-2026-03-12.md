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
