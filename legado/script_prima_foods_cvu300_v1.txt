"""
    WEG DRIVES & CONTROLS - SEÇÃO DE VENDAS E APLICAÇÕES DE SISTEMAS DE VISÃO COMPUTACIONAL

    Cliente: Prima Foods Ltda
    Hardware: CVU300
    EDGE: 3.3.X ou 3.4.X
    Projeto: Classificação de Banda de Carne
    Metodologia: Multiclassifcação
    Changelog: 
        - Salvamento de imagems classificadas com seus respectivos registros;
        - Função de decisão de agrupamento;
        - Classe detectada no rodapé da imagem;
        - Servidor FTP para exportar imagens;
        - Controles da comunicação FTP na interface;
        - Exibição dos valores das ROI's na aba estatísticas;
        - Coloca na Tela a String da Última Classificação;
        - Pasta de "imagens" é verificada toda vez que o botão btn_save_image for pressionado.
    Autor: Álefe Rocha Cavalcante (aleferocha@weg.net)
           Nelson Behnke Junior (behnkebr@gmail.com)
           Matheus Ehrenfredo Knop
    Última modificação: 12/02/2026
"""

from cv_applications.multiclassifier_edge import MultiClassifierEDGE
from cv_applications.recipe_manager import RecipeManagerMulticlassifier
from edge import ImageInputStream, ImageOutputStream, VarHandler
from system.system_vars import SysHandler
from cv_applications.recipe_manager import RecipeManagerBase
from cv_applications.anchorage_manager import AnchorageManager
from cv_applications.binarizer_edge import BinarizerEdge 
import logging
from cv_applications.global_tabs_methods import global_tabs_default_values as default_values
from cv_applications.global_tabs_methods import global_tabs
import numpy as np
import cv2 as cv

from edge.utils import Recorder, save_image, get_path, DrawROIs
from datetime import datetime
import os

import ftplib
import logging

CLASS_CARCACA_STR = {
    1: "Ausente",
    2: "Escassa",
    3: "Escassa-Mais",
    4: "Mediana",
    5: "Uniforme",
    6: "Excessiva",
    7: "Nao-Identificada",
    8: "NAO-CLASSIFICADA"
}

SINAL_PRESENCA_VAR = "sinal_presenca_peca"
AMOSTRAS_POR_PECA = 5

# Inicializa os contadores de 1 a 7 (incluindo a Não-Identificada)
for i in range(1, 8):
    nome = f"con_roi_{i}"
    if VarHandler.get(nome) is None:
        VarHandler.set(nome, 0)

# Inicializa a variável de resultado atual
if VarHandler.get("con_roi_result") is None:
    VarHandler.set("con_roi_result", 8) # Começa como "Sem Classificação"

# Variável exportável para integração via Modbus/CLP
if VarHandler.get(SINAL_PRESENCA_VAR) is None:
    VarHandler.set(SINAL_PRESENCA_VAR, False)

input_stream = ImageInputStream()  # camera object used to capture images
output_stream = ImageOutputStream()  # stream object that allows writing to the stream

# First frame for memory allocation should not need trigger
MultiClassifierEDGE.set_initial_frame()

img, frameid, timestamp = input_stream()
img_cam_1, img_cam_2, cam_index_is_zero, cam_2_status = global_tabs.check_two_cams(img, input_stream.shapes)
VarHandler.set("var_to_disable_cam_2", cam_2_status)
if cam_index_is_zero:
    VarHandler.set("var_bin_cam_selection", 0)

previous_image_shape = img.shape

recipe_manager = RecipeManagerMulticlassifier(
    root_path = "receitas/multiclassifier_configs",
    var_recipe_name = "database_name",
    var_config_from_files = "config_from_files",
    var_recipe_index = "config_index",
    var_current_config = "current_config_name",
    var_add_recipe = "add_new_config",
    var_save_config = "save_config",
    var_delete_config = "delete_config"
)

anchorage_recipe_manager_cam_1 = RecipeManagerBase(
    root_path = "receitas/anchorage_manager",
    var_recipe_name = "simple_anchorage_database_name_cam_1",
    var_config_from_files = "simple_anchorage_config_from_files_cam_1",
    var_recipe_index = "simple_anchorage_recipe_index_cam_1",
    var_current_config = "simple_anchorage_current_config_name_cam_1",
    var_add_recipe = "simple_anchorage_add_new_config_cam_1",
    var_save_config = "simple_anchorage_save_config_cam_1",
    var_delete_config = "simple_anchorage_delete_config_cam_1"
)

anchorage_recipe_manager_cam_2 = RecipeManagerBase(
    root_path = "receitas/anchorage_manager",
    var_recipe_name = "simple_anchorage_database_name_cam_2",
    var_config_from_files = "simple_anchorage_config_from_files_cam_2",
    var_recipe_index = "simple_anchorage_recipe_index_cam_2",
    var_current_config = "simple_anchorage_current_config_name_cam_2",
    var_add_recipe = "simple_anchorage_add_new_config_cam_2",
    var_save_config = "simple_anchorage_save_config_cam_2",
    var_delete_config = "simple_anchorage_delete_config_cam_2"
)

binarizer_recipe_manager = RecipeManagerBase(
    root_path = "receitas/binarizer",
    var_recipe_name = "var_bin_recipe_name",
    var_config_from_files = "var_bin_config_from_files",
    var_recipe_index = "var_bin_recipe_index",
    var_current_config = "var_bin_current_config_name",
    var_add_recipe = "var_bin_add_recipe",
    var_save_config = "var_bin_save_config",
    var_delete_config = "var_bin_delete_config"
)

binarizer_recipe_manager_cam_1 = RecipeManagerBase(
    root_path = "receitas/binarizer",
    var_recipe_name = "var_bin_recipe_name",
    var_config_from_files = "var_bin_config_from_files_cam_1",
    var_recipe_index = "var_bin_recipe_index_cam_1",
    var_current_config = "var_bin_current_config_name",
    var_add_recipe = "var_bin_add_recipe",
    var_save_config = "var_bool",
    var_delete_config = "var_bin_delete_config"
)

binarizer_recipe_manager_cam_2 = RecipeManagerBase(
    root_path = "receitas/binarizer",
    var_recipe_name = "var_bin_recipe_name",
    var_config_from_files = "var_bin_config_from_files_cam_2",
    var_recipe_index = "var_bin_recipe_index_cam_2",
    var_current_config = "var_bin_current_config_name",
    var_add_recipe = "var_bin_add_recipe",
    var_save_config = "var_bool",
    var_delete_config = "var_bin_delete_config"
)

anchorage_manager_cam_1 = AnchorageManager(
    img, 
    anchorage_recipe_manager_cam_1, 
    *default_values.arg_list_anchorage_manager_cam_1
)

anchorage_manager_cam_2 = AnchorageManager(
    img, 
    anchorage_recipe_manager_cam_2, 
    *default_values.arg_list_anchorage_manager_cam_2
)

binarizer_edge = BinarizerEdge(
    binarizer_recipe_manager,
    *default_values.arg_list_config_binarizer
)

binarizer_edge_cam_1 = BinarizerEdge(
    binarizer_recipe_manager_cam_1,
    *default_values.args_list_binarizer
)

binarizer_edge_cam_2 = BinarizerEdge(
    binarizer_recipe_manager_cam_2,
    *default_values.args_list_binarizer
)


multiclassifier_edge = MultiClassifierEDGE(recipe_manager=recipe_manager)
multiclassifier_edge.mount(img)
binarizer_edge.mount(img)
binarizer_edge_cam_1.mount(img_cam_1)
anchorage_manager_cam_1.mount(img_cam_1, should_set_in_ui = True)
if img_cam_2 is None:
    binarizer_edge_cam_2.mount(img_cam_1)
    anchorage_manager_cam_2.mount(img_cam_1, should_set_in_ui = True)
else:
    binarizer_edge_cam_2.mount(img_cam_2)
    anchorage_manager_cam_2.mount(img_cam_2, should_set_in_ui = True)

binarizer_edge.input_stream = input_stream
multiclassifier_edge.input_stream = input_stream
# add default view to tab "Configurações Adicionais"
# views
initial_views_position = 4
multiclassifier_edge.draw_image_list = global_tabs.create_views(
    multiclassifier_edge.draw_image_list,
    binarizer_edge,
    binarizer_edge_cam_1,
    binarizer_edge_cam_2,
    anchorage_manager_cam_1,
    anchorage_manager_cam_2
)

multiclassifier_edge.is_activity_tab = True

non_processing_tabs = set([2] + [i+initial_views_position for i in range(21)])
bin_tabs = {i+1+initial_views_position for i in range(10)}
cam_1_tabs = {i+12+initial_views_position for i in range(5)}
cam_2_tabs = {i+17+initial_views_position for i in range(5)}

last_timestamp = timestamp
user_current_language = SysHandler.get_current_language()



# control when must update UI from automation
read_automation = SysHandler.get('_ta_read_update')

"""
def classificar_carcaca(roi_1, roi_2, roi_3, roi_4, roi_5, roi_6):
    # Criamos a tupla da carcaça atual para comparação
    atual = (roi_1, roi_2, roi_3, roi_4, roi_5)

    # ---------------------------------------------------------
    # DEFINIÇÃO DOS GRUPOS (SETS)
    # ---------------------------------------------------------
    
    # GRUPO 1: Ausente
    grupo_1 = {(1, 1, 1, 1, 1), (2, 1, 1, 1, 1)}

    # GRUPO 2: Escassa
    grupo_2 = {
        (1, 1, 1, 2, 1), (1, 1, 1, 3, 1), (2, 1, 1, 2, 1), (2, 1, 1, 3, 1), (3, 1, 1, 1, 1),
        (3, 1, 1, 2, 1), (3, 1, 1, 3, 1), (1, 1, 2, 1, 1), (1, 1, 2, 2, 1), (1, 1, 2, 3, 1),
        (2, 1, 2, 1, 1), (2, 1, 2, 2, 1), (2, 1, 2, 3, 1), (3, 1, 2, 1, 1), (3, 1, 2, 2, 1),
        (3, 1, 2, 3, 1), (1, 1, 3, 1, 1), (1, 1, 3, 2, 1), (1, 1, 3, 3, 1), (2, 1, 3, 1, 1),
        (3, 1, 3, 1, 1), (1, 2, 1, 1, 1), (1, 2, 1, 2, 1), (1, 2, 1, 3, 1), (2, 2, 1, 1, 1),
        (2, 2, 1, 2, 1), (2, 2, 1, 3, 1), (3, 2, 1, 1, 1), (1, 3, 1, 1, 1), (1, 3, 1, 2, 1),
        (1, 3, 1, 3, 1), (2, 3, 1, 1, 1), (2, 3, 1, 2, 1), (2, 3, 1, 3, 1), (3, 3, 1, 1, 1)
    }

    # GRUPO 3: Escassa-Mais
    grupo_3 = {
        (2, 1, 3, 2, 1), (3, 1, 3, 2, 1), (3, 2, 1, 2, 1), (3, 2, 1, 3, 1), (1, 2, 2, 1, 1),
        (1, 2, 2, 3, 1), (2, 2, 2, 1, 1), (2, 2, 2, 2, 1), (2, 2, 2, 3, 1), (3, 2, 2, 1, 1),
        (3, 2, 2, 2, 1), (3, 2, 2, 3, 1), (1, 2, 3, 1, 1), (1, 2, 3, 2, 1), (2, 2, 3, 1, 1),
        (2, 2, 3, 2, 1), (3, 2, 3, 1, 1), (3, 3, 1, 2, 1), (1, 3, 2, 1, 1), (1, 3, 2, 2, 1),
        (2, 3, 2, 1, 1), (2, 3, 2, 2, 1)
    }

    # GRUPO 4: Mediana
    grupo_4 = {
        (2, 1, 3, 3, 1), (1, 2, 2, 2, 1), (1, 2, 3, 3, 1), (2, 2, 3, 3, 1), (3, 2, 3, 2, 1),
        (1, 3, 2, 3, 1), (2, 3, 2, 3, 1), (3, 3, 2, 2, 1), (1, 3, 3, 1, 1), (1, 3, 3, 2, 1),
        (2, 3, 3, 1, 1), (2, 3, 3, 2, 1)
    }

    # GRUPO 5: Uniforme
    grupo_5 = {(3, 2, 3, 3, 1), (3, 3, 2, 3, 1), (1, 3, 3, 3, 1), (2, 3, 3, 3, 1), (3, 3, 3, 1, 1)}

    # GRUPO 6: Excessiva
    grupo_6 = {(3, 3, 3, 2, 1), (3, 3, 3, 3, 1)}

    # ---------------------------------------------------------
    # LÓGICA DE CLASSIFICAÇÃO (BUSCA RÁPIDA)
    # ---------------------------------------------------------
    
    # Prioridade para Roi 5 (Bloqueios)
    if roi_5 == 3: return 8
    if roi_5 == 2: return 7

    # Verificação por grupos
    if atual in grupo_1: return 1
    if atual in grupo_2: return 2
    if atual in grupo_3: return 3
    if atual in grupo_4: return 4
    if atual in grupo_5: return 5
    if atual in grupo_6: return 6

    # Casos especiais soltos que retornam 8
    if atual in {(3, 1, 3, 3, 1), (3, 3, 1, 3, 1), (3, 3, 2, 1, 1)}:
        return 8

    return 8  # Fallback final
"""
'''
def classificar_carcaca(roi_1, roi_2, roi_3, roi_4, roi_5, roi_6):
    # Criamos a tupla da carcaça atual para comparação
    atual = (roi_1, roi_2, roi_3, roi_4, roi_5)

    # ---------------------------------------------------------
    # DEFINIÇÃO DOS GRUPOS (SETS)  (compatível com a planilha PhyComb R1 Michel)
    # ---------------------------------------------------------

    # GRUPO 1: Ausente
    grupo_1 = {
        (1, 1, 1, 1, 1), 
        (2, 1, 1, 1, 1)
    }

    # GRUPO 2: Escassa
    grupo_2 = {
        (1, 1, 1, 2, 1),
        (1, 1, 1, 3, 1),
        (1, 1, 2, 1, 1),
        (1, 1, 2, 2, 1),
        (1, 1, 2, 3, 1),
        (1, 1, 3, 1, 1),
        (1, 1, 3, 2, 1),
        (1, 1, 3, 3, 1),
        (1, 2, 1, 1, 1),
        (1, 2, 1, 2, 1),
        (1, 2, 1, 3, 1),
        (1, 3, 1, 1, 1),
        (1, 3, 1, 2, 1),
        (1, 3, 1, 3, 1),
        (2, 1, 1, 2, 1),
        (2, 1, 1, 3, 1),
        (2, 1, 2, 1, 1),
        (2, 1, 2, 2, 1),
        (2, 1, 2, 3, 1),
        (2, 1, 3, 1, 1),
        (2, 1, 3, 2, 1),
        (2, 2, 1, 1, 1),
        (2, 2, 1, 2, 1),
        (2, 2, 1, 3, 1),
        (2, 3, 1, 1, 1),
        (2, 3, 1, 2, 1),
        (2, 3, 1, 3, 1),
        (3, 1, 1, 1, 1),
        (3, 1, 1, 2, 1),
        (3, 1, 1, 3, 1),
        (3, 1, 2, 1, 1),
        (3, 1, 2, 2, 1),
        (3, 1, 2, 3, 1),
        (3, 1, 3, 1, 1),
        (3, 2, 1, 1, 1),
        (3, 2, 1, 2, 1),
        (3, 2, 1, 3, 1),
        (3, 3, 1, 1, 1),
        (3, 3, 1, 2, 1),
        (3, 3, 1, 3, 1)
    }

    # GRUPO 3: Escassa-Mais
    grupo_3 = {
        (1, 2, 2, 1, 1),
        (1, 2, 2, 2, 1),
        (1, 2, 2, 3, 1),
        (2, 1, 3, 3, 1),
        (2, 2, 2, 1, 1),
        (2, 2, 2, 2, 1),
        (2, 2, 2, 3, 1),
        (2, 2, 3, 1, 1),
        (2, 2, 3, 2, 1),
        (3, 1, 3, 2, 1),
        (3, 1, 3, 3, 1),
        (3, 2, 2, 1, 1),
        (3, 2, 2, 2, 1),
        (3, 2, 2, 3, 1)
    }

    # GRUPO 4: Mediana
    grupo_4 = {
        (1, 2, 3, 1, 1),
        (1, 2, 3, 2, 1),
        (1, 2, 3, 3, 1),
        (1, 3, 2, 1, 1),
        (1, 3, 2, 2, 1),
        (1, 3, 2, 3, 1),
        (1, 3, 3, 1, 1),
        (2, 2, 3, 3, 1),
        (2, 3, 2, 1, 1),
        (2, 3, 2, 2, 1),
        (2, 3, 2, 3, 1),
        (3, 2, 3, 1, 1),
        (3, 2, 3, 2, 1),
        (3, 3, 2, 1, 1),
        (3, 3, 2, 2, 1)
    }

    # GRUPO 5: Uniforme
    grupo_5 = {
        (1, 3, 3, 2, 1),
        (1, 3, 3, 3, 1),
        (2, 3, 3, 1, 1),
        (2, 3, 3, 2, 1),
        (3, 2, 3, 3, 1),
        (3, 3, 2, 3, 1),
        (3, 3, 3, 1, 1)
    }

    # GRUPO 6: Excessiva
    grupo_6 = {
        (2, 3, 3, 3, 1), 
        (3, 3, 3, 2, 1), 
        (3, 3, 3, 3, 1)
    }

    # ---------------------------------------------------------
    # LÓGICA DE CLASSIFICAÇÃO (BUSCA RÁPIDA)
    # ---------------------------------------------------------

    # Prioridade para Roi 5 (conforme planilha)
    # roi_5 == 2 -> 7 (Nao-Identificada)
    # roi_5 == 3 -> 8 (Sem-Classificacao)
    if roi_5 == 3: return 8
    if roi_5 == 2: return 7

    # Verificação por grupos (roi_5 == 1)
    if atual in grupo_1: return 1
    if atual in grupo_2: return 2
    if atual in grupo_3: return 3
    if atual in grupo_4: return 4
    if atual in grupo_5: return 5
    if atual in grupo_6: return 6

    return 8  # Fallback final (fora da tabela)

''' 

'''

def classificar_carcaca(roi_1, roi_2, roi_3, roi_4, roi_5, roi_6):
    # Criamos a tupla da carcaça atual para comparação
    atual = (roi_1, roi_2, roi_3, roi_4, roi_5)

    # ---------------------------------------------------------
    # DEFINIÇÃO DOS GRUPOS (SETS)  (compatível com a planilha PhyComb R1 Michel)
    # ---------------------------------------------------------

    # GRUPO 1: Ausente
    grupo_1 = {
        (1, 1, 1, 1, 1),
        (1, 1, 1, 2, 1),
        (1, 1, 2, 1, 1),
        (1, 1, 2, 2, 1),
        (1, 1, 3, 1, 1), 
        (2, 1, 1, 1, 1),
        (3, 1, 1, 1, 1),
    }

    # GRUPO 2: Escassa
    grupo_2 = {
        (1, 1, 1, 3, 1),
        (1, 1, 2, 3, 1),
        (1, 1, 3, 2, 1),
        (1, 1, 3, 3, 1),
        (1, 2, 1, 1, 1),
        (1, 2, 1, 2, 1),
        (1, 2, 1, 3, 1),
        (1, 3, 1, 1, 1),
        (1, 3, 1, 2, 1),
        (1, 3, 1, 3, 1),
        (2, 1, 1, 2, 1),
        (2, 1, 1, 3, 1),
        (2, 1, 3, 1, 1),
        (2, 2, 1, 1, 1),
        (2, 2, 1, 2, 1),
        (2, 2, 1, 3, 1),
        (2, 3, 1, 1, 1),
        (2, 3, 1, 2, 1),
        (2, 3, 1, 3, 1),
        (3, 1, 1, 2, 1),
        (3, 1, 1, 3, 1),
        (3, 1, 2, 1, 1),
        (3, 1, 2, 2, 1),
        (3, 1, 2, 3, 1),
        (3, 1, 3, 1, 1),
        (3, 2, 1, 1, 1),
        (3, 2, 1, 2, 1),
        (3, 2, 1, 3, 1),
        (3, 3, 1, 1, 1),
        (3, 3, 1, 2, 1),
        (3, 3, 1, 3, 1)
    }

    # GRUPO 3: Escassa-Mais
    grupo_3 = {
        (1, 2, 2, 1, 1),
        (1, 2, 2, 2, 1),
        (1, 2, 2, 3, 1),
        (2, 1, 2, 1, 1),
        (2, 1, 2, 2, 1),
        (2, 1, 3, 3, 1),
        (2, 1, 3, 2, 1),
        (2, 1, 2, 3, 1),
        (2, 2, 2, 1, 1),
        (2, 2, 3, 1, 1),
        (3, 1, 3, 2, 1),
        (3, 1, 3, 3, 1),
        (3, 2, 2, 1, 1)
    }

    # GRUPO 4: Mediana
    grupo_4 = {
        (1, 2, 3, 1, 1),
        (1, 2, 3, 2, 1),
        (1, 2, 3, 3, 1),
        (1, 3, 2, 1, 1),
        (1, 3, 2, 2, 1),
        (1, 3, 2, 3, 1),
        (1, 3, 3, 1, 1),
        (2, 2, 2, 2, 1),
        (2, 2, 2, 3, 1),
        (2, 2, 3, 2, 1),
        (2, 3, 2, 1, 1),
        (2, 3, 2, 2, 1),
        (2, 3, 2, 3, 1),
        (2, 3, 3, 2, 1),
        (3, 2, 2, 3, 1),
        (3, 2, 2, 2, 1),
        (3, 2, 3, 1, 1),
        (3, 2, 3, 2, 1),
        (3, 3, 2, 1, 1),
        (3, 3, 2, 2, 1)
    }

    # GRUPO 5: Uniforme
    grupo_5 = {
        (1, 3, 3, 2, 1),
        (1, 3, 3, 3, 1),
        (2, 2, 3, 3, 1),
        (2, 3, 3, 1, 1),
        (2, 3, 3, 3, 1),
        (3, 2, 3, 3, 1),
        (3, 3, 2, 3, 1),
        (3, 3, 3, 1, 1)
    }

    # GRUPO 6: Excessiva
    grupo_6 = { 
        (3, 3, 3, 2, 1), 
        (3, 3, 3, 3, 1)
    }

    # ---------------------------------------------------------
    # LÓGICA DE CLASSIFICAÇÃO (BUSCA RÁPIDA)
    # ---------------------------------------------------------

    # Prioridade para Roi 5 (conforme planilha)
    # roi_5 == 2 -> 7 (Nao-Identificada)
    # roi_5 == 3 -> 8 (Sem-Classificacao)
    if roi_5 == 3: return 8
    if roi_5 == 2: return 7

    # Verificação por grupos (roi_5 == 1)
    if atual in grupo_1: return 1
    if atual in grupo_2: return 2
    if atual in grupo_3: return 3
    if atual in grupo_4: return 4
    if atual in grupo_5: return 5
    if atual in grupo_6: return 6

    return 8  # Fallback final (fora da tabela)

'''
'''
def classificar_carcaca(roi_1, roi_2, roi_3, roi_4, roi_5, roi_6):

    atual = (roi_1, roi_2, roi_3, roi_4, roi_5)

    # ---------------------------------------------------------
    # DEFINIÇÃO DOS GRUPOS (somente classes 1,2,3 agora)
    # ---------------------------------------------------------

    # GRUPO 1: Ausente
    grupo_1 = {
        (1, 1, 1, 1, 1),
        (1, 1, 1, 2, 1),
        (1, 1, 2, 1, 1),
        (1, 1, 2, 2, 1),
        (1, 1, 3, 1, 1),
        (2, 1, 1, 1, 1),
        (3, 1, 1, 1, 1),
    }

    # GRUPO 2: Escassa
    grupo_2 = {
        (1, 1, 1, 3, 1),
        (1, 1, 2, 3, 1),
        (1, 1, 3, 2, 1),
        (1, 1, 3, 3, 1),
        (1, 2, 1, 1, 1),
        (1, 2, 1, 2, 1),
        (1, 2, 1, 3, 1),
        (1, 3, 1, 1, 1),
        (1, 3, 1, 2, 1),
        (1, 3, 1, 3, 1),
        (2, 1, 1, 2, 1),
        (2, 1, 1, 3, 1),
        (2, 1, 3, 1, 1),
        (2, 2, 1, 1, 1),
        (2, 2, 1, 2, 1),
        (2, 2, 1, 3, 1),
        (2, 3, 1, 1, 1),
        (2, 3, 1, 2, 1),
        (2, 3, 1, 3, 1),
        (3, 1, 1, 2, 1),
        (3, 1, 1, 3, 1),
        (3, 1, 2, 1, 1),
        (3, 1, 2, 2, 1),
        (3, 1, 2, 3, 1),
        (3, 1, 3, 1, 1),
        (3, 2, 1, 1, 1),
        (3, 2, 1, 2, 1),
        (3, 2, 1, 3, 1),
        (3, 3, 1, 1, 1),
        (3, 3, 1, 2, 1),
        (3, 3, 1, 3, 1)
    }

    # GRUPO 3: Escassa-Mais
    grupo_3 = {
        (1, 2, 2, 1, 1),
        (1, 2, 2, 2, 1),
        (1, 2, 2, 3, 1),
        (2, 1, 2, 1, 1),
        (2, 1, 2, 2, 1),
        (2, 1, 3, 3, 1),
        (2, 1, 3, 2, 1),
        (2, 1, 2, 3, 1),
        (2, 2, 2, 1, 1),
        (2, 2, 3, 1, 1),
        (3, 1, 3, 2, 1),
        (3, 1, 3, 3, 1),
        (3, 2, 2, 1, 1)
    }

    # ---------------------------------------------------------
    # PRIORIDADE ROI 5 (IDENTIFICAÇÃO DA CARCAÇA)
    # ---------------------------------------------------------

    if roi_5 == 3:
        return 8  # Sem-Classificacao

    if roi_5 == 2:
        return 7  # Nao-Identificada

    # ---------------------------------------------------------
    # CLASSIFICAÇÃO DIRETA VIA ROI 6
    # ---------------------------------------------------------

    if roi_6 == 2:
        return 4  # Mediana

    if roi_6 == 3:
        return 5  # Uniforme

    if roi_6 == 4:
        return 6  # Excessiva

    # ---------------------------------------------------------
    # ROI 6 == 1 -> usar tabela antiga (1,2,3)
    # ---------------------------------------------------------

    if atual in grupo_1:
        return 1

    if atual in grupo_2:
        return 2

    if atual in grupo_3:
        return 3

    return 8  # fallback

'''

def classificar_carcaca(roi_1, roi_2, roi_3, roi_4, roi_5, roi_6):

    atual = (roi_1, roi_2, roi_3, roi_4, roi_5)

    # ---------------------------------------------------------
    # DEFINIÇÃO DOS GRUPOS
    # ---------------------------------------------------------

    # GRUPO 1: Ausente
    grupo_1 = {
        (1,1,1,1,1),(1,1,1,2,1),(1,1,2,1,1),(1,1,2,2,1),
        (1,1,3,1,1),(2,1,1,1,1),(3,1,1,1,1)
    }

    # GRUPO 2: Escassa
    grupo_2 = {
        (1,1,1,3,1),(1,1,2,3,1),(1,1,3,2,1),(1,1,3,3,1),
        (1,2,1,1,1),(1,2,1,2,1),(1,2,1,3,1),
        (1,3,1,1,1),(1,3,1,2,1),(1,3,1,3,1),
        (2,1,1,2,1),(2,1,1,3,1),(2,1,3,1,1),
        (2,2,1,1,1),(2,2,1,2,1),(2,2,1,3,1),
        (2,3,1,1,1),(2,3,1,2,1),(2,3,1,3,1),
        (3,1,1,2,1),(3,1,1,3,1),
        (3,1,2,1,1),(3,1,2,2,1),(3,1,2,3,1),
        (3,1,3,1,1),
        (3,2,1,1,1),(3,2,1,2,1),(3,2,1,3,1),
        (3,3,1,1,1),(3,3,1,2,1),(3,3,1,3,1)
    }

    # GRUPO 3: Escassa-Mais
    grupo_3 = {
        (1,2,2,1,1),(1,2,2,2,1),(1,2,2,3,1),
        (2,1,2,1,1),(2,1,2,2,1),(2,1,3,3,1),
        (2,1,3,2,1),(2,1,2,3,1),
        (2,2,2,1,1),(2,2,3,1,1),
        (3,1,3,2,1),(3,1,3,3,1),
        (3,2,2,1,1)
    }

    # ---------------------------------------------------------
    # PRIORIDADE 1: ROI 5
    # ---------------------------------------------------------

    if roi_5 == 3:
        return 8  # Sem-Classificacao

    if roi_5 == 2:
        return 7  # Nao-Identificada

    # ---------------------------------------------------------
    # PRIORIDADE 2: ROI 6
    # ---------------------------------------------------------

    if roi_6 == 2:
        return 4

    if roi_6 == 3:
        return 5

    if roi_6 == 4:
        return 6

    # ---------------------------------------------------------
    # ROI6 == 1 → usar tabela
    # ---------------------------------------------------------

    if roi_6 == 1:
        if atual in grupo_1:
            return 1

        if atual in grupo_2:
            return 2

        if atual in grupo_3:
            return 3

        return 3  # fallback Escassa-Mais

    return 8

pasta_auditoria_img = get_path("auditabilidade/imagens")
os.makedirs(pasta_auditoria_img, exist_ok=True)



def gerar_nome_imagem(class_str, roi_1, roi_2, roi_3, roi_4, roi_5):
    timestamp = datetime.now().strftime("%Y_%m_%d_%H-%M-%S.%f")

    nome = (
        f"_TZ-0300_{timestamp}_"
        f"r1-{roi_1}_r2-{roi_2}_r3-{roi_3}_"
        f"r4-{roi_4}_r5-{roi_5}_"
        f"{class_str}.jpg"
    )

    return nome

def overlay_result_bottom(image, result_text):
    img = image.copy()

    h, w = img.shape[:2]
    bottom_height = int(h * 0.1)
    y_start = h - bottom_height

    # Fundo preto
    img[y_start:h, :] = (0, 0, 0)

    font = cv.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    text_color = (0, 255, 0)

    (text_w, text_h), _ = cv.getTextSize(
        result_text, font, font_scale, thickness
    )

    x = (w - text_w) // 2
    y = y_start + (bottom_height + text_h) // 2

    cv.putText(
        img,
        result_text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv.LINE_AA
    )

    return img

'''
def upload_image_ftp(local_path):
    # LÊ VARIÁVEIS SOMENTE AQUI
    ftp_enable = VarHandler.get("btn_active_ftp")
    if not ftp_enable:
        return

    ftp_host = VarHandler.get("ftp_host")
    ftp_user = VarHandler.get("ftp_user")
    ftp_pass = VarHandler.get("ftp_pass")
    ftp_remote_dir = VarHandler.get("remote_path")

    if not all([ftp_host, ftp_user, ftp_pass, ftp_remote_dir]):
        logging.warning("[FTP] Configuração incompleta")
        return

    if not os.path.exists(local_path):
        return

    filename = os.path.basename(local_path)

    try:
        with ftplib.FTP(ftp_host, timeout=3) as ftp:
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(ftp_remote_dir)

            with open(local_path, "rb") as f:
                ftp.storbinary(f"STOR {filename}", f)

        logging.info(f"[FTP] Enviado: {filename}")

    except ftplib.all_errors as e:
        logging.error(f"[FTP] Erro ao enviar {filename}: {e}")
'''

import ftplib
import os
import logging

def upload_image_ftp(local_path):
    ftp_enable = VarHandler.get("btn_active_ftp")
    if not ftp_enable:
        return

    ftp_host = VarHandler.get("ftp_host")
    ftp_user = VarHandler.get("ftp_user")
    ftp_pass = VarHandler.get("ftp_pass")
    ftp_remote_dir = VarHandler.get("remote_path")

    if not all([ftp_host, ftp_user, ftp_pass, ftp_remote_dir]):
        logging.warning("[FTP] Configuração incompleta")
        return

    if not os.path.exists(local_path):
        return

    filename = os.path.basename(local_path)

    try:
        with ftplib.FTP(timeout=3) as ftp:
            ftp.connect(ftp_host, 2021)   # 👈 PORTA AQUI
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(ftp_remote_dir)

            with open(local_path, "rb") as f:
                ftp.storbinary(f"STOR {filename}", f)

        logging.info(f"[FTP] Enviado: {filename}")

    except ftplib.all_errors as e:
        logging.error(f"[FTP] Erro ao enviar {filename}: {e}")


def consolidar_resultado_peca(amostras_peca):
    if not amostras_peca:
        return None

    classes_validas = [sample for sample in amostras_peca if sample["class_carcaca"] in range(1, 7)]
    candidatos = classes_validas if classes_validas else amostras_peca

    frequencias = {}
    for sample in candidatos:
        class_carcaca = sample["class_carcaca"]
        frequencias[class_carcaca] = frequencias.get(class_carcaca, 0) + 1

    maior_frequencia = max(frequencias.values())
    classes_empate = {
        class_carcaca for class_carcaca, total in frequencias.items()
        if total == maior_frequencia
    }

    for sample in reversed(candidatos):
        if sample["class_carcaca"] in classes_empate:
            return sample

    return candidatos[-1]


def publicar_resultado_peca(sample_final):
    class_carcaca = sample_final["class_carcaca"]
    roi_1, roi_2, roi_3, roi_4, roi_5, _ = sample_final["rois"]

    VarHandler.set("class_carcaca", class_carcaca)
    VarHandler.set("con_roi_result", class_carcaca)

    if class_carcaca in range(1, 8):
        nome = f"con_roi_{class_carcaca}"
        VarHandler.set(nome, (VarHandler.get(nome) or 0) + 1)

        total = 0
        for i in range(1, 8):
            total += (VarHandler.get(f"con_roi_{i}") or 0)

        VarHandler.set("cont_roi_total", total)

    SysHandler.set("_ta_update", True)

    logging.info(
        f"[PECA FINALIZADA] ROI={roi_1, roi_2, roi_3, roi_4, roi_5} "
        f"=> class={class_carcaca}"
    )

    if VarHandler.get("btn_save_image"):
        if not os.path.exists(pasta_auditoria_img):
            os.makedirs(pasta_auditoria_img, exist_ok=True)
            logging.info(f"Pasta criada: {pasta_auditoria_img}")

        class_str = CLASS_CARCACA_STR.get(class_carcaca, "Nao_Identificada")
        nome_arquivo = gerar_nome_imagem(
            class_str,
            roi_1,
            roi_2,
            roi_3,
            roi_4,
            roi_5
        )

        caminho = os.path.join(pasta_auditoria_img, nome_arquivo)
        cv.imwrite(caminho, sample_final["snapshot"])
        upload_image_ftp(caminho)

        logging.info(f"Imagem salva e enviada via FTP: {nome_arquivo}")
        logging.info(f"Imagem salva: {nome_arquivo} | class={class_carcaca}")


last_class_carcaca = None
presenca_anterior = False
janela_ativa = False
peca_fechada = False
amostras_peca = []

while True:
    img, frameid, timestamp = input_stream()
    img_cam_1, img_cam_2, cam_index_is_zero, cam_2_status = global_tabs.check_two_cams(img, input_stream.shapes)
    VarHandler.set("var_to_disable_cam_2", cam_2_status)
    if cam_index_is_zero:
        VarHandler.set("var_bin_cam_selection", 0)
    loop_time = timestamp - last_timestamp

    user_current_tab = VarHandler.get('_sys_current_tab')
    presenca_peca = bool(VarHandler.get(SINAL_PRESENCA_VAR))

    if presenca_peca and not presenca_anterior:
        janela_ativa = True
        peca_fechada = False
        amostras_peca = []
        logging.info("[PECA] Janela aberta por sinal de presenca")

    if not presenca_peca and presenca_anterior and janela_ativa and not peca_fechada:
        sample_final = consolidar_resultado_peca(amostras_peca)
        if sample_final is not None:
            publicar_resultado_peca(sample_final)
            last_class_carcaca = sample_final["class_carcaca"]
        janela_ativa = False
        peca_fechada = False
        amostras_peca = []
        logging.info("[PECA] Janela fechada por queda do sinal de presenca")

    VarHandler.set("loop_time_ms", round(loop_time))
    fps = round(1000 / (loop_time + 0.01), 2)
    VarHandler.set('fps', fps)
    update_from_vars = VarHandler.get("_var_update")
    update_from_automation = SysHandler.get("_ta_update_from_automation")
    new_read_automation = SysHandler.get("_ta_read_update")

    current_language = SysHandler.get_current_language()
    if user_current_language != current_language:
        user_current_language = current_language
        multiclassifier_edge.current_language = user_current_language
        binarizer_edge.current_language = user_current_language
        anchorage_manager_cam_1.current_laguage = user_current_language
        anchorage_manager_cam_2.current_laguage = user_current_language
        update_from_vars = True
    
    if  update_from_vars:
        multiclassifier_edge.should_update_from_ui = True
        anchorage_manager_cam_1.should_update_from_ui = True
        anchorage_manager_cam_2.should_update_from_ui = True
        binarizer_edge.should_update_from_ui = True

    if read_automation != new_read_automation or update_from_automation: 
        read_automation = new_read_automation.copy()
        multiclassifier_edge.should_update_from_ui = True
        anchorage_manager_cam_1.should_update_from_ui = True
        anchorage_manager_cam_2.should_update_from_ui = True
        binarizer_edge.should_update_from_ui = True

    multiclassifier_edge.update(img)

    

    # ----- RESET DE CONTADORES (POR NÍVEL - INDEPENDENTE DE TRIGGER) -----
    if VarHandler.get("btn_resset_con_roi"):

        logging.info("Reset de contadores solicitado pela UI")

        # Zera contadores individuais
        for i in range(1, 8):
            VarHandler.set(f"con_roi_{i}", 0)

        # Zera contador total
        VarHandler.set("cont_roi_total", 0)

        # Consome o botão (volta para False)
        VarHandler.set("btn_resset_con_roi", False)


        # Força atualização de UI / automação
        SysHandler.set("_ta_update", True)
    # -------------------------------------------------------------------


    selected_cam = VarHandler.get("var_bin_cam_selection")
    if not selected_cam:
        binarizer_edge.update(img_cam_1)
    else:
        binarizer_edge.update(img_cam_2)

    binarizer_edge_cam_1.update(img_cam_1)
    anchorage_manager_cam_1.update(img_cam_1, binarizer = binarizer_edge_cam_1)
    if img_cam_2 is not None:
        binarizer_edge_cam_2.update(img_cam_2)
        anchorage_manager_cam_2.update(img_cam_2, binarizer = binarizer_edge_cam_2)

    global_tabs.reload_recipes(
        binarizer_edge,
        anchorage_manager_cam_1,
        binarizer_edge_cam_1,
        anchorage_manager_cam_2,
        binarizer_edge_cam_2,
    )

    if img.shape != previous_image_shape:
        logging.info("Reallocate image memory...")
        previous_image_shape = img.shape
        multiclassifier_edge.draw_image_list = global_tabs.create_views(
            multiclassifier_edge.draw_image_list,
            binarizer_edge,
            binarizer_edge_cam_1,
            binarizer_edge_cam_2,
            anchorage_manager_cam_1,
            anchorage_manager_cam_2
        )

    # position adjustament pipeline exec
    enable_simple_anchorage_cam_1 = VarHandler.get("enable_simple_anchorage_cam_1")
    enable_simple_anchorage_cam_2 = VarHandler.get("enable_simple_anchorage_cam_2")
    img_anchored = global_tabs.position_adjustament_pipeline(
        img_cam_1, 
        img_cam_2, 
        user_current_tab, 
        bin_tabs, 
        enable_simple_anchorage_cam_1, 
        enable_simple_anchorage_cam_2,
        anchorage_manager_cam_1,
        binarizer_edge_cam_1, 
        anchorage_manager_cam_2,
        binarizer_edge_cam_2
    )
    if np.sum(img_anchored) > 0:
        img = img_anchored

    if user_current_tab not in non_processing_tabs:
        multiclassifier_edge.should_process = presenca_peca and janela_ativa and not peca_fechada
        if multiclassifier_edge.should_process:
            img_snapshot = img.copy()
            multiclassifier_edge.process(img)

            roi_1 = int(VarHandler.get("roi-1"))
            roi_2 = int(VarHandler.get("roi-2"))
            roi_3 = int(VarHandler.get("roi-3"))
            roi_4 = int(VarHandler.get("roi-4"))
            roi_5 = int(VarHandler.get("roi-5"))
            roi_6 = int(VarHandler.get("roi-6"))

            class_carcaca = classificar_carcaca(
                roi_1, roi_2, roi_3, roi_4, roi_5, roi_6
            )

            amostras_peca.append({
                "class_carcaca": class_carcaca,
                "snapshot": img_snapshot,
                "rois": (roi_1, roi_2, roi_3, roi_4, roi_5, roi_6),
            })

            logging.info(
                f"[AMOSTRA] {len(amostras_peca)}/{AMOSTRAS_POR_PECA} "
                f"ROI={roi_1, roi_2, roi_3, roi_4, roi_5} => class={class_carcaca}"
            )

            if len(amostras_peca) >= AMOSTRAS_POR_PECA:
                sample_final = consolidar_resultado_peca(amostras_peca)
                if sample_final is not None:
                    publicar_resultado_peca(sample_final)
                    last_class_carcaca = sample_final["class_carcaca"]
                peca_fechada = True
                logging.info("[PECA] Janela fechada por quantidade de amostras")

    elif user_current_tab in bin_tabs:
        binarizer_edge.process(img) 
    else:
        multiclassifier_edge.should_process = False
        # cv_app.should_process = False

    # TODO: choose which Application should render for streaming
    multiclassifier_edge.io_bound_tasks(img)

    # ----------------------------------------------------
    # OVERLAY SOMENTE NA ABA ESTATÍSTICAS
    # ----------------------------------------------------
    TAB_ESTATISTICAS = 26

    if user_current_tab == TAB_ESTATISTICAS:

        class_str = CLASS_CARCACA_STR.get(last_class_carcaca, "NAO-INSPECIONADA")
        texto_overlay = f"Classificacao: {class_str}"

        # img = overlay_result_bottom(img, texto_overlay)
        VarHandler.set("class_string_ui", texto_overlay)
    multiclassifier_edge.update(img)

    presenca_anterior = presenca_peca

    #----- Reset Contadores ----------
    if VarHandler.get("btn_resset_con_roi"):
        for i in range(1, 8):
            VarHandler.set(f"con_roi_{i}", 0)

        VarHandler.set("cont_roi_total", 0)
        VarHandler.set("btn_resset_con_roi", False)

        SysHandler.set("_ta_update", True)
    #----------------------------------

    global_tabs.stream_routine(
        output_stream,
        user_current_tab,
        cam_1_tabs,
        cam_2_tabs,
        multiclassifier_edge.stream_image,
        img,
        img_cam_1,
        img_cam_2,
        frameid,
        timestamp,
    )

    last_timestamp = timestamp
