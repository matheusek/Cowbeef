"""
Base enxuta para CVU300.

Mantem apenas:
- leitura da camera
- stream da imagem
- integracao com variaveis do sistema
- uma camera

Observacao importante:
- `input_stream()` bloqueia esperando frame novo
- em camera por trigger, cada iteracao do loop acontece por frame recebido
- logo, `_ta_update`, `fps`, `loop_time_ms` e leitura de variaveis sao atualizados no ritmo dos frames
"""

from edge import ImageInputStream, ImageOutputStream, VarHandler
from system.system_vars import SysHandler
from cv_applications.global_tabs_methods import global_tabs


def garantir_variaveis_base() -> None:
    defaults = {
        "fps": 0.0,
        "loop_time_ms": 0,
    }
    for nome, valor in defaults.items():
        if VarHandler.get(nome) is None:
            VarHandler.set(nome, valor)


garantir_variaveis_base()

input_stream = ImageInputStream()
output_stream = ImageOutputStream()

img, frameid, timestamp = input_stream()
last_timestamp = timestamp
read_automation = SysHandler.get("_ta_read_update")

SysHandler.set("_ta_update", True)

while True:
    img_cam_1 = img
    img_cam_2 = None

    loop_time = max(0, timestamp - last_timestamp)
    VarHandler.set("loop_time_ms", round(loop_time))
    VarHandler.set("fps", round(1000 / (loop_time + 0.01), 2))

    user_current_tab = VarHandler.get("_sys_current_tab")
    update_from_vars = VarHandler.get("_var_update")
    update_from_automation = SysHandler.get("_ta_update_from_automation")
    new_read_automation = SysHandler.get("_ta_read_update")

    if update_from_vars or update_from_automation or read_automation != new_read_automation:
        read_automation = new_read_automation.copy() if hasattr(new_read_automation, "copy") else new_read_automation
        SysHandler.set("_ta_update", True)

    global_tabs.stream_routine(
        output_stream,
        user_current_tab,
        set(),
        set(),
        img_cam_1,
        img,
        img_cam_1,
        img_cam_2,
        frameid,
        timestamp,
    )

    last_timestamp = timestamp
    img, frameid, timestamp = input_stream()
