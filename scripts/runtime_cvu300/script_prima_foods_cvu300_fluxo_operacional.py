"""
Runtime operacional da CVU300 para a Prima Foods.

Fluxo esperado por frame:
- receber a imagem da camera dentro do loop
- executar a analise de visao
- preparar a imagem desenhada para stream
- salvar imagem original e audit quando houver resultado final
- registrar uma linha no CSV diario
- enviar as duas imagens por FTP na ordem original -> audit

Observacoes:
- o loop permanece orientado a frame/trigger
- `analisar_frame(...)` e o ponto de encaixe do algoritmo de visao
- os percentuais esquerda/direita sao sempre relativos ao stream
"""

import csv
import ftplib
import logging
from datetime import datetime
from pathlib import Path

import cv2 as cv

from cv_applications.global_tabs_methods import global_tabs
from edge import ImageInputStream, ImageOutputStream, VarHandler
from edge.utils import get_path
from system.system_vars import SysHandler


CLASS_LABELS = {
    1: "Ausente",
    2: "Escassa",
    3: "Escassa-Mais",
    4: "Mediana",
    5: "Uniforme",
    6: "Excessiva",
    7: "Nao-Identificada",
    8: "Sem-Classificacao",
}

ORIENTACAO_SIGLAS = {
    1: "CE",
    2: "CD",
    3: "CV",
}

ROI_NAMES = ("roi_1", "roi_2", "roi_3", "roi_4")
SIDE_NAMES = ("esquerda", "direita")
DEFAULT_FTP_PORT = 2021
FTP_TIMEOUT_SECONDS = 3

CSV_HEADERS = [
    "timestamp",
    "arquivo_original",
    "arquivo_audit",
    "orientacao_int",
    "orientacao_str",
    "classe_int",
    "classe_str",
    "gordura_total_int",
    "gordura_esquerda_int",
    "gordura_direita_int",
    "roi_1_int",
    "roi_2_int",
    "roi_3_int",
    "roi_4_int",
    "roi_1_esquerda_int",
    "roi_2_esquerda_int",
    "roi_3_esquerda_int",
    "roi_4_esquerda_int",
    "roi_1_direita_int",
    "roi_2_direita_int",
    "roi_3_direita_int",
    "roi_4_direita_int",
]


def to_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def garantir_variaveis_base() -> None:
    for nome, valor in {"fps": 0.0, "loop_time_ms": 0}.items():
        if VarHandler.get(nome) is None:
            VarHandler.set(nome, valor)


def garantir_pastas_saida() -> tuple[Path, Path]:
    pasta_imagens = Path(get_path("auditabilidade/imagens"))
    pasta_csv = Path(get_path("auditabilidade/csv"))
    pasta_imagens.mkdir(parents=True, exist_ok=True)
    pasta_csv.mkdir(parents=True, exist_ok=True)
    return pasta_imagens, pasta_csv


def classe_para_texto(classe_int: int) -> str:
    return CLASS_LABELS.get(to_int(classe_int, 8), "Sem-Classificacao")


def orientacao_para_sigla(orientacao_int: int) -> str:
    return ORIENTACAO_SIGLAS.get(to_int(orientacao_int, 3), "CV")


def timestamp_nome_padrao() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H-%M-%S")


def timestamp_csv_padrao() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def gerar_nomes_saida(resultado: dict) -> tuple[str, str]:
    timestamp_nome = str(resultado.get("timestamp_nome") or timestamp_nome_padrao())
    orientacao_str = orientacao_para_sigla(resultado.get("orientacao_int", 3))
    classe_str = classe_para_texto(resultado.get("classe_int", 8))
    nome_base = f"{timestamp_nome}-{orientacao_str}-{classe_str}"
    return f"{nome_base}.png", f"{nome_base}-AUDIT.png"


def salvar_frame(path: Path, frame) -> None:
    if not cv.imwrite(str(path), frame):
        raise RuntimeError(f"Falha ao salvar imagem: {path}")


def salvar_imagens_saida(resultado: dict, pasta_imagens: Path) -> tuple[Path, Path]:
    nome_original, nome_audit = gerar_nomes_saida(resultado)
    caminho_original = pasta_imagens / nome_original
    caminho_audit = pasta_imagens / nome_audit

    salvar_frame(caminho_original, resultado["frame_original"])
    salvar_frame(caminho_audit, resultado["frame_audit"])
    return caminho_original, caminho_audit


def csv_diario_path(pasta_csv: Path, timestamp_csv: str) -> Path:
    data_base = timestamp_csv[:10]
    return pasta_csv / f"{data_base}-resultados.csv"


def construir_linha_csv(resultado: dict, nome_original: str, nome_audit: str) -> dict:
    row = {
        "timestamp": str(resultado["timestamp_csv"]),
        "arquivo_original": nome_original,
        "arquivo_audit": nome_audit,
        "orientacao_int": to_int(resultado.get("orientacao_int"), 3),
        "orientacao_str": orientacao_para_sigla(resultado.get("orientacao_int", 3)),
        "classe_int": to_int(resultado.get("classe_int"), 8),
        "classe_str": classe_para_texto(resultado.get("classe_int", 8)),
        "gordura_total_int": to_int(resultado.get("gordura_total_int"), 0),
        "gordura_esquerda_int": to_int(resultado.get("gordura_esquerda_int"), 0),
        "gordura_direita_int": to_int(resultado.get("gordura_direita_int"), 0),
    }

    for roi_name in ROI_NAMES:
        row[f"{roi_name}_int"] = to_int(resultado.get(f"{roi_name}_int"), 0)
        for side_name in SIDE_NAMES:
            row[f"{roi_name}_{side_name}_int"] = to_int(resultado.get(f"{roi_name}_{side_name}_int"), 0)

    return row


def append_csv_diario(resultado: dict, pasta_csv: Path, nome_original: str, nome_audit: str) -> None:
    timestamp_csv = str(resultado.get("timestamp_csv") or timestamp_csv_padrao())
    resultado["timestamp_csv"] = timestamp_csv
    csv_path = csv_diario_path(pasta_csv, timestamp_csv)
    existe = csv_path.exists()
    row = construir_linha_csv(resultado, nome_original, nome_audit)

    with csv_path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_HEADERS)
        if not existe:
            writer.writeheader()
        writer.writerow(row)


def ftp_habilitado() -> bool:
    return bool(VarHandler.get("btn_active_ftp"))


def carregar_config_ftp() -> tuple[str, str, str, str, int] | None:
    ftp_host = VarHandler.get("ftp_host")
    ftp_user = VarHandler.get("ftp_user")
    ftp_pass = VarHandler.get("ftp_pass")
    ftp_remote_dir = VarHandler.get("remote_path")
    ftp_port = to_int(VarHandler.get("ftp_port"), DEFAULT_FTP_PORT)

    if not all([ftp_host, ftp_user, ftp_pass, ftp_remote_dir]):
        logging.warning("[FTP] Configuracao incompleta")
        return None

    return ftp_host, ftp_user, ftp_pass, ftp_remote_dir, ftp_port


def upload_paths_ftp(paths: list[Path]) -> None:
    if not ftp_habilitado():
        return

    config = carregar_config_ftp()
    if config is None:
        return

    ftp_host, ftp_user, ftp_pass, ftp_remote_dir, ftp_port = config

    try:
        with ftplib.FTP(timeout=FTP_TIMEOUT_SECONDS) as ftp:
            ftp.connect(ftp_host, ftp_port)
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(ftp_remote_dir)

            for local_path in paths:
                if not local_path.exists():
                    continue
                with local_path.open("rb") as fp:
                    ftp.storbinary(f"STOR {local_path.name}", fp)
                logging.info("[FTP] Enviado: %s", local_path.name)

    except ftplib.all_errors as exc:
        logging.error("[FTP] Erro ao enviar imagens: %s", exc)


def processar_saida_final(resultado: dict, pasta_imagens: Path, pasta_csv: Path) -> None:
    caminho_original, caminho_audit = salvar_imagens_saida(resultado, pasta_imagens)
    append_csv_diario(resultado, pasta_csv, caminho_original.name, caminho_audit.name)
    upload_paths_ftp([caminho_original, caminho_audit])


def atualizar_metricas_loop(timestamp_atual, timestamp_anterior) -> None:
    loop_time = max(0, timestamp_atual - timestamp_anterior)
    VarHandler.set("loop_time_ms", round(loop_time))
    VarHandler.set("fps", round(1000 / (loop_time + 0.01), 2))


def sincronizar_update_automacao(read_automation):
    update_from_vars = VarHandler.get("_var_update")
    update_from_automation = SysHandler.get("_ta_update_from_automation")
    new_read_automation = SysHandler.get("_ta_read_update")

    if update_from_vars or update_from_automation or read_automation != new_read_automation:
        if hasattr(new_read_automation, "copy"):
            read_automation = new_read_automation.copy()
        else:
            read_automation = new_read_automation
        SysHandler.set("_ta_update", True)

    return read_automation


def analisar_frame(img, frameid, timestamp):
    """
    Ponto de encaixe do algoritmo real.

    Deve retornar `None` enquanto nao houver resultado final.
    Quando houver resultado final, retornar um dicionario com pelo menos:
    - frame_stream
    - frame_original
    - frame_audit
    - orientacao_int
    - classe_int
    - gordura_total_int
    - gordura_esquerda_int
    - gordura_direita_int
    - roi_1_int .. roi_4_int
    - roi_1_esquerda_int .. roi_4_esquerda_int
    - roi_1_direita_int .. roi_4_direita_int
    - salvar_saida = True
    """
    return {
        "frame_stream": img,
        "frame_original": img,
        "frame_audit": img,
        "orientacao_int": 3,
        "classe_int": 8,
        "gordura_total_int": 0,
        "gordura_esquerda_int": 0,
        "gordura_direita_int": 0,
        "roi_1_int": 0,
        "roi_2_int": 0,
        "roi_3_int": 0,
        "roi_4_int": 0,
        "roi_1_esquerda_int": 0,
        "roi_2_esquerda_int": 0,
        "roi_3_esquerda_int": 0,
        "roi_4_esquerda_int": 0,
        "roi_1_direita_int": 0,
        "roi_2_direita_int": 0,
        "roi_3_direita_int": 0,
        "roi_4_direita_int": 0,
        "salvar_saida": False,
    }


garantir_variaveis_base()
pasta_imagens, pasta_csv = garantir_pastas_saida()

input_stream = ImageInputStream()
output_stream = ImageOutputStream()

last_timestamp = None
read_automation = SysHandler.get("_ta_read_update")

while True:
    img, frameid, timestamp = input_stream()
    SysHandler.set("_ta_update", True)

    if last_timestamp is None:
        VarHandler.set("loop_time_ms", 0)
        VarHandler.set("fps", 0.0)
    else:
        atualizar_metricas_loop(timestamp, last_timestamp)

    user_current_tab = VarHandler.get("_sys_current_tab")
    read_automation = sincronizar_update_automacao(read_automation)

    resultado = analisar_frame(img, frameid, timestamp)
    frame_stream = img

    if resultado and resultado.get("salvar_saida"):
        processar_saida_final(resultado, pasta_imagens, pasta_csv)
    if resultado and resultado.get("frame_stream") is not None:
        frame_stream = resultado["frame_stream"]

    global_tabs.stream_routine(
        output_stream,
        user_current_tab,
        set(),
        set(),
        frame_stream,
        frame_stream,
        frame_stream,
        None,
        frameid,
        timestamp,
    )

    last_timestamp = timestamp
