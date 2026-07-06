
# Rodar:   python -u main.py

import os

# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
RF_WORKSPACE = "machine-learn-xxiwx"
RF_PROJECT   = "tcc-detector-de-manga"
RF_VERSION   = 5
RF_FORMAT    = "yolov8"
API_KEY      = "API_KEY" 
EPOCAS    = 100
IMGSZ     = 640
PACIENCIA = 20
SEED      = 42
PROJETO   = "frutify_det"

WORKERS = 16
CACHE   = True

# 3 YOLOs nano (rapido). RT-DETR ficou de fora por inviabilidade de tempo/custo.
MODELOS = {
    "yolo26n": {"classe": "YOLO", "checkpoint": "yolo26n.pt", "batch": 16},
    "yolo11n": {"classe": "YOLO", "checkpoint": "yolo11n.pt", "batch": 16},
    "yolov8n": {"classe": "YOLO", "checkpoint": "yolov8n.pt", "batch": 16},
    # "rtdetr": {"classe": "RTDETR", "checkpoint": "rtdetr-l.pt", "batch": 4}, 
    # tentei usar para fazer a comparação de CNNs e Transformers, mas é muito pesado
}

H3_METRICA = "mAP50"
H3_ALVO    = 0.70

CAMINHO_MLFLOW = "/workspace/mlruns"

# ---------------------------------------------------------------------------
# 2. Variaveis de ambiente do MLflow (ANTES de importar ultralytics)
# ---------------------------------------------------------------------------
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_TRACKING_URI"]     = f"file:{CAMINHO_MLFLOW}"
os.environ["MLFLOW_EXPERIMENT_NAME"]  = f"frutify_det_{RF_PROJECT}"

# ---------------------------------------------------------------------------
# 3. Imports
# ---------------------------------------------------------------------------
import random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import torch
from ultralytics import YOLO, RTDETR, settings

warnings.filterwarnings("ignore")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    print("AVISO: sem GPU detectada. Vai rodar na CPU (lento).")
else:
    print("GPU:", torch.cuda.get_device_name(0))

CLASSES_ULTRALYTICS = {"YOLO": YOLO, "RTDETR": RTDETR}

# ---------------------------------------------------------------------------
# 4. TESTE DE CONEXAO DO MLFLOW (antes de treinar)
# ---------------------------------------------------------------------------
print("\n----- testando conexao com o MLflow -----")
try:
    import mlflow
    mlflow.set_tracking_uri(f"file:{CAMINHO_MLFLOW}")
    mlflow.set_experiment(f"frutify_det_{RF_PROJECT}")
    with mlflow.start_run(run_name="teste_conexao"):
        mlflow.log_param("status", "ok")
    MLFLOW_OK = True
    settings.update({"mlflow": True})
    print(f"MLflow OK -> gravando em {CAMINHO_MLFLOW}")
except Exception as e:
    MLFLOW_OK = False
    try:
        settings.update({"mlflow": False})
    except Exception:
        pass
    print("MLflow FALHOU -> seguindo SEM tracking. Motivo:", e)

# ---------------------------------------------------------------------------
# 5. Dados - baixar do Roboflow
# ---------------------------------------------------------------------------
from roboflow import Roboflow
rf = Roboflow(api_key=API_KEY)
versao  = rf.workspace(RF_WORKSPACE).project(RF_PROJECT).version(RF_VERSION)
dataset = versao.download(RF_FORMAT)
RAIZ = Path(dataset.location)

arquivo_yaml = RAIZ / "data.yaml"
config_dados = yaml.safe_load(open(arquivo_yaml))
config_dados["path"]  = str(RAIZ)
config_dados["train"] = "train/images"
config_dados["val"]   = "valid/images"
config_dados["test"]  = "test/images" if (RAIZ / "test/images").exists() else "valid/images"
yaml.safe_dump(config_dados, open(arquivo_yaml, "w"))
DATA_YAML = str(arquivo_yaml)

NUM_CLASSES   = config_dados.get("nc")
NOMES_CLASSES = config_dados.get("names")
def _contar(split):
    pasta = RAIZ / split / "images"
    return len(list(pasta.glob("*"))) if pasta.exists() else 0
if config_dados["test"] == "valid/images":
    print("AVISO: sem split de test, usando valid como teste.")
print("Classes:", NUM_CLASSES, NOMES_CLASSES)
print(f"Imagens -> treino: {_contar('train')} | val: {_contar('valid')} | teste: {_contar('test')}")

# ---------------------------------------------------------------------------
# 6. Funcoes
# ---------------------------------------------------------------------------
def treinar_modelo(nome, cfg):
    Classe = CLASSES_ULTRALYTICS[cfg["classe"]]
    modelo = Classe(cfg["checkpoint"])
    modelo.train(
        data=DATA_YAML, epochs=EPOCAS, imgsz=IMGSZ, batch=cfg["batch"],
        patience=PACIENCIA, seed=SEED, device=DEVICE,
        workers=WORKERS, cache=CACHE,
        project=PROJETO, name=nome, exist_ok=True, verbose=True,
    )
    return modelo


def coletar_metricas(nome, nome_classe, caminho_best):
    if not caminho_best.exists():
        raise FileNotFoundError(f"best.pt nao encontrado em {caminho_best}")
    Classe = CLASSES_ULTRALYTICS[nome_classe]
    modelo = Classe(str(caminho_best))
    m = modelo.val(split="test", data=DATA_YAML, imgsz=IMGSZ, device=DEVICE,
                   name=f"{nome}_teste", exist_ok=True, verbose=False)
    num_params = sum(p.numel() for p in modelo.model.parameters())
    return {
        "mAP50":       float(m.box.map50),
        "mAP50_95":    float(m.box.map),
        "latencia_ms": float(m.speed.get("inference", float("nan"))),
        "params_M":    num_params / 1e6,
        "tamanho_MB":  caminho_best.stat().st_size / 1e6,
        "matriz_png":  str(Path(m.save_dir) / "confusion_matrix.png"), 
    }


def logar_mlflow_teste(nome, metricas, cfg):
    if not MLFLOW_OK:
        return
    with mlflow.start_run(run_name=f"{nome}_teste"):
        mlflow.log_params({"checkpoint": cfg["checkpoint"], "epocas": EPOCAS,
                           "imgsz": IMGSZ, "batch": cfg["batch"]})
        mlflow.log_metrics({
            "mAP50": metricas["mAP50"], "mAP50_95": metricas["mAP50_95"],
            "latencia_ms": metricas["latencia_ms"],
            "params_M": metricas["params_M"], "tamanho_MB": metricas["tamanho_MB"],
        })
        if Path(metricas["matriz_png"]).exists():
            mlflow.log_artifact(metricas["matriz_png"])

# ---------------------------------------------------------------------------
# 7. Treino  (guarda o caminho REAL do best.pt de cada modelo)
# ---------------------------------------------------------------------------
resultados, falhas, caminhos_best = {}, {}, {}
for nome, cfg in MODELOS.items():
    print(f"\n===== treinando {nome} ({cfg['checkpoint']}, batch={cfg['batch']}) =====")
    try:
        modelo = treinar_modelo(nome, cfg)
        caminhos_best[nome] = Path(modelo.trainer.save_dir) / "weights" / "best.pt" 
        print(f"[{nome}] OK -> {caminhos_best[nome]}")
    except Exception as e:
        falhas[nome] = str(e)
        print(f"[{nome}] FALHOU: {e}")
print("\nTreino concluido. OK:", list(caminhos_best), "| Falhas:", list(falhas))

# ---------------------------------------------------------------------------
# 8. Avaliacao no teste  (defensivo: erro num modelo nao derruba os outros)
# ---------------------------------------------------------------------------
for nome, cfg in MODELOS.items():
    if nome not in caminhos_best:
        continue
    try:
        resultados[nome] = coletar_metricas(nome, cfg["classe"], caminhos_best[nome])
        r = resultados[nome]
        print(f"[{nome}] mAP50={r['mAP50']:.4f}  mAP50-95={r['mAP50_95']:.4f}  "
              f"latencia={r['latencia_ms']:.1f}ms  {r['params_M']:.1f}M params")
        logar_mlflow_teste(nome, resultados[nome], cfg)
    except Exception as e:
        print(f"[{nome}] avaliacao FALHOU (treino ok, so a metrica falhou): {e}")

# ---------------------------------------------------------------------------
# 9. Tabela comparativa
# ---------------------------------------------------------------------------
linhas = []
for nome, r in resultados.items():
    metrica_h3 = r["mAP50"] if H3_METRICA == "mAP50" else r["mAP50_95"]
    linhas.append({
        "modelo":         nome,
        "mAP50":          round(r["mAP50"], 4),
        "mAP50-95":       round(r["mAP50_95"], 4),
        "params_M":       round(r["params_M"], 2),
        "tamanho_MB":     round(r["tamanho_MB"], 2),
        "latencia_ms":    round(r["latencia_ms"], 2),
        f"H3_{H3_METRICA}>={H3_ALVO}": "PASSOU" if metrica_h3 >= H3_ALVO else "NAO",
    })
tabela = pd.DataFrame(linhas).sort_values("mAP50-95", ascending=False).reset_index(drop=True)
tabela.to_csv(f"frutify_det_{RF_PROJECT}.csv", index=False)
print("\n", tabela.to_string(index=False))

# ---------------------------------------------------------------------------
# 10. Bloco de resultados
# ---------------------------------------------------------------------------
tabela_txt = tabela.to_string(index=False) if len(tabela) else "(sem resultados)"
falhas_txt = "\n".join(f"  - {k}: {v}" for k, v in falhas.items()) or "  (nenhuma)"
print(f"""
============== RESULTADOS FRUTIFY - DETECCAO ==============
Dataset: {RF_PROJECT} v{RF_VERSION} | {NUM_CLASSES} classes: {NOMES_CLASSES}
Config: epocas={EPOCAS} (patience={PACIENCIA}), imgsz={IMGSZ}, seed={SEED}
Cache={CACHE} workers={WORKERS} | MLflow={'ON' if MLFLOW_OK else 'OFF'}
Checagem H3: {H3_METRICA} >= {H3_ALVO}

{tabela_txt}

Falhas de treino:
{falhas_txt}
==========================================================
""")