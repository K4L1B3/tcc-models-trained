
# Rodar:   python -u main.py
import os

# ---------------------------------------------------------------------------
# 1. CONFIG - tudo que voce mexe esta aqui
# ---------------------------------------------------------------------------
RF_WORKSPACE = "machine-learn-xxiwx"
RF_PROJECT   = "tcc-doenca-de-folha"   
RF_VERSION   = 15                     
RF_FORMAT    = "folder"                
API_KEY      = "API_KEY"  

EPOCAS  = 50          
IMGSZ   = 224
BATCH   = 32
LR      = 1e-3
SEED    = 42
WORKERS = 8            # L40 tem varios vCPUs -> mais processos carregando imagem

META_F1   = 0.80       # H2 (fruto) = 0.80 | H1 (folha) = 0.90
YOLO_CKPT = "yolov8n-cls.pt"

CAMINHO_MLFLOW = "/workspace/mlruns"   

# ---------------------------------------------------------------------------
# 2. Variaveis de ambiente do MLflow (ANTES de importar o ultralytics!)
# ---------------------------------------------------------------------------
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_TRACKING_URI"]     = f"file:{CAMINHO_MLFLOW}"
os.environ["MLFLOW_EXPERIMENT_NAME"]  = f"frutify_clf_{RF_PROJECT}"

# ---------------------------------------------------------------------------
# 3. Imports
# ---------------------------------------------------------------------------
import glob, copy, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    print("AVISO: sem GPU detectada. Vai rodar na CPU (lento).")
else:
    print("GPU:", torch.cuda.get_device_name(0))

# ---------------------------------------------------------------------------
# 4. TESTE DE CONEXAO DO MLFLOW (antes de treinar)
# ---------------------------------------------------------------------------
print("\n----- testando conexao com o MLflow -----")
try:
    import mlflow
    mlflow.set_tracking_uri(f"file:{CAMINHO_MLFLOW}")
    mlflow.set_experiment(f"frutify_clf_{RF_PROJECT}")
    with mlflow.start_run(run_name="teste_conexao"):
        mlflow.log_param("status", "ok")
    MLFLOW_OK = True
    print(f"MLflow OK -> gravando em {CAMINHO_MLFLOW}")
except Exception as e:
    MLFLOW_OK = False
    print("MLflow FALHOU -> seguindo SEM tracking. Motivo:", e)

try:
    from ultralytics import settings
    settings.update({"mlflow": False})
except Exception:
    pass

# ---------------------------------------------------------------------------
# 5. Dados - baixar do Roboflow
# ---------------------------------------------------------------------------
from roboflow import Roboflow
rf = Roboflow(api_key=API_KEY)
versao  = rf.workspace(RF_WORKSPACE).project(RF_PROJECT).version(RF_VERSION)
dataset = versao.download(RF_FORMAT)
RAIZ = Path(dataset.location)

PASTA_TREINO = RAIZ / "train"
PASTA_VAL    = RAIZ / "valid"
PASTA_TESTE  = RAIZ / "test" if (RAIZ / "test").exists() else RAIZ / "valid"
if PASTA_TESTE == PASTA_VAL:
    print("AVISO: sem split de test, usando valid como teste.")
print("Dataset em:", RAIZ)

# ---------------------------------------------------------------------------
# 6. Transforms + DataLoaders  (com o FIX de alinhamento de classes)
# ---------------------------------------------------------------------------
MEDIA_IMAGENET  = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

transform_treino = transforms.Compose([
    transforms.RandomResizedCrop(IMGSZ, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET),
])
transform_avaliacao = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMGSZ),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET),
])

# treino define as classes canonicas
ds_treino     = ImageFolder(PASTA_TREINO, transform=transform_treino)
NOMES_CLASSES = ds_treino.classes
NUM_CLASSES   = len(NOMES_CLASSES)
MAPA_TREINO   = ds_treino.class_to_idx        

def carregar_alinhado(pasta, transform):

    ds = ImageFolder(pasta, transform=transform)
    remap = {idx_local: MAPA_TREINO[nome] for nome, idx_local in ds.class_to_idx.items()}
    ds.samples      = [(caminho, remap[alvo]) for caminho, alvo in ds.samples]
    ds.targets      = [alvo for _, alvo in ds.samples]
    ds.class_to_idx = dict(MAPA_TREINO)
    ds.classes      = list(NOMES_CLASSES)
    return ds

ds_val   = carregar_alinhado(PASTA_VAL,   transform_avaliacao)
ds_teste = carregar_alinhado(PASTA_TESTE, transform_avaliacao)

loader_treino = DataLoader(ds_treino, batch_size=BATCH, shuffle=True,  num_workers=WORKERS, pin_memory=True)
loader_val    = DataLoader(ds_val,    batch_size=BATCH, shuffle=False, num_workers=WORKERS, pin_memory=True)
loader_teste  = DataLoader(ds_teste,  batch_size=BATCH, shuffle=False, num_workers=WORKERS, pin_memory=True)

print("Classes:", NOMES_CLASSES)
print(f"Imagens -> treino: {len(ds_treino)} | val: {len(ds_val)} | teste: {len(ds_teste)}")

# ---------------------------------------------------------------------------
# 7. Funcoes
# ---------------------------------------------------------------------------
def acuracia_no_loader(modelo, loader):
    modelo.eval()
    certos = total = 0
    with torch.no_grad():
        for imagens, rotulos in loader:
            previstas = modelo(imagens.to(DEVICE)).argmax(1).cpu()
            certos += (previstas == rotulos).sum().item()
            total  += len(rotulos)
    return certos / total


def treinar(modelo, nome):
    modelo = modelo.to(DEVICE)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR)
    agendador  = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=EPOCAS)
    criterio   = nn.CrossEntropyLoss()

    melhor_acuracia, melhores_pesos = 0.0, None
    for epoca in range(EPOCAS):
        modelo.train()
        for imagens, rotulos in loader_treino:
            imagens, rotulos = imagens.to(DEVICE), rotulos.to(DEVICE)
            otimizador.zero_grad()
            perda = criterio(modelo(imagens), rotulos)
            perda.backward()
            otimizador.step()
        agendador.step()

        acuracia_val = acuracia_no_loader(modelo, loader_val)     # seleciona pelo val
        if acuracia_val > melhor_acuracia:
            melhor_acuracia = acuracia_val
            melhores_pesos  = copy.deepcopy(modelo.state_dict())
        print(f"[{nome}] epoca {epoca+1:>2}/{EPOCAS} - val acc {acuracia_val:.3f}")

    modelo.load_state_dict(melhores_pesos)     # restaura o melhor
    print(f"[{nome}] melhor val acc: {melhor_acuracia:.3f}")
    return modelo


def coletar_predicoes(modelo, loader):
    modelo.eval()
    reais, previstas = [], []
    with torch.no_grad():
        for imagens, rotulos in loader:
            saida = modelo(imagens.to(DEVICE))
            previstas.extend(saida.argmax(1).cpu().numpy())
            reais.extend(rotulos.numpy())
    return np.array(reais), np.array(previstas)


def avaliar(classes_reais, classes_previstas):
    todos = list(range(NUM_CLASSES))         
    return {
        "f1_macro":  f1_score(classes_reais, classes_previstas, average="macro",
                              labels=todos, zero_division=0),
        "acuracia":  accuracy_score(classes_reais, classes_previstas),
        "relatorio": classification_report(classes_reais, classes_previstas, labels=todos,
                                            target_names=NOMES_CLASSES,
                                            output_dict=True, zero_division=0),
        "matriz":    confusion_matrix(classes_reais, classes_previstas, labels=todos),
    }


def plotar_matriz(matriz, nome):
    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=NOMES_CLASSES)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"Matriz de confusao - {nome}")
    plt.tight_layout()
    fig.savefig(f"cm_{nome}.png", dpi=150)
    plt.close(fig)


def logar_mlflow(nome, resultado, params):
    if not MLFLOW_OK:
        return
    with mlflow.start_run(run_name=nome):
        mlflow.log_params(params)
        mlflow.log_metric("f1_macro", resultado["f1_macro"])
        mlflow.log_metric("acuracia", resultado["acuracia"])
        for classe in NOMES_CLASSES:
            mlflow.log_metric(f"f1_{classe}", resultado["relatorio"][classe]["f1-score"])
        png = f"cm_{nome}.png"
        if Path(png).exists():
            mlflow.log_artifact(png)

# ---------------------------------------------------------------------------
# 8. Modelos torchvision - MobileNetV3-Large e EfficientNet-B0
# ---------------------------------------------------------------------------
def construir_mobilenet():
    m = torchvision.models.mobilenet_v3_large(weights="DEFAULT")
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    return m

def construir_efficientnet():
    m = torchvision.models.efficientnet_b0(weights="DEFAULT")
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    return m

resultados = {}
modelos_torchvision = {
    "mobilenetv3":  construir_mobilenet(),
    "efficientnet": construir_efficientnet(),
}
for nome, modelo in modelos_torchvision.items():
    print(f"\n===== {nome} =====")
    modelo = treinar(modelo, nome)
    reais, previstas = coletar_predicoes(modelo, loader_teste)    
    print(f"[{nome}] F1-macro no teste: {resultados[nome]['f1_macro']:.4f}")
    plotar_matriz(resultados[nome]["matriz"], nome)
    logar_mlflow(nome, resultados[nome], {"arch": nome, "epocas": EPOCAS, "imgsz": IMGSZ})

# ---------------------------------------------------------------------------
# 9. Modelo YOLO - YOLOv8n-cls (via Ultralytics)
# ---------------------------------------------------------------------------
from ultralytics import YOLO

link_val = RAIZ / "val"                  # Ultralytics procura 'val'; Roboflow exporta 'valid'
if not link_val.exists():
    os.symlink(PASTA_VAL, link_val)

yolo = YOLO(YOLO_CKPT)
yolo.train(data=str(RAIZ), epochs=EPOCAS, imgsz=IMGSZ, batch=BATCH,
           workers=WORKERS, seed=SEED, verbose=True)

# predicoes no TESTE, mapeando pelo NOME da classe 
indice_da_classe = {nome: i for i, nome in enumerate(NOMES_CLASSES)}
reais, previstas = [], []
for classe in NOMES_CLASSES:
    for caminho in glob.glob(str(PASTA_TESTE / classe / "*")):
        r = yolo.predict(caminho, verbose=False)[0]
        nome_previsto = r.names[r.probs.top1]
        previstas.append(indice_da_classe[nome_previsto])
        reais.append(indice_da_classe[classe])

resultados["yolov8-cls"] = avaliar(np.array(reais), np.array(previstas))
print(f"[yolov8-cls] F1-macro no teste: {resultados['yolov8-cls']['f1_macro']:.4f}")
plotar_matriz(resultados["yolov8-cls"]["matriz"], "yolov8-cls")
logar_mlflow("yolov8-cls", resultados["yolov8-cls"],
             {"arch": YOLO_CKPT, "epocas": EPOCAS, "imgsz": IMGSZ})

# ---------------------------------------------------------------------------
# 10. Tabela comparativa
# ---------------------------------------------------------------------------
linhas = []
for nome, r in resultados.items():
    linhas.append({
        "modelo":   nome,
        "f1_macro": round(r["f1_macro"], 4),
        "acuracia": round(r["acuracia"], 4),
        f"meta_F1>={META_F1}": "PASSOU" if r["f1_macro"] >= META_F1 else "NAO",
    })
tabela = pd.DataFrame(linhas).sort_values("f1_macro", ascending=False).reset_index(drop=True)
tabela.to_csv(f"frutify_clf_{RF_PROJECT}.csv", index=False)
print("\n", tabela.to_string(index=False))

# ---------------------------------------------------------------------------
# 11. Bloco de resultados
# ---------------------------------------------------------------------------
melhor = tabela.iloc[0]["modelo"]
f1_por_classe = {c: round(resultados[melhor]["relatorio"][c]["f1-score"], 3) for c in NOMES_CLASSES}
print(f"""
============== RESULTADOS FRUTIFY - CLASSIFICACAO ==============
Dataset: {RF_PROJECT} v{RF_VERSION} | {NUM_CLASSES} classes
Classes: {NOMES_CLASSES}
Imagens -> treino {len(ds_treino)} | val {len(ds_val)} | teste {len(ds_teste)}
Config: epocas={EPOCAS}, imgsz={IMGSZ}, batch={BATCH}, meta_F1={META_F1}
MLflow={'ON' if MLFLOW_OK else 'OFF'}

{tabela.to_string(index=False)}

Melhor modelo: {melhor}
F1 por classe (melhor modelo): {f1_por_classe}
===============================================================
""")