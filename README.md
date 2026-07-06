# Frutify — Modelos treinados (TCC)

Comparação de modelos de visão computacional para uma aplicação de manga
("Frutify"). O repositório reúne três experimentos independentes, cada um em sua
própria pasta com seu próprio ambiente `uv`, datasets do Roboflow e tracking no
MLflow.

Os datasets, pesos (`*.pt`), saídas de treino (`runs/`, `mlruns/`, `mlflow.db`) e
`.venv/` **não** são versionados (ver `.gitignore`) — cada pasta baixa o dataset do
Roboflow na hora de treinar.

## Os três experimentos

| Pasta | Tarefa | Modelos comparados | Métrica / meta | Melhor resultado |
|---|---|---|---|---|
| `detection-mango/` | Detecção de manga (5 classes) | YOLOv8n, YOLO11n, YOLO26n | mAP50 ≥ 0.70 (H3) | YOLO11n — mAP50 **0.963** |
| `classification-mango-disease/` | Doença em **fruto** (5 classes) | MobileNetV3-L, EfficientNet-B0, YOLOv8n-cls | F1-macro ≥ 0.80 (H2) | YOLOv8n-cls — F1 **0.950** |
| `classification-mango-leaf/` | Doença em **folha** (10 classes) | MobileNetV3-L, EfficientNet-B0, YOLOv8n-cls | F1-macro ≥ 0.90 (H1) | MobileNetV3 / YOLOv8n-cls — F1 **0.993** |

Resultados completos ficam no `*.csv` de cada pasta e nas matrizes de confusão
(`*_cm_*.png`, `cm_*.png`).

## Como rodar

Cada pasta tem o mesmo `Makefile`. Requer [uv](https://docs.astral.sh/uv/).

```bash
cd detection-mango        # ou classification-mango-disease / classification-mango-leaf
make sync                 # instala as dependências
make train                # roda o main.py (treino + avaliação)
make mlflow               # abre a UI do MLflow em http://localhost:5000
```

Antes de treinar, edite o topo de `main.py`:

- `API_KEY` — sua chave do Roboflow (o dataset é baixado no início do script).
- `CAMINHO_MLFLOW` — está apontando para `/workspace/mlruns` (treino roda em GPU no
  RunPod). Ajuste para um caminho local se for rodar na sua máquina.

O treino precisa de GPU; sem GPU o script avisa e roda na CPU (lento). As duas
pastas de classificação separam o `torch`/`ultralytics` num grupo `train` que só é
instalado quando necessário (`uv run --group train ...`, já embutido no `make train`).

## Como funciona (resumo)

- **Detecção**: treina 3 YOLOs nano via Ultralytics, avalia no split de teste e
  compara mAP50 / mAP50-95 / latência / tamanho.
- **Classificação**: fine-tuning de MobileNetV3 e EfficientNet (torchvision, pesos
  ImageNet) + YOLOv8n-cls, seleção pelo melhor F1 no validation, avaliação final no
  teste com F1-macro, acurácia e matriz de confusão.
- Tudo logado no MLflow (`mlflow.db` sqlite); se o MLflow falhar, o treino segue sem
  tracking.

## Datasets (Roboflow)

Workspace `machine-learn-xxiwx`, licença CC BY 4.0.

- `detection-mango/` — [tcc-detector-de-manga](https://app.roboflow.com/machine-learn-xxiwx/tcc-detector-de-manga/5)
- `classification-mango-disease/` — [tcc-doenca-em-fruto](https://app.roboflow.com/machine-learn-xxiwx/tcc-doenca-em-fruto/4)
- `classification-mango-leaf/` — [tcc-doenca-de-folha](https://app.roboflow.com/machine-learn-xxiwx/tcc-doenca-de-folha/15)
