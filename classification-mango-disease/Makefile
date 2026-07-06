.PHONY: sync mlflow train

# Porta da UI. Sobreponha se a 5000 estiver ocupada:  make mlflow PORT=5001
PORT ?= 5000

sync:
	uv sync

# Sobe a UI do MLflow no http://localhost:$(PORT) (backend sqlite mlflow.db).
mlflow:
	uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port $(PORT)

# Treino roda no RunPod; --group train instala o stack pesado (torch, ultralytics...).
train:
	uv run --group train python -u main.py
