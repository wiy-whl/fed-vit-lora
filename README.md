# Federated ViT + LoRA with Flower

This project implements a Federated Learning system using Vision Transformers (ViT) and LoRA (Low-Rank Adaptation) for Chest X-ray classification.

## Structure

- `task.py`: Contains the model definition (ViT + LoRA), data loading (Hugging Face Datasets), and training/evaluation loops.
- `client_app.py`: Defines the Flower Client.
- `server_app.py`: Defines the Flower Server strategy (FedAvg).
- `simulation.py`: A script to simulate the federated learning process on a single machine.
- `requirements.txt`: Python dependencies.

## Setup

1. Create a virtual environment (optional but recommended):
   ```bash
   conda create -n fedvit_lora python=3.10
   conda activate fedvit_lora
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Simulation

Run the simulation script to verify everything works locally:

```bash
python simulation.py
```

## Cloud / Colab Usage (Git Sync Method)

1. Commit this folder to your GitHub repository.
2. In Colab, clone your repository.
3. Install requirements.
4. Run `python simulation.py`.
