import pickle
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

def plot_metric_from_history(
    hist_file: str = "history.pkl", 
    save_plot_path: str = "results.png"
):
    """
    Load Flower history and plot accuracy/loss.
    """
    try:
        with open(hist_file, "rb") as f:
            history = pickle.load(f)
    except FileNotFoundError:
        print(f"File {hist_file} not found. Run simulation.py first.")
        return

    # Extract centralized (server-side) evaluation metrics if available
    # Or distributed (client-side) metrics aggregated
    # Structure of history: history.metrics_distributed['accuracy'] -> [(round, value), ...]
    
    rounds, accuracy = [], []
    if "accuracy" in history.metrics_distributed:
        for r, acc in history.metrics_distributed["accuracy"]:
            rounds.append(r)
            accuracy.append(acc)
            
    plt.figure(figsize=(10, 5))
    
    # Plot Distributed Accuracy
    if rounds:
        plt.plot(rounds, accuracy, marker='o', label='Distributed Accuracy')
        plt.title("Federated Learning Performance (ViT + LoRA)")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.grid(True)
        plt.legend()
        plt.savefig(save_plot_path)
        print(f"Plot saved to {save_plot_path}")
    else:
        print("No accuracy metrics found in history. Did you define 'evaluate' in your client?")

if __name__ == "__main__":
    plot_metric_from_history()
