
import torch
from flwr.simulation import start_simulation
from flwr.client import Client, ClientApp
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.server.strategy import FedAvg
from fed_vit_lora.client_app import client_fn
from fed_vit_lora.server_app import server_fn

def main():
    num_partitions = 2  # Simulate 2 clients
    num_rounds = 3
    
    # 1. Define ClientApp
    # We need to wrap client_fn to inject partition IDs in simulation
    def client_fn_simulation(cid: str):
        # Create a mock context or just instantiate the client directly
        # In simulation, 'cid' is passed.
        
        # We need to adapt the client_fn from client_app.py which expects Context
        # or just instantiate the client directly here.
        from fed_vit_lora.client_app import FlowerClient
        return FlowerClient(
            partition_id=int(cid),
            num_partitions=num_partitions,
            use_lora=True
        ).to_client()

    # 2. Define ServerApp
    # We can reuse the strategy from server_app.py
    strategy = FedAvg(
        fraction_fit=1.0, 
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
    )

    # 3. Start Simulation
    print("Starting Flower Simulation...")
    history = start_simulation(
        client_fn=client_fn_simulation,
        num_clients=num_partitions,
        config=ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 2, "num_gpus": 0.5 if torch.cuda.is_available() else 0},
    )

    # 4. Save Results
    import pickle
    with open("history.pkl", "wb") as f:
        pickle.dump(history, f)
    print("Simulation complete. History saved to history.pkl")

if __name__ == "__main__":
    main()
