from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.server.strategy import FedAvg
from flwr.common import Context

def server_fn(context: Context):
    # Define strategy
    strategy = FedAvg(
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0, # Sample 100% of available clients for evaluation
        min_fit_clients=2,  # Never sample less than 2 clients for training
        min_evaluate_clients=2, # Never sample less than 2 clients for evaluation
        min_available_clients=2, # Wait until at least 2 clients are available
    )
    
    # Construct ServerConfig
    config = ServerConfig(num_rounds=3)
    
    return ServerAppComponents(strategy=strategy, config=config)

# Note: In newer Flower versions, ServerApp is instantiated differently or 
# handled via `flwr run`. For simulation in a notebook/script, we might use 
# `start_simulation`. 
# However, to define a ServerApp for `flwr run`, we follow standards:

app = ServerApp(components=server_fn)
