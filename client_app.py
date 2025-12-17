import torch
from flwr.client import NumPyClient, ClientApp
from flwr.common import Context
from fed_vit_lora.task import (
    load_data,
    load_model,
    train,
    test,
    get_weights,
    set_weights,
    get_device,
)

class FlowerClient(NumPyClient):
    def __init__(self, partition_id, num_partitions, use_lora):
        self.device = get_device()
        self.model = load_model(use_lora=use_lora).to(self.device)
        self.trainloader, self.testloader = load_data(partition_id, num_partitions)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        # Read training config
        epochs = config.get("local_epochs", 1)
        
        train(self.model, self.trainloader, epochs=epochs, device=self.device)
        
        return get_weights(self.model), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loss, accuracy = test(self.model, self.testloader, self.device)
        return loss, len(self.testloader.dataset), {"accuracy": accuracy}

def client_fn(context: Context):
    # Get partition id associated with this client node
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    
    return FlowerClient(
        partition_id=partition_id, 
        num_partitions=num_partitions, 
        use_lora=True
    ).to_client()

# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)
