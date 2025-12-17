import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from flwr.common import NDArrays
from collections import OrderedDict

# Constants
MODEL_NAME = "google/vit-base-patch16-224"
BATCH_SIZE = 32
NUM_CLASSES = 2  # Normal vs Pneumonia/COVID (Simplified)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(partition_id: int = 0, num_partitions: int = 1):
    """Load partition of the Chest X-ray dataset."""
    # Using a smaller dataset for demonstration/experiment speed
    # 'keremberke/chest-xray-classification' is good for this.
    # Alternatives: 'alkzar90/NIH-Chest-X-ray-dataset' (Larger)
    dataset = load_dataset("keremberke/chest-xray-classification", name="full")
    
    # Preprocessing
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    
    def transform(batch):
        # Take key 'image' (or 'file_name' if raw) - check dataset structure
        # keremberke dataset usually has 'image_file_path' and 'labels' objects
        # Actually it returns PIL images in 'image' column
        inputs = processor([x.convert("RGB") for x in batch["image"]], return_tensors="pt")
        inputs["labels"] = batch["labels"]
        return inputs

    # Split dataset based on partition_id (Simulating Federated Data)
    # We use the 'train' split for federation
    full_train = dataset["train"]
    # Simple partition: split indices
    num_samples = len(full_train)
    partition_size = num_samples // num_partitions
    start_idx = partition_id * partition_size
    end_idx = start_idx + partition_size
    
    # Select partition
    partition_data = full_train.select(range(start_idx, end_idx))
    # We use validation set as local test set
    val_data = dataset["validation"] # Or 'test'

    # Apply transforms
    # Note: set_transform is efficient but for PyTorch Dataloader we might want 
    # a collate_fn or apply before. HuggingFace datasets with_transform is good.
    partition_data.set_transform(transform)
    val_data.set_transform(transform)

    def collate_fn(batch):
        return {
            "pixel_values": torch.stack([x["pixel_values"][0] for x in batch]),
            "labels": torch.tensor([x["labels"] for x in batch])
        }

    trainloader = DataLoader(partition_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valloader = DataLoader(val_data, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    return trainloader, valloader

def load_model(use_lora: bool = True):
    """Load ViT model, optionally with LoRA."""
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True 
    )
    
    # Freeze base model parameters if using LoRA
    if use_lora:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["query", "value"], # Apply LoRA to attention mechanisms
            lora_dropout=0.1,
            bias="none",
            modules_to_save=["classifier"], # Ensure head is trainable
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    return model

def train(model, trainloader, epochs, device):
    """Local training loop."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    model.train()
    
    for _ in range(epochs):
        for batch in trainloader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

def test(model, testloader, device):
    """Local evaluation loop."""
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    model.eval()
    loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in testloader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss += outputs.loss.item()
            _, predicted = torch.max(outputs.logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = correct / total
    return loss / len(testloader), accuracy

def get_weights(model) -> NDArrays:
    """Get model weights as a list of NumPy ndarrays."""
    # For LoRA, we might only want to send trainable parameters to save bandwidth
    # But usually Federated Learning sends state_dict.
    # Here we convert the state_dict to NDArrays
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_weights(model, weights: NDArrays):
    """Set model weights from a list of NumPy ndarrays."""
    state_dict = OrderedDict(
        {k: torch.tensor(v) for k, v in zip(model.state_dict().keys(), weights)}
    )
    model.load_state_dict(state_dict, strict=True)
