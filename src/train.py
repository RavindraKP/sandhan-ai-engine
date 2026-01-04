import torch
import yaml
import torch.nn as nn
import torch.optim as optim
import os
import time
from models import UPSCKnowledgeTracer

try:
    with open("deployment_config.yaml", "r") as f:
        config = yaml.safe_load(f)
except FileNotFoundError:
    print("❌ Config not found.")
    exit()

def train_model():
    print("🔥 Starting Model Training (Smart Checkpointing)...")
    start_time = time.time()
    
    # 1. Load Data
    data_path = config['paths']['graph_tensors']
    if not os.path.exists(data_path):
        print(f"❌ Missing Graph Data.")
        return

    data = torch.load(data_path)
    
    # 2. Setup Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"   - Accelerator: {device} 🚀")
    
    # 3. Initialize
    model = UPSCKnowledgeTracer(
        num_users=data['num_users'], 
        num_questions=data['num_questions'], 
        hidden_dim=config['model']['hidden_dim']
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config['model']['learning_rate'])
    criterion = nn.BCELoss()
    
    edge_index = data['edge_index'].to(device)
    labels = data['labels'].to(device)
    u_idx = edge_index[0]
    q_idx = edge_index[1]
    
    # 4. Loop with Checkpointing
    model.train()
    best_acc = 0.0  # <--- Track best score
    
    epochs = config['model']['epochs']
    print(f"   - Training for {epochs} Epochs...")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        preds = model(edge_index, u_idx, q_idx)
        loss = criterion(preds, labels)
        
        # Calculate Accuracy
        predicted_classes = (preds > 0.5).float()
        correct_predictions = (predicted_classes == labels).sum()
        accuracy = correct_predictions / labels.size(0)
        current_acc = accuracy.item()
        
        loss.backward()
        optimizer.step()
        
        # CHECKPOINT LOGIC: Only save if this is the best model so far
        if current_acc > best_acc:
            best_acc = current_acc
            torch.save(model.state_dict(), config['paths']['saved_weights'])
            save_msg = "💾 Saved!"
        else:
            save_msg = ""
            
        print(f"   Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f} | Acc: {current_acc*100:.2f}% {save_msg}")

    duration = time.time() - start_time
    print(f"\n✅ Training Complete.")
    print(f"🏆 Best Accuracy Achieved: {best_acc*100:.2f}%")
    print(f"📂 Best Model saved to: {config['paths']['saved_weights']}")

if __name__ == "__main__":
    train_model()