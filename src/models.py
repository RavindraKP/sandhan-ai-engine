import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

class UPSCKnowledgeTracer(torch.nn.Module):
    def __init__(self, num_users, num_questions, hidden_dim=64):
        super().__init__()
        
        # 1. Embeddings (The "Features")
        # Every user and question gets a unique vector identity
        self.user_emb = nn.Embedding(num_users, hidden_dim)
        self.question_emb = nn.Embedding(num_questions, hidden_dim)
        
        # 2. Graph Layers (The "Logic")
        # SAGEConv aggregates info from neighbors. 
        # This is what allows us to scale to future data easily.
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        
        # 3. Classifier (The "Prediction")
        # Takes (User Vector + Question Vector) -> Predicts Probability (0.0 to 1.0)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid() # Forces output to be a probability
        )

    def forward(self, edge_index, u_indices, q_indices):
        # A. Prepare Initial Features
        # We stack Users on top of Questions to create one big node list
        x = torch.cat([self.user_emb.weight, self.question_emb.weight], dim=0)
        
        # B. Message Passing (The GNN Magic)
        # Layer 1: Learn from immediate neighbors
        x = self.conv1(x, edge_index).relu()
        # Layer 2: Learn from neighbors of neighbors (Deep connections)
        x = self.conv2(x, edge_index)
        
        # C. Lookup Specific Batch
        num_users = self.user_emb.num_embeddings
        
        # Retrieve the updated "Smart" vectors
        # Note: Question indices in the stack start AFTER the last user
        batch_u = x[u_indices]
        batch_q = x[q_indices + num_users] 
        
        # D. Predict
        combined = torch.cat([batch_u, batch_q], dim=1)
        return self.classifier(combined).squeeze()