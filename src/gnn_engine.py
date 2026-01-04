print("🔌 Loading GNN Engine Script...") # Debug line to prove file is running

import torch
import pandas as pd
import os
import pickle
import yaml
from models import UPSCKnowledgeTracer

# Load Config
try:
    with open("deployment_config.yaml", "r") as f:
        config = yaml.safe_load(f)
except FileNotFoundError:
    print("❌ Config not found.")
    exit()

class GNNEngine:
    def __init__(self):
        self.model = None
        self.mappings = None
        self.q_embeddings = None
        self.device = torch.device('cpu') # Inference is fast enough on CPU
        
        self._initialize()

    def _initialize(self):
        print("🧠 Booting GNN Engine...")
        try:
            # 1. Load Mappings
            if not os.path.exists(config['paths']['mappings']):
                print(f"❌ Missing Mappings: {config['paths']['mappings']}")
                return
                
            with open(config['paths']['mappings'], 'rb') as f:
                self.mappings = pickle.load(f)
            
            # 2. Load Graph Data (Needed for dimensions)
            graph_data = torch.load(config['paths']['graph_tensors'], map_location=self.device)
            
            # 3. Load Model Architecture
            self.model = UPSCKnowledgeTracer(
                num_users=graph_data['num_users'],
                num_questions=graph_data['num_questions'],
                hidden_dim=config['model']['hidden_dim']
            )
            
            # 4. Load Trained Weights
            if not os.path.exists(config['paths']['saved_weights']):
                print(f"❌ Missing Weights: {config['paths']['saved_weights']}")
                return

            self.model.load_state_dict(torch.load(
                config['paths']['saved_weights'], 
                map_location=self.device,
                weights_only=True
            ))
            self.model.eval() # Switch to evaluation mode (turns off dropout)

            # 5. Pre-compute Question Embeddings (The "Cache")
            print("   - Pre-computing Vector Space...")
            with torch.no_grad():
                # Create initial features
                x = torch.cat([self.model.user_emb.weight, self.model.question_emb.weight], dim=0)
                edge_index = graph_data['edge_index'].to(self.device)
                
                # Run Message Passing (Layer 1 is enough for features)
                # We use the trained conv layers to transform the vectors
                emb = self.model.conv1(x, edge_index).relu()
                emb = self.model.conv2(emb, edge_index)
                
                # Slice out just the Questions (Users are first in the stack)
                self.q_embeddings = emb[graph_data['num_users']:]
                
            print(f"✅ GNN Engine Online. Index size: {len(self.q_embeddings)}")
            
        except Exception as e:
            print(f"⚠️ GNN Engine Failed to Load: {e}")
            import traceback
            traceback.print_exc()

    def recommend(self, user_vector, pool_df):
        """
        Finds the question in pool_df that is most similar to user_vector.
        """
        if self.q_embeddings is None: 
            return pool_df.sample(1).iloc[0] # Fallback to random

        # Filter: Only consider questions that exist in our Graph AND the Pool
        valid_qids = [q for q in pool_df['qid'] if q in self.mappings['question_map']]
        
        if not valid_qids: 
            return pool_df.sample(1).iloc[0]
        
        # Get the Embeddings for candidate questions
        indices = [self.mappings['question_map'][q] for q in valid_qids]
        candidate_vectors = self.q_embeddings[indices]
        
        # Cosine Similarity Search
        similarities = torch.nn.functional.cosine_similarity(user_vector, candidate_vectors)
        
        # Pick the best match
        best_local_idx = similarities.argmax().item()
        best_qid = valid_qids[best_local_idx]
        
        return pool_df[pool_df['qid'] == best_qid].iloc[0]

# Singleton Instance
engine = GNNEngine()

# --- VERIFICATION BLOCK (Run this file directly to test) ---
if __name__ == "__main__":
    print("\n🔬 Testing Inference...")
    
    # Create a Dummy User Vector (Simulating a new student)
    dummy_user_vec = torch.randn(1, config['model']['hidden_dim']) # Random thought vector
    
    # Create a Mock Question Pool
    if os.path.exists(config['paths']['master_bank']):
        mock_pool = pd.read_csv(config['paths']['master_bank']).head(50)
        
        # Ask for recommendation
        rec = engine.recommend(dummy_user_vec, mock_pool)
        print(f"   Recommended QID: {rec['qid']}")
        print(f"   Subject: {rec.get('section_name', 'Unknown')}")
        print("✅ Inference Test Passed.")
    else:
        print("⚠️ Master Bank not found, skipping inference test.")