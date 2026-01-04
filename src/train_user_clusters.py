import torch
import pandas as pd
import pickle
import yaml
from sklearn.cluster import KMeans

with open("deployment_config.yaml", "r") as f:
    config = yaml.safe_load(f)

def train_clusters():
    print("🧩 Training User Clusters...")
    try:
        data = torch.load(config['paths']['graph_tensors'])
        
        # Extract features from graph
        u_idx = data['edge_index'][0].numpy()
        labels = data['labels'].numpy()
        
        df = pd.DataFrame({'u': u_idx, 'correct': labels})
        stats = df.groupby('u').agg(acc=('correct', 'mean'), vol=('correct', 'count'))
        
        kmeans = KMeans(n_clusters=4).fit(stats)
        
        with open(config['paths']['cluster_model'], 'wb') as f:
            pickle.dump(kmeans, f)
        print("✅ Clusters Created.")
    except Exception as e:
        print(f"❌ Cluster Error: {e}")

if __name__ == "__main__":
    train_clusters()