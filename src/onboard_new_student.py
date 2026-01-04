import torch
from gnn_engine import engine

def get_user_vector(history):
    """
    Calculates the 'Virtual Node' for a new student.
    Logic: Average of the embeddings of questions answered CORRECTLY.
    """
    # 1. Safety Check: Is the engine ready?
    if engine.q_embeddings is None: 
        return torch.zeros(1, 128) # Default neutral vector
    
    # 2. Extract correct answers
    correct_qids = [x['qid'] for x in history if x['correct']]
    
    # 3. If no correct answers yet, return neutral vector
    if not correct_qids: 
        return torch.zeros(1, 128)
    
    # 4. Get Indices for these questions
    indices = []
    for q in correct_qids:
        if q in engine.mappings['question_map']:
            indices.append(engine.mappings['question_map'][q])
            
    if not indices:
        return torch.zeros(1, 128)
    
    # 5. Compute Centroid (The Mathematical Average)
    # This places the user in the "center" of their knowledge
    relevant_vectors = engine.q_embeddings[indices]
    user_vector = relevant_vectors.mean(dim=0).unsqueeze(0)
    
    return user_vector