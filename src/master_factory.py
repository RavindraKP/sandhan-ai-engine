import pandas as pd
import numpy as np
import torch
import os
import re
import yaml
import pickle

try:
    with open("deployment_config.yaml", "r") as f:
        config = yaml.safe_load(f)
except FileNotFoundError:
    print("❌ Error: deployment_config.yaml not found.")
    exit()

def clean_html(text):
    if pd.isna(text): return ""
    clean = re.sub(r'<[^>]+>', '', str(text))
    return re.sub(r'\s+', ' ', clean).strip()

def build_factory():
    print("🏭 1. Building Master Question Bank (Fixing Columns)...")
    
    # --- LOAD RAW DATA ---
    qs_df = pd.read_csv(config['paths']['raw_questions'])
    
    # *** FIX 1: Drop 'difficulty' to avoid merge conflicts ***
    if 'difficulty' in qs_df.columns:
        qs_df.drop(columns=['difficulty'], inplace=True)
        
    # *** FIX 2: Drop existing 'question_text' to prefer 'only_question' ***
    if 'question_text' in qs_df.columns:
        print("   - Removing incomplete 'question_text' column from raw data...")
        qs_df.drop(columns=['question_text'], inplace=True)

    # --- MERGE INTERACTIONS ---
    interaction_path = config['paths']['interactions']
    print(f"   - Loading interactions from {interaction_path}...")
    
    try:
        int_df = pd.read_csv(
            interaction_path, 
            usecols=['qid', 'answer', 'student_answer', 'member_id'],
            dtype={'qid': str, 'member_id': str}
        )
        qs_df['qid'] = qs_df['qid'].astype(str)
        
        # Calc Difficulty
        int_df['is_correct'] = (int_df['answer'] == int_df['student_answer']).astype(int)
        stats = int_df.groupby('qid')['is_correct'].mean().reset_index()
        stats.rename(columns={'is_correct': 'accuracy'}, inplace=True)
        stats['difficulty'] = 1.0 - stats['accuracy']
        
    except Exception as e:
        print(f"⚠️ Warning: {e}. Using default difficulty.")
        stats = pd.DataFrame({'qid': qs_df['qid'], 'difficulty': 0.5})
        int_df = pd.DataFrame()

    # --- MERGE TAXONOMY ---
    tax_df = pd.read_csv(config['paths']['taxonomy'])
    qs_df['tid'] = pd.to_numeric(qs_df['tid'], errors='coerce').fillna(0).astype(int)
    tax_df['topic_id'] = pd.to_numeric(tax_df['topic_id'], errors='coerce').fillna(0).astype(int)
    
    merged = pd.merge(qs_df, tax_df, left_on='tid', right_on='topic_id', how='left')
    final_df = pd.merge(merged, stats, on='qid', how='left')
    final_df['difficulty'] = final_df['difficulty'].fillna(0.5)
    
    # --- FINAL CLEANUP ---
    print("   - Sanitizing HTML text...")
    for col in ['only_question', 'option_a', 'option_b', 'option_c', 'option_d', 'explanation']:
        if col in final_df.columns:
            final_df[col] = final_df[col].apply(clean_html)
            
    # *** THE CRITICAL RENAME ***
    # Now safe because we dropped the old one earlier
    final_df.rename(columns={'only_question': 'question_text'}, inplace=True)
    
    # Save
    os.makedirs(config['paths']['processed_dir'], exist_ok=True)
    final_df.to_csv(config['paths']['master_bank'], index=False)
    print(f"   ✅ CSV Saved: {len(final_df)} unique questions.")

    # --- REBUILD GRAPH (Standard) ---
    # (Keeping this part identical to ensure tensors match CSV)
    if not int_df.empty:
        valid_qids = set(final_df['qid'].unique())
        valid_int = int_df[int_df['qid'].isin(valid_qids)].copy()
        
        user_ids = valid_int['member_id'].unique()
        q_ids = valid_int['qid'].unique()
        
        user_map = {uid: i for i, uid in enumerate(user_ids)}
        q_map = {qid: i for i, qid in enumerate(q_ids)}
        
        u_indices = valid_int['member_id'].map(user_map).values
        q_indices = valid_int['qid'].map(q_map).values
        
        torch.save({
            'edge_index': torch.tensor([u_indices, q_indices], dtype=torch.long),
            'labels': torch.tensor(valid_int['is_correct'].values, dtype=torch.float),
            'num_users': len(user_map),
            'num_questions': len(q_map)
        }, config['paths']['graph_tensors'])
        
        with open(config['paths']['mappings'], 'wb') as f:
            pickle.dump({'user_map': user_map, 'question_map': q_map}, f)
        print("   ✅ Graph Tensors Updated.")

if __name__ == "__main__":
    build_factory()