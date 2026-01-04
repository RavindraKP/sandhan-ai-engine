import pandas as pd

def generate_report(history):
    if not history:
        return "No data available."
    
    df = pd.DataFrame(history)
    
    # --- 1. HEADLINE METRICS ---
    score = df['correct'].mean() * 100
    total = len(df)
    correct_count = df['correct'].sum()
    
    # Calculate Average Difficulty Handled (if available)
    avg_diff = df['difficulty'].mean() if 'difficulty' in df.columns else 0.5
    
    report = f"""
### 📊 Performance Dashboard
**Final Score:** {score:.1f}%  
**Accuracy:** {correct_count}/{total} Questions Correct  
**Avg. Question Difficulty:** {avg_diff:.2f} (0=Easy, 1=Hard)

---
"""

    # --- 2. SUBJECT & TOPIC BREAKDOWN ---
    if 'subject' in df.columns:
        report += "### 🧠 Knowledge Profile\n"
        
        # Group by Subject
        subj_stats = df.groupby('subject').agg(
            Accuracy=('correct', 'mean'),
            Count=('correct', 'count')
        ).reset_index()
        
        # Identify Strengths & Weaknesses
        strong = subj_stats[subj_stats['Accuracy'] >= 0.7]['subject'].tolist()
        weak = subj_stats[subj_stats['Accuracy'] < 0.5]['subject'].tolist()
        
        if strong:
            report += f"**✅ Strong Areas:** {', '.join(strong)}\n"
        if weak:
            report += f"**⚠️ Needs Improvement:** {', '.join(weak)}\n"
            
        # Topic Level Detail (if available)
        if 'topic' in df.columns and df['topic'].notna().any():
            report += "\n**Topic-wise Breakdown:**\n"
            topic_stats = df.groupby(['subject', 'topic'])['correct'].mean().reset_index()
            # Sort by accuracy ascending (show weak first)
            topic_stats = topic_stats.sort_values('correct')
            
            report += "| Subject | Topic | Accuracy |\n|---|---|---|\n"
            for _, row in topic_stats.iterrows():
                sub = row['subject']
                top = row['topic'] if str(row['topic']) != 'nan' else 'General'
                acc = row['correct'] * 100
                report += f"| {sub} | {top} | {acc:.0f}% |\n"

    return report

def get_trajectory_data(history):
    """
    Returns a DataFrame for plotting the Adaptive Curve.
    X-Axis: Question Number
    Y-Axis: Question Difficulty
    Color: Correct/Incorrect
    """
    df = pd.DataFrame(history)
    df['Question No'] = range(1, len(df) + 1)
    return df[['Question No', 'difficulty', 'correct', 'subject']]