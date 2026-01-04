import pandas as pd

# Load the first file: member_section_stats_data
member_stats_df = pd.read_csv("member_section_stats_data.xlsx - member_section_stats_data.csv")

# Load the second file: sandhan_qid_details
qid_details_df = pd.read_csv("sandhan_qid_details_2025-12-02_07-58-48.xlsx - sandhan_qid_details_2025-12-02_.csv")

# Display info and head for both
print("Member Stats Data Info:")
print(member_stats_df.info())
print(member_stats_df.head())

print("\nQID Details Data Info:")
print(qid_details_df.info())
print(qid_details_df.head())

import matplotlib.pyplot as plt
import seaborn as sns

# --- ANALYSIS 1: QID IMBALANCE ---
# Group by section to see popularity
section_popularity = qid_details_df.groupby('section_name')['included_count'].sum().sort_values(ascending=False)

# Check distribution of 'included_count' (Are a few questions dominating?)
qid_inclusion_stats = qid_details_df['included_count'].describe()

# --- ANALYSIS 2: SUBJECT PREFERENCE VS ACCURACY ---
# Calculate average accuracy per section
section_stats = qid_details_df.groupby('section_name').agg({
    'included_count': 'sum',
    'attempted_count': 'sum',
    'correct_count': 'sum'
})
section_stats['accuracy'] = section_stats['correct_count'] / section_stats['attempted_count']

# --- ANALYSIS 3: STUDENT BEHAVIOR (Focus/Bias) ---
# We need to see if students are "specialists" (stick to 1-2 subjects) or "generalists".
# We'll calculate the number of unique sections a student has engaged with (where included > 0).

# Get list of 'included' columns
included_cols = [c for c in member_stats_df.columns if c.endswith('_included')]
# Create a binary matrix: 1 if student included this subject, 0 otherwise
subject_engagement = (member_stats_df[included_cols] > 0).sum(axis=1)

# Distribution of "Number of Subjects Attempted per Student"
subject_count_dist = subject_engagement.value_counts().sort_index()

# Display results
print("--- SECTION POPULARITY (Total Inclusions) ---")
print(section_popularity)
print("\n--- QID INCLUSION STATS (Skewness Check) ---")
print(qid_inclusion_stats)
print("\n--- SECTION ACCURACY VS POPULARITY ---")
print(section_stats.sort_values('included_count', ascending=False)[['included_count', 'accuracy']])
print("\n--- STUDENT BREADTH (How many subjects do they try?) ---")
print(subject_count_dist.head(10)) # Showing first 10 counts (0 to 9 subjects)

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- PART 1: ENRICH QID METADATA ---
# Calculate Accuracy (Difficulty Proxy)
# We add a small epsilon to avoid division by zero
qid_details_df['accuracy'] = qid_details_df['correct_count'] / (qid_details_df['attempted_count'] + 1e-6)

# Calculate Skip Rate (Ambiguity Proxy)
# Skip Rate = 1 - (Attempts / Inclusions)
qid_details_df['skip_rate'] = 1 - (qid_details_df['attempted_count'] / (qid_details_df['included_count'] + 1e-6))
# Clean up edge cases where attempted > included (data noise) or included=0
qid_details_df['skip_rate'] = qid_details_df['skip_rate'].clip(0, 1)

# --- PART 2: CLUSTER STUDENTS (THE "PERSONAS") ---
# We want to cluster based on:
# 1. Breadth (Unique subjects attempted)
# 2. Volume (Total attempts)
# 3. Performance (Average accuracy across subjects)

# Helper to calculate user breadth
included_cols = [c for c in member_stats_df.columns if c.endswith('_included')]
attempted_cols = [c for c in member_stats_df.columns if c.endswith('_attempted')]
correct_cols = [c for c in member_stats_df.columns if c.endswith('_correct')]

# Feature 1: Breadth
member_stats_df['breadth'] = (member_stats_df[included_cols] > 0).sum(axis=1)

# Feature 2: Volume
member_stats_df['total_attempts'] = member_stats_df[attempted_cols].sum(axis=1)

# Feature 3: Avg Accuracy (Weighted by attempts per subject)
total_correct = member_stats_df[correct_cols].sum(axis=1)
member_stats_df['avg_accuracy'] = total_correct / (member_stats_df['total_attempts'] + 1e-6)

# Prepare for Clustering
features = member_stats_df[['breadth', 'total_attempts', 'avg_accuracy']].fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# KMeans (Let's try 3 clusters: "Casual/New", "Specialists", "Power Users")
kmeans = KMeans(n_clusters=3, random_state=42)
member_stats_df['cluster'] = kmeans.fit_predict(X_scaled)

# Analyze Clusters
cluster_summary = member_stats_df.groupby('cluster')[['breadth', 'total_attempts', 'avg_accuracy']].mean()
cluster_counts = member_stats_df['cluster'].value_counts()

print("--- CLUSTER ANALYSIS (User Personas) ---")
print(cluster_summary)
print("\nCluster Sizes:")
print(cluster_counts)

# Preview the enriched QID data
print("\n--- ENRICHED QUESTION DATA (First 5 rows) ---")
print(qid_details_df[['qid', 'section_name', 'accuracy', 'skip_rate']].head())