import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os

# --- Always load CSV relative to this script's directory ---
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "messages_preprocessed_public.csv")

# --- Load dataset ---
df = pd.read_csv(csv_path, usecols=['sender', 'receiver', 'timestamp_utc'])
df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])

# Sort by time
df = df.sort_values('timestamp_utc')

# --- Parameters ---
window_size = '90D'  # 90-day sliding window

# --- Storage for results ---
results = []

# --- Group edges by time windows ---
for start_time, window_df in df.set_index('timestamp_utc').groupby(pd.Grouper(freq="QE")):
    if len(window_df) == 0:
        continue

    # Build graph for this window
    G_window = nx.from_pandas_edgelist(window_df, 'sender', 'receiver')

    # Compute metrics
    density = nx.density(G_window)
    avg_clustering = nx.average_clustering(G_window)
    degree_centrality = nx.degree_centrality(G_window)
    betweenness = nx.betweenness_centrality(G_window, normalized=True)

    results.append({
        "period": start_time,
        "nodes": G_window.number_of_nodes(),
        "edges": G_window.number_of_edges(),
        "density": density,
        "avg_clustering": avg_clustering,
        "max_degree": max(degree_centrality.values()) if degree_centrality else 0,
        "max_betweenness": max(betweenness.values()) if betweenness else 0
    })

# --- Convert results to DataFrame ---
metrics_df = pd.DataFrame(results)

# --- Add custom period column (year + quartile label) ---
metrics_df['year'] = metrics_df['period'].dt.year
metrics_df['q_num'] = metrics_df['period'].dt.quarter

quartile_map = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}
metrics_df['period'] = metrics_df['year'].astype(str) + " " + metrics_df['q_num'].map(quartile_map)

# --- Clean up helper cols ---
metrics_df = metrics_df.drop(columns=['year', 'q_num'])

# --- Show all rows instead of just head() ---
pd.set_option("display.max_rows", None)
print(metrics_df)

# --- Plot density & clustering by period ---
plt.figure(figsize=(12,6))
plt.plot(metrics_df['period'], metrics_df['density'], marker='o', label="Density")
plt.plot(metrics_df['period'], metrics_df['avg_clustering'], marker='s', label="Clustering")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.xlabel("Period")
plt.ylabel("Metric Value")
plt.title("Sliding-Window Temporal Dynamics by Quarter")
plt.tight_layout()
plt.show()
