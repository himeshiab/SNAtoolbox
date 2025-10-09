import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os, re

# --- Load all quarterly files in the same folder as this script ---
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")   # 👈 add this line
csv_files = [f for f in os.listdir(data_dir) if re.match(r"edge_list_\d{4}Q[1-4]\.csv", f)]
csv_files.sort()

results = []

for file_name in csv_files:
    file_path = os.path.join(data_dir, file_name)
    # period label like "2000 Q1"
    m = re.search(r"edge_list_(\d{4})Q([1-4])\.csv", file_name)
    year, q = int(m.group(1)), int(m.group(2))
    period_label = f"{year} Q{q}"

    # --- read sender/receiver/weight (weight = email count in the quarter) ---
    df = pd.read_csv(file_path, usecols=['sender', 'receiver', 'weight'])

    # if duplicates exist, sum them (safe even if already aggregated)
    df = df.groupby(['sender', 'receiver'], as_index=False)['weight'].sum()

    # totals
    edge_events = int(df['weight'].sum())      # <-- total emails (what you expect as "edges")
    unique_edges = int(len(df))                # unique sender-receiver pairs

    # --- build weighted graph ---
    G = nx.Graph()
    for _, row in df.iterrows():
        w = float(row['weight'])
        # store both "weight" (strength) and "distance" (for shortest paths)
        G.add_edge(row['sender'], row['receiver'], weight=w, distance=(1.0 / w))

    n = G.number_of_nodes()

    # --- metrics ---
    # density (unique) = 2m / n(n-1); event-density counts email events instead of unique ties
    density_unique = nx.density(G)
    density_events = (2 * edge_events) / (n * (n - 1)) if n > 1 else 0.0

    # weighted clustering (uses tie strength)
    avg_clustering = nx.average_clustering(G, weight='weight')

    # weighted degree centrality (normalize by total event volume 2*edge_events)
    deg_w = dict(G.degree(weight='weight'))
    denom = 2 * edge_events if edge_events > 0 else 1
    degree_centrality_w = {u: dw / denom for u, dw in deg_w.items()}

    # betweenness: if weights are strengths, pass "distance" (1/weight) so stronger ties are shorter
    betweenness = nx.betweenness_centrality(G, normalized=True, weight='distance')

    results.append({
        "period": period_label,
        "nodes": n,
        "edges": edge_events,                 # <-- now equals sum of weights (e.g., 9 for your Q1 example)
        "unique_edges": unique_edges,         # (optional) keep for reference
        "density_unique": density_unique,     # classic density on unique ties
        "density_events": density_events,     # event-based density using email counts
        "avg_clustering": avg_clustering,
        "max_degree": max(degree_centrality_w.values()) if degree_centrality_w else 0.0,
        "max_betweenness": max(betweenness.values()) if betweenness else 0.0,
    })

# --- table & plot ---
metrics_df = pd.DataFrame(results).sort_values(
    by=['period'], key=lambda s: s.str.extract(r'(\d{4}) Q([1-4])').astype(int).apply(tuple, axis=1)
)

pd.set_option("display.max_rows", None)
print(metrics_df)

# --- Export metrics to CSV ---
output_path = os.path.join(script_dir, "output_metrics.csv")
metrics_df.to_csv(output_path, index=False)
print(f"\n✅ Metrics table saved to: {output_path}")


plt.figure(figsize=(12,6))
plt.plot(metrics_df['period'], metrics_df['density_events'], marker='o', label="Density (events)")
plt.plot(metrics_df['period'], metrics_df['avg_clustering'], marker='s', label="Clustering (weighted)")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.xlabel("Period (Quarter)")
plt.ylabel("Metric Value")
plt.title("Quarterly Network Metrics (weights = email counts)")
plt.tight_layout()
plt.show()
