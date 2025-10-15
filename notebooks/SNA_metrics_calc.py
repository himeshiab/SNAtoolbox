# ... your existing imports and setup ...
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os, re

# --- Load all quarterly files ...
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")
csv_files = [f for f in os.listdir(data_dir) if re.match(r"edge_list_\d{4}Q[1-4]\.csv", f)]
csv_files.sort()

results = []
node_rows = []   # <-- NEW: collect per-node metrics across all periods

for file_name in csv_files:
    file_path = os.path.join(data_dir, file_name)
    m = re.search(r"edge_list_(\d{4})Q([1-4])\.csv", file_name)
    year, q = int(m.group(1)), int(m.group(2))
    period_label = f"{year} Q{q}"

    df = pd.read_csv(file_path, usecols=["sender","receiver","weight"])
    df = df.groupby(["sender","receiver"], as_index=False)["weight"].sum()

    edge_events = int(df["weight"].sum())
    unique_edges = int(len(df))

    # --- build weighted undirected graph ---
    G = nx.Graph()
    for _, row in df.iterrows():
        w = float(row["weight"])
        G.add_edge(row["sender"], row["receiver"], weight=w, distance=(1.0 / w))

    n = G.number_of_nodes()

    # --- org-level metrics (kept as-is) ---
    density_unique = nx.density(G)
    density_events = (2 * edge_events) / (n * (n - 1)) if n > 1 else 0.0
    avg_clustering = nx.average_clustering(G, weight="weight")

    deg_w = dict(G.degree(weight="weight"))  # sum of weights per node
    denom = 2 * edge_events if edge_events > 0 else 1
    degree_centrality_w = {u: dw / denom for u, dw in deg_w.items()}

    betweenness = nx.betweenness_centrality(G, normalized=True, weight="distance")
    try:
        eigen = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        eigen = {u: 0.0 for u in G.nodes()}

    results.append({
        "period": period_label,
        "nodes": n,
        "edges": edge_events,
        "unique_edges": unique_edges,
        "density_unique": density_unique,
        "density_events": density_events,
        "avg_clustering": avg_clustering,
        "max_degree": max(degree_centrality_w.values()) if degree_centrality_w else 0.0,
        "max_betweenness": max(betweenness.values()) if betweenness else 0.0,
    })

    # --- NEW: node-level rows for this period ---
    clust_node = nx.clustering(G, weight="weight")
    for u in G.nodes():
        node_rows.append({
            "period": period_label,
            "node_id": str(u).strip().lower(),
            # match your Insights expectations:
            "degree": float(deg_w.get(u, 0.0)),                # weighted degree (sum of weights)
            "betweenness": float(betweenness.get(u, 0.0)),     # normalized betweenness
            "eigenvector": float(eigen.get(u, 0.0)),           # eigenvector centrality
            "clustering": float(clust_node.get(u, 0.0)),       # local weighted clustering
            # optional placeholders for compatibility
            "in_degree": 0.0,
            "out_degree": 0.0,
            "msgs_sent": 0,
            "msgs_recv": 0,
            "community_id": -1
        })

# --- Save org-level table (existing) ---
metrics_df = pd.DataFrame(results).sort_values("period")
#out_dir = os.path.join(script_dir, "artifacts")
#os.makedirs(out_dir, exist_ok=True)
output_path = os.path.join(script_dir, "output_metrics.csv")
metrics_df.to_csv(output_path, index=False)
print(f"\n✅ Metrics table saved to: {output_path}")

# --- NEW: Save combined node-level table (for Insights) ---
node_df = pd.DataFrame(node_rows)
node_out = os.path.join(script_dir, "node_metrics.csv")
node_df.to_csv(node_out, index=False)
print(f"✅ Node metrics saved to: {node_out} ({len(node_df)} rows, {node_df['node_id'].nunique()} nodes across {node_df['period'].nunique()} periods)")
