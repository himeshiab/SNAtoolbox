# SNA_metrics_calc.py
import os, re
import pandas as pd
import networkx as nx

# -----------------------------
# Setup & file discovery
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")
csv_files = [f for f in os.listdir(data_dir) if re.match(r"edge_list_\d{4}Q[1-4]\.csv", f)]
csv_files.sort()

def period_label_from_filename(fn: str) -> str:
    m = re.search(r"edge_list_(\d{4})Q([1-4])\.csv", fn)
    y, q = int(m.group(1)), int(m.group(2))
    return f"{y} Q{q}"

def period_sort_key_series(s: pd.Series) -> pd.Series:
    # returns tuples (year, quarter) for proper sorting of "YYYY Q#"
    m = s.str.extract(r'(\d{4})\s+Q([1-4])')
    m = m.astype(int)
    return m.apply(lambda r: (r[0], r[1]), axis=1)

# -----------------------------
# Helpers
# -----------------------------
def _safe_eigenvector(Gu: nx.Graph) -> dict:
    if Gu.number_of_nodes() == 0 or Gu.number_of_edges() == 0:
        return {n: 0.0 for n in Gu.nodes()}
    try:
        return nx.eigenvector_centrality(Gu, weight="weight", max_iter=1000, tol=1e-6)
    except Exception:
        return {n: 0.0 for n in Gu.nodes()}

def _louvain_labels_or_default(Gu: nx.Graph) -> dict:
    if Gu.number_of_nodes() == 0:
        return {}
    try:
        from networkx.algorithms.community import louvain_communities
        comms = louvain_communities(Gu, weight="weight", seed=42)
        mapping = {}
        for i, c in enumerate(comms):
            for n in c:
                mapping[n] = i
        return mapping if mapping else {n: 0 for n in Gu.nodes()}
    except Exception:
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            comms = greedy_modularity_communities(Gu, weight="weight")
            mapping = {}
            for i, c in enumerate(comms):
                for n in c:
                    mapping[n] = i
            return mapping if mapping else {n: 0 for n in Gu.nodes()}
        except Exception:
            return {n: 0 for n in Gu.nodes()}

# -----------------------------
# Main loop
# -----------------------------
results = []   # org-level by period
node_rows = [] # node-level by period

for file_name in csv_files:
    file_path = os.path.join(data_dir, file_name)
    period = period_label_from_filename(file_name)

    # 1) Load edges and clean
    df = pd.read_csv(file_path, usecols=["sender", "receiver", "weight"])
    df["sender"]   = df["sender"].astype(str).str.strip().str.lower()
    df["receiver"] = df["receiver"].astype(str).str.strip().str.lower()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    # remove self-loops
    df = df[df["sender"] != df["receiver"]].copy()
    # sum duplicate pairs
    df = df.groupby(["sender", "receiver"], as_index=False)["weight"].sum()
    # drop zero-weight edges if any
    df = df[df["weight"] > 0].copy()

    edge_events = float(df["weight"].sum())
    unique_edges = int(len(df))

    # 2) Build graphs
    Gd = nx.DiGraph()
    Gd.add_weighted_edges_from(df[["sender", "receiver", "weight"]].itertuples(index=False, name=None))

    Gu = nx.Graph()
    # Attach both weight (w) and distance (1/w) to same undirected edge
    for u, v, w in df[["sender", "receiver", "weight"]].itertuples(index=False, name=None):
        Gu.add_edge(u, v, weight=w, distance=(1.0 / w if w > 0 else float("inf")))

    n = Gu.number_of_nodes()

    # 3) Org-level metrics
    density_unique = nx.density(Gu)
    density_events = (2.0 * edge_events) / (n * (n - 1)) if n > 1 else 0.0
    avg_clustering = nx.average_clustering(Gu, weight="weight") if n > 0 else 0.0

    deg_w = dict(Gu.degree(weight="weight"))            # weighted undirected degree
    denom = 2 * edge_events if edge_events > 0 else 1   # keep within [0,1]-ish
    degree_centrality_w = {u: (dw / denom) for u, dw in deg_w.items()} if deg_w else {}

    # betweenness on shortest path using "distance"
    betweenness = nx.betweenness_centrality(Gu, normalized=True, weight="distance") if unique_edges > 0 else {}

    eigen = _safe_eigenvector(Gu)
    clust_node = nx.clustering(Gu, weight="weight")
    comm_map = _louvain_labels_or_default(Gu)

    results.append({
        "period": period,
        "nodes": n,
        "edges": edge_events,
        "unique_edges": unique_edges,
        "density_unique": density_unique,
        "density_events": density_events,
        "avg_clustering": avg_clustering,
        "max_degree": max(degree_centrality_w.values()) if degree_centrality_w else 0.0,
        "max_betweenness": max(betweenness.values()) if betweenness else 0.0,
    })

    # 4) Directed tallies from SAME df
    sent = df.groupby("sender")["weight"].sum().rename("msgs_sent")
    recv = df.groupby("receiver")["weight"].sum().rename("msgs_recv")

    # 5) Directed degrees from Gd
    in_deg_w  = dict(Gd.in_degree(weight="weight"))
    out_deg_w = dict(Gd.out_degree(weight="weight"))

    # 6) Node-level rows for this period
    for u in Gu.nodes():
        node_rows.append({
            "period": period,
            "node_id": str(u).strip().lower(),
            "degree": float(deg_w.get(u, 0.0)),                 # weighted undirected degree
            "betweenness": float(betweenness.get(u, 0.0)),      # normalized
            "eigenvector": float(eigen.get(u, 0.0)),
            "clustering": float(clust_node.get(u, 0.0)),
            "in_degree": float(in_deg_w.get(u, 0.0)),           # weighted directed
            "out_degree": float(out_deg_w.get(u, 0.0)),
            "msgs_sent": int(round(float(sent.get(u, 0.0)))),   # tallies
            "msgs_recv": int(round(float(recv.get(u, 0.0)))),
            "community_id": int(comm_map.get(u, 0)),            # default to 0
        })

# -----------------------------
# Save outputs
# -----------------------------
metrics_df = pd.DataFrame(results)
if not metrics_df.empty:
    metrics_df["__p"] = period_sort_key_series(metrics_df["period"])
    metrics_df = metrics_df.sort_values(["__p"]).drop(columns="__p")
output_path = os.path.join(script_dir, "output_metrics.csv")
metrics_df.to_csv(output_path, index=False)
print(f"\n✅ Metrics table saved to: {output_path}")

node_df = pd.DataFrame(node_rows)
if not node_df.empty:
    node_df["__p"] = period_sort_key_series(node_df["period"])
    node_df = node_df.sort_values(["__p", "node_id"]).drop(columns="__p")
node_out = os.path.join(script_dir, "node_metrics.csv")
node_df.to_csv(node_out, index=False)
print(f"✅ Node metrics saved to: {node_out} ({len(node_df)} rows, {node_df['node_id'].nunique()} nodes across {node_df['period'].nunique()} periods)")
