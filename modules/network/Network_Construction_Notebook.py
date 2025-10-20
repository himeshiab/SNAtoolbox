#!/usr/bin/env python
# coding: utf-8

import os
import pandas as pd
import networkx as nx
from IPython.display import display

# ======================
# CONFIGURATION
# ======================
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(script_dir, "..", ".."))   # → project/docker-testing
data_dir = os.path.join(base_dir, "output-data")                   # input + output folder

# Input
INPUT_CSV = os.path.join(data_dir, "messages_preprocessed_public.csv")

# Output directories
MONTHLY_DIR = os.path.join(data_dir, "network-monthly")
QUARTERLY_DIR = os.path.join(data_dir, "network-quarterly")

# Minimum edge weight to keep
MIN_W = 1

# Ensure output directories exist
os.makedirs(MONTHLY_DIR, exist_ok=True)
os.makedirs(QUARTERLY_DIR, exist_ok=True)

# ======================
# LOAD DATA
# ======================
df = pd.read_csv(INPUT_CSV, parse_dates=["timestamp_utc"])

# Drop timezone info if present
if pd.api.types.is_datetime64tz_dtype(df["timestamp_utc"]):
    df["timestamp_utc"] = df["timestamp_utc"].dt.tz_localize(None)

print(f"Loaded dataset: {df.shape[0]} rows, columns: {list(df.columns)}")

# ============================================================
# 1️⃣ MONTHLY NETWORK CONSTRUCTION
# ============================================================

df["month"] = df["timestamp_utc"].dt.to_period("M").astype(str)
summary_monthly = []

for m, g in df.groupby("month", sort=True):
    edges_m = (
        g.groupby(["sender", "receiver"], as_index=False)
         .agg(weight=("weight", "sum"))
    )
    edges_m = edges_m[edges_m["weight"] >= MIN_W]

    if edges_m.empty:
        continue

    Gm = nx.from_pandas_edgelist(
        edges_m, "sender", "receiver", edge_attr=["weight"], create_using=nx.DiGraph()
    )

    # File paths
    csv_path = os.path.join(MONTHLY_DIR, f"edge_list_{m}.csv")
    gml_path = os.path.join(MONTHLY_DIR, f"network_{m}.graphml")

    edges_m.to_csv(csv_path, index=False)
    nx.write_graphml(Gm, gml_path)

    summary_monthly.append({
        "month": m,
        "nodes": Gm.number_of_nodes(),
        "edges": Gm.number_of_edges(),
        "csv": csv_path,
        "graphml": gml_path
    })

# Summary table (monthly)
summary_monthly_df = pd.DataFrame(summary_monthly).sort_values("month").reset_index(drop=True)
summary_monthly_csv = os.path.join(MONTHLY_DIR, "summary_monthly.csv")
summary_monthly_df.to_csv(summary_monthly_csv, index=False)

display(summary_monthly_df)
print(f"✅ Monthly networks exported to: {MONTHLY_DIR}")


# ============================================================
# 2️⃣ QUARTERLY NETWORK CONSTRUCTION
# ============================================================

df["quarter"] = df["timestamp_utc"].dt.to_period("Q").astype(str)
summary_quarterly = []

for q, g in df.groupby("quarter", sort=True):
    edges_q = (
        g.groupby(["sender", "receiver"], as_index=False)
         .agg(weight=("weight", "sum"))
    )
    edges_q = edges_q[edges_q["weight"] >= MIN_W]

    if edges_q.empty:
        continue

    Gq = nx.from_pandas_edgelist(
        edges_q, "sender", "receiver", edge_attr=["weight"], create_using=nx.DiGraph()
    )

    # File paths
    csv_path = os.path.join(QUARTERLY_DIR, f"edge_list_{q}.csv")
    gml_path = os.path.join(QUARTERLY_DIR, f"network_{q}.graphml")

    edges_q.to_csv(csv_path, index=False)
    nx.write_graphml(Gq, gml_path)

    summary_quarterly.append({
        "quarter": q,
        "nodes": Gq.number_of_nodes(),
        "edges": Gq.number_of_edges(),
        "csv": csv_path,
        "graphml": gml_path
    })

# Summary table (quarterly)
summary_quarterly_df = pd.DataFrame(summary_quarterly).sort_values("quarter").reset_index(drop=True)
summary_quarterly_csv = os.path.join(QUARTERLY_DIR, "summary_quarterly.csv")
summary_quarterly_df.to_csv(summary_quarterly_csv, index=False)

display(summary_quarterly_df)
print(f"✅ Quarterly networks exported to: {QUARTERLY_DIR}")
