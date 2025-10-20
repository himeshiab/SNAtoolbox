#!/usr/bin/env python
# coding: utf-8

# # Preprocessing Module

# ### A. Preprocessing Module

# In[1]:


# === A1: Preprocessing config (updated for unified folder structure) ===
import os

# Locate script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Base project directory (go up two levels)
base_dir   = os.path.abspath(os.path.join(script_dir, "..", ".."))

# Define standard I/O and log directories
input_dir  = os.path.join(base_dir, "input-data")
output_dir = os.path.join(base_dir, "output-data")
log_dir    = os.path.join(base_dir, "logs")

# Ensure logs directory exists
os.makedirs(log_dir, exist_ok=True)

# Define full file paths
INPUT_PATH  = os.path.join(input_dir, "messages-20250927T032800.csv")
OUTPUT_PREP = os.path.join(output_dir, "messages_preprocessed_raw_ids.csv")
OUTPUT_NLP  = os.path.join(output_dir, "messages_nlp_corpus.csv")
PREP_LOG    = os.path.join(log_dir, "preprocess_log.json")

# Timezone handling
LOCAL_TZ = "Australia/Melbourne"

# Thread adjacency options
THREAD_ADJ_ENABLE   = True
THREAD_ADJ_MAX_DAYS = 14


# In[2]:


# === A2: Imports & helpers for preprocessing only ===
import os, re, json
from typing import List
import numpy as np
import pandas as pd
from IPython.display import display

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

def extract_emails(raw) -> List[str]:
    """Extract all emails from any string; lowercase; de-duplicate while preserving order."""
    if pd.isna(raw):
        return []
    s = str(raw).replace(";", ",").replace("|", ",").replace("\t", ",")
    s = s.replace("<", "").replace(">", "")
    emails = EMAIL_REGEX.findall(s)
    emails = [e.strip().lower() for e in emails if e.strip()]
    return list(dict.fromkeys(emails))

def guess_col(df: pd.DataFrame, candidates: List[str]) -> str:
    """Return the first existing column name from candidates (case-insensitive)."""
    lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lookup:
            return lookup[cand.lower()]
    return ""

def coalesce_cols(df: pd.DataFrame, name: str, candidates: List[str]) -> pd.Series:
    """
    Build a target series from the first non-null value across candidate columns (in order).
    Key: initialise with dtype=object to avoid FutureWarning when mixing types.
    """
    out = pd.Series(pd.NA, index=df.index, dtype="object", name=name)
    for cand in candidates:
        col = guess_col(df, [cand])
        if col:
            mask = out.isna()
            out.loc[mask] = df.loc[mask, col].astype("object")
    return out

def normalize_channel(df: pd.DataFrame) -> pd.Series:
    """Return normalised channel/source; default to 'email' if missing."""
    ch = guess_col(df, ["channel","source","platform"])
    if ch:
        return df[ch].astype(str).str.strip().str.lower().replace("", "email")
    return pd.Series(["email"] * len(df), index=df.index, name="channel")

def normalize_sender_like(s: str) -> str:
    """If an email is present, return the first email; otherwise normalised string."""
    em = extract_emails(s)
    return (em[0] if em else str(s).strip().lower())

# --- HTML → plain text + safe boolean (for NLP corpus) ---
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style).*?>.*?(</\1>)")

def html_to_text(s: str) -> str:
    """Lightweight HTML-to-text for email bodies."""
    if pd.isna(s):
        return None
    t = str(s)
    # normalise common line breaks
    t = t.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    # drop script/style blocks
    t = _SCRIPT_STYLE_RE.sub(" ", t)
    # drop all tags
    t = _HTML_TAG_RE.sub(" ", t)
    # basic entities
    t = t.replace("&nbsp;", " ").replace("&amp;", "&")
    # whitespace normalise
    t = re.sub(r"\s+", " ", t).strip()
    return t if t else None

def to_bool_safe(x):
    """ Normalise truthy/falsey strings to True/False/NA."""
    if pd.isna(x):
        return pd.NA
    xs = str(x).strip().lower()
    if xs in {"1","true","yes","y","t"}: return True
    if xs in {"0","false","no","n","f"}: return False
    return pd.NA


def format_preview(df: pd.DataFrame, columns=None, max_rows: int = 10, max_chars: int = 60) -> str:
    """Return a compact ASCII table preview limited by rows/characters."""
    if df is None or df.empty:
        return "(no rows)"
    subset = df
    if columns:
        keep = [c for c in columns if c in subset.columns]
        if keep:
            subset = subset[keep]
    subset = subset.head(max_rows).copy()

    def _shorten(val):
        if pd.isna(val):
            return ""
        text = re.sub(r"\s+", " ", str(val)).strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3] + "..."

    for col in subset.columns:
        if subset[col].dtype == "object":
            subset[col] = subset[col].apply(_shorten)
    return subset.to_string(index=False)


# In[3]:


# === A3: Universal timestamp detection + column mapping ===
import re
import numpy as np
import pandas as pd

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Input not found: {INPUT_PATH}")

df_raw = pd.read_csv(INPUT_PATH, low_memory=False)
print("Raw shape:", df_raw.shape)

# ---------- Timestamp parsing utilities ----------
def detect_epoch(series: pd.Series) -> pd.Series:
    """Parse 'numeric-looking' series as epoch seconds/milliseconds to UTC."""
    s = series.astype("object")
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() < 0.2:
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    is_ms = num.dropna().median() > 1_000_000_000_000  # >1e12 → milliseconds
    unit = "ms" if is_ms else "s"
    return pd.to_datetime(num, unit=unit, errors="coerce", utc=True)

def parse_text_dt(series: pd.Series) -> pd.Series:
    """Parse textual datetimes; if tz-naive, localize to LOCAL_TZ then convert to UTC."""
    s = series.astype("object")
    dt = pd.to_datetime(s, errors="coerce", utc=False, format="mixed")
    try:
        if getattr(dt.dt, "tz", None) is None:
            dt = dt.dt.tz_localize(LOCAL_TZ, nonexistent="shift_forward", ambiguous="NaT").dt.tz_convert("UTC")
        else:
            dt = dt.dt.tz_convert("UTC")
    except Exception:
        dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    return dt

def parse_any(series: pd.Series) -> pd.Series:
    """Try textual parsing first; if low hit-rate, try epoch; return the better one."""
    dt_text = parse_text_dt(series)
    if dt_text.notna().mean() >= 0.2:
        return dt_text
    dt_epoch = detect_epoch(series)
    return dt_epoch if dt_epoch.notna().mean() > dt_text.notna().mean() else dt_text

def is_plausible_years(dt: pd.Series, min_year=1990, max_year=2035, min_ratio=0.5) -> bool:
    """Ensure most years fall in a plausible range."""
    if dt is None or dt.notna().sum() == 0:
        return False
    years = dt.dt.year.dropna()
    if years.empty:
        return False
    return (years.between(min_year, max_year).mean() >= min_ratio)

# ---------- 1) Scan all columns to find a 'credible' timestamp column ----------
PREFER_NAME_TOKENS = ("date","time","sent","created","received","utc")
EXCLUDE_NAME_TOKENS = ("count","num","id","index","weight","size","length")

scores = []
for col in df_raw.columns:
    parsed = parse_any(df_raw[col])
    score = parsed.notna().mean()
    scores.append((col, score, parsed))
    if score > 0:
        print(f"[TS-SCAN] {col}: parsed_ratio={score:.3f}")

prefer_candidates, other_candidates = [], []
for col, score, parsed in scores:
    name_l = str(col).lower()
    if any(tok in name_l for tok in EXCLUDE_NAME_TOKENS):
        continue  # exclude cc_count/bcc_count/id/etc
    if any(tok in name_l for tok in PREFER_NAME_TOKENS):
        if is_plausible_years(parsed):
            prefer_candidates.append((col, score, parsed))
    else:
        if score >= 0.9 and is_plausible_years(parsed, min_ratio=0.8):
            other_candidates.append((col, score, parsed))

# hard-override: prefer 'date_utc' if present and plausible
hard = [(c,s,p) for (c,s,p) in prefer_candidates if str(c).lower() == "date_utc"]
if hard:
    best_col, best_score, ts_utc = max(hard, key=lambda x: x[1])
elif prefer_candidates:
    best_col, best_score, ts_utc = max(prefer_candidates, key=lambda x: x[1])
elif other_candidates:
    best_col, best_score, ts_utc = max(other_candidates, key=lambda x: x[1])
else:
    best_col, best_score, ts_utc = None, -1.0, None

# ---------- 2) Fallback: extract 10/13-digit epoch from message_id ----------
mid_col = guess_col(df_raw, ["message_id","msg_id","id","messageid"])
if (best_col is None or best_score <= 0) and mid_col:
    mid = df_raw[mid_col].astype("object")
    pat = re.compile(r'(?<!\d)(\d{13}|\d{10})(?!\d)')
    extract_num = mid.map(lambda x: pat.search(str(x)).group(0) if pat.search(str(x)) else np.nan)
    dt_mid = detect_epoch(extract_num)
    sc_mid = dt_mid.notna().mean()
    print(f"[TS-SCAN] {mid_col} (epoch-extract): parsed_ratio={sc_mid:.3f}")
    if sc_mid > 0 and is_plausible_years(dt_mid, min_ratio=0.5):
        best_col, best_score, ts_utc = f"{mid_col} (epoch-extract)", sc_mid, dt_mid

if best_col is None or ts_utc is None or ts_utc.notna().sum() == 0:
    raise ValueError("No credible timestamp column found. Please share column names to hard-map.")

print(f"[TS-USE] Timestamp column: {best_col} (hit {best_score:.3f})")

# ---------- 3) Column mapping (with common Enron headers) ----------
sender_s = coalesce_cols(df_raw, "sender", ["sender","from","from_address","from_email","author","user","sender_email","X-From"])
to_s     = coalesce_cols(df_raw, "to",     ["to","to_recipients","recipient","recipients","to_address","X-To"])
cc_s     = coalesce_cols(df_raw, "cc",     ["cc","carbon_copy","X-cc","X-Cc","X-CC"])
bcc_s    = coalesce_cols(df_raw, "bcc",    ["bcc","blind_carbon_copy","X-bcc","X-Bcc","X-BCC"])
tid_s    = coalesce_cols(df_raw, "thread_id", ["thread_id","conversation_id","thread","topic"])
mid_s    = coalesce_cols(df_raw, "message_id", ["message_id","msg_id","id","messageid"])
subj_s   = coalesce_cols(df_raw, "subject", ["subject","title","Subject"])
channel  = normalize_channel(df_raw)

# NLP extras
body_s  = coalesce_cols(df_raw, "body_raw",     ["body","text","content","Body","Text","Content","message"])
irt_s   = coalesce_cols(df_raw, "in_reply_to",  ["in_reply_to","In-Reply-To","reply_to","inReplyTo"])
ref_s   = coalesce_cols(df_raw, "references",   ["references","References"])
hat_s   = coalesce_cols(df_raw, "has_attachment", ["has_attachment","HasAttachment","hasAttachments","attachments","attachment_flag"])

# ---------- 4) Basic normalisation ----------
sender_s = sender_s.astype("object").map(normalize_sender_like)
to_s     = to_s.astype("object")
cc_s     = cc_s.astype("object")
bcc_s    = bcc_s.astype("object")
tid_s    = tid_s.astype("object").replace({"nan": np.nan})
mid_s    = mid_s.astype("object").replace({"nan": np.nan})
subj_s   = subj_s.astype("object").replace({"nan": np.nan})

# NLP fields
body_raw     = body_s.astype("object")
body_text    = body_raw.map(html_to_text)
in_reply_to  = irt_s.astype("object").replace({"nan": np.nan}).infer_objects(copy=False)
references   = ref_s.astype("object").replace({"nan": np.nan}).infer_objects(copy=False)
has_attachment = hat_s.map(to_bool_safe)

# Recipient lists + counts
to_list_preview  = to_s.map(extract_emails)
cc_list_preview  = cc_s.map(extract_emails)
bcc_list_preview = bcc_s.map(extract_emails)
to_count  = to_list_preview.map(lambda x: len(x) if isinstance(x, list) else 0)
cc_count  = cc_list_preview.map(lambda x: len(x) if isinstance(x, list) else 0)
bcc_count = bcc_list_preview.map(lambda x: len(x) if isinstance(x, list) else 0)

# Body length / token estimate
body_char_len  = body_text.map(lambda x: len(x) if isinstance(x, str) else 0)
body_token_est = body_text.map(lambda x: len(x.split()) if isinstance(x, str) else 0)

# Keep records with valid sender & timestamp
mask_sender = sender_s.notna() & sender_s.astype(str).str.len().gt(0) & (sender_s.astype(str).str.lower() != "nan")
mask_ok = mask_sender & ts_utc.notna()

core = pd.DataFrame({
    "message_id": mid_s,
    "thread_id": tid_s,
    "sender": sender_s,
    "to": to_s,
    "cc": cc_s,
    "bcc": bcc_s,
    "timestamp_utc": ts_utc,        # UTC datetime
    "subject": subj_s,
    "channel": channel,

    # NLP essentials
    "body_raw": body_raw,
    "body_text": body_text,
    "in_reply_to": in_reply_to,
    "references": references,
    "has_attachment": has_attachment,

    # stats (optional but useful)
    "to_count": to_count,
    "cc_count": cc_count,
    "bcc_count": bcc_count,
    "body_char_len": body_char_len,
    "body_token_est": body_token_est
})[mask_ok].copy()

print("-> After critical filter:", core.shape)
core_preview_cols = [
    "message_id","timestamp_utc","sender","subject",
    "to_count","cc_count","bcc_count","body_char_len"
]
core_preview_cols = [c for c in core_preview_cols if c in core.columns]
print("Core dataset preview (first 5 rows):")
print(core.head(5)[core_preview_cols].to_string(index=False))


# In[4]:


# === A4: recipients from columns/body headers + reply + on_wrote + subject_adjacent + thread_adjacent ===
import re
from collections import defaultdict
from datetime import timedelta

def split_header_zones(body: str, max_lines=120):
    """
    Extract potential header zones from body:
    (1) Top-of-body header lines until the first blank line;
    (2) Header blocks after 'Original Message'/'Forwarded' markers.
    """
    zones = []
    if pd.isna(body):
        return zones
    lines = str(body).splitlines()

    # Top header
    top = []
    for ln in lines[:max_lines]:
        if ln.strip() == "":
            break
        top.append(ln)
    if top:
        zones.append(top)

    # Forward/original markers
    markers = []
    pat_marker = re.compile(r'(?i)^(?:[-\s]*original message[-\s]*|[-\s]*forwarded[-\s]*|-----\s*forwarded\s*by)')
    for i, ln in enumerate(lines[:min(len(lines), 2000)]):
        if pat_marker.search(ln):
            markers.append(i)

    for idx in markers:
        block = []
        for ln in lines[idx+1: idx+1+max_lines]:
            if ln.strip() == "":
                break
            block.append(ln)
        if block:
            zones.append(block)

    return zones

def parse_headers(lines):
    """Parse RFC-like header lines with folded lines; return dict(key -> merged string)."""
    headers = defaultdict(list)
    cur_key, cur_val = None, []

    for ln in lines:
        if not ln.strip():
            break
        m = re.match(r'^\s*([A-Za-z][A-Za-z\-]*)\s*:\s*(.*)$', ln)
        if m:
            if cur_key is not None:
                headers[cur_key].append(' '.join(cur_val).strip())
            cur_key = m.group(1).lower()
            cur_val = [m.group(2).strip()]
        else:
            if cur_key is not None and re.match(r'^\s', ln):  # folded line
                cur_val.append(ln.strip())
    if cur_key is not None:
        headers[cur_key].append(' '.join(cur_val).strip())

    return {k: '; '.join(v) for k, v in headers.items()}

def parse_recipients_from_body(body: str):
    """Parse to/cc/bcc/from (including X- prefixed) from header-like zones in body."""
    to_all, cc_all, bcc_all, from_all = [], [], [], []
    for zone in split_header_zones(body):
        hdr = parse_headers(zone)
        for key in ["to", "x-to"]:
            if key in hdr: to_all  += extract_emails(hdr[key])
        for key in ["cc", "x-cc"]:
            if key in hdr: cc_all  += extract_emails(hdr[key])
        for key in ["bcc", "x-bcc"]:
            if key in hdr: bcc_all += extract_emails(hdr[key])
        for key in ["from", "x-from"]:
            if key in hdr: from_all += extract_emails(hdr[key])
    def dedup(seq): return list(dict.fromkeys([x for x in seq if x]))
    return dedup(to_all), dedup(cc_all), dedup(bcc_all), dedup(from_all)

# Build edges
records = []
edge_keys = set()  # prevent duplicates: (msg_id, sender, receiver, type)
counts = {"direct_to_cc_bcc":0, "body_hdr_added":0, "reply_edges":0, "reply_on_wrote":0, "subject_adjacent":0, "thread_adjacent":0}

core["to_list"]  = core["to"].map(extract_emails)
core["cc_list"]  = core["cc"].map(extract_emails)
core["bcc_list"] = core["bcc"].map(extract_emails)

def add_edge(row, dst, rtype):
    """Append an edge if not duplicated; return True if added."""
    key = (str(row["message_id"]), row["sender"], dst, rtype)
    if dst and key not in edge_keys:
        edge_keys.add(key)
        records.append({
            "message_id": row["message_id"],
            "thread_id": row["thread_id"],
            "sender": row["sender"],
            "receiver": dst,
            "recipient_type": rtype,
            "timestamp_utc": row["timestamp_utc"],
            "subject": row["subject"],
            "channel": row["channel"],
            "weight": 1
        })
        return True
    return False

# 1) Use To/CC/BCC columns
for _, row in core.iterrows():
    added = False
    for r in (row["to_list"] or []):  added |= add_edge(row, r, "to")
    for r in (row["cc_list"] or []):  added |= add_edge(row, r, "cc")
    for r in (row["bcc_list"] or []): added |= add_edge(row, r, "bcc")
    if added:
        counts["direct_to_cc_bcc"] += 1

# 2) For messages without any recipients, parse header-like blocks in body
msgs_with_edges = {e["message_id"] for e in records}
for _, row in core.iterrows():
    if str(row["message_id"]) in msgs_with_edges:
        continue
    to_l, cc_l, bcc_l, from_l = parse_recipients_from_body(row.get("body_raw", None))
    added = False
    for r in to_l:  added |= add_edge(row, r, "to(hdr)")
    for r in cc_l:  added |= add_edge(row, r, "cc(hdr)")
    for r in bcc_l: added |= add_edge(row, r, "bcc(hdr)")
    # If still none, but 'From' of quoted block exists, treat it as a reply target
    if (not added) and from_l:
        if from_l[0] != row["sender"]:
            added |= add_edge(row, from_l[0], "reply(from_hdr)")
    if added:
        counts["body_hdr_added"] += 1

# 3) Reply edges via in_reply_to / references
mid2sender = {str(r["message_id"]): r["sender"] for _, r in core.iterrows()}
def match_ref_to_existing(ref_field):
    """Return a message_id found in in_reply_to/references that exists in the corpus."""
    if pd.isna(ref_field): return None
    txt = str(ref_field)
    ids = re.findall(r"<[^>]+>", txt)
    candidates = ids if ids else [txt]
    for mid in reversed(candidates):  # try nearest first
        if mid in mid2sender:
            return mid
    return None

msgs_with_edges = {e["message_id"] for e in records}
for _, row in core.iterrows():
    if str(row["message_id"]) in msgs_with_edges:
        continue
    ref_mid = match_ref_to_existing(row.get("in_reply_to", None))
    if ref_mid is None:
        ref_mid = match_ref_to_existing(row.get("references", None))
    if ref_mid:
        dst = mid2sender.get(ref_mid, None)
        if dst and dst != row["sender"]:
            if add_edge(row, dst, "reply"):
                counts["reply_edges"] += 1

# 4) "On ... wrote:" pattern
pat_on_wrote = re.compile(r'(?im)^\s*on .*?<?([A-Za-z0-9._%+\-\'"]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})>?.{0,40}?wrote\s*:', re.DOTALL)
msgs_with_edges = {e["message_id"] for e in records}
for _, row in core.iterrows():
    if str(row["message_id"]) in msgs_with_edges:
        continue
    body = row.get("body_raw", None)
    if pd.isna(body):
        continue
    m = pat_on_wrote.search(str(body))
    if m:
        dst = m.group(1).strip().lower()
        if dst and dst != row["sender"]:
            if add_edge(row, dst, "reply(on_wrote)"):
                counts["reply_on_wrote"] += 1

# 5) Subject-normalised adjacency (conversation chain by subject)
SUBJECT_PREFIX_RE = re.compile(r'(?i)^\s*(re|fw|fwd)\s*[:：]\s*')
def normalize_subject(s):
    if pd.isna(s): return ""
    t = str(s)
    for _ in range(5):
        t2 = SUBJECT_PREFIX_RE.sub("", t).strip()
        if t2 == t: break
        t = t2
    t = re.sub(r"\s+", " ", t).lower()
    return t

core["subject_key"] = core["subject"].map(normalize_subject)
grp = core[core["subject_key"] != ""].sort_values(["subject_key","timestamp_utc"]).groupby("subject_key")
for key, g in grp:
    prev = None
    for _, row in g.iterrows():
        if prev is not None:
            cur_sender = row["sender"]; prev_sender = prev["sender"]
            if cur_sender and prev_sender and cur_sender != prev_sender:
                if add_edge(row, prev_sender, "subject_adjacent"):
                    counts["subject_adjacent"] += 1
        prev = row

# 6) Always add thread_adjacent (optionally constrained by THREAD_ADJ_MAX_DAYS)
if THREAD_ADJ_ENABLE:
    core_thread = core.dropna(subset=["thread_id"]).copy()
    if not core_thread.empty:
        core_thread.sort_values(["thread_id","timestamp_utc","message_id"], inplace=True)
        prev_by_thread = {}
        for _, row in core_thread.iterrows():
            tid = row["thread_id"]
            if tid in prev_by_thread:
                prev_row = prev_by_thread[tid]
                cur_sender  = row["sender"]; prev_sender = prev_row["sender"]
                ok_sender = (cur_sender and prev_sender and cur_sender != prev_sender)
                ok_window = True
                if THREAD_ADJ_MAX_DAYS is not None and pd.notna(prev_row["timestamp_utc"]) and pd.notna(row["timestamp_utc"]):
                    ok_window = (row["timestamp_utc"] - prev_row["timestamp_utc"]) <= timedelta(days=THREAD_ADJ_MAX_DAYS)
                if ok_sender and ok_window:
                    if add_edge(row, prev_sender, "thread_adjacent"):
                        counts["thread_adjacent"] += 1
            prev_by_thread[tid] = row

# Finalize edges_df
edges_df = pd.DataFrame.from_records(records)
if not edges_df.empty:
    edges_df = edges_df[edges_df["receiver"].astype(str).str.len() > 0]

print("Edges rows:", len(edges_df))
print("Edge-building breakdown:", counts)
if edges_df.empty:
    print("No edges built during preprocessing.")
else:
    print("Thread adjacency edges preview (first 10 rows):")
    print(edges_df.head(10).to_string(index=False))


# In[5]:


# === A4.5: Save NLP corpus (one row per message) + auto-fix year=1980 timestamps ===
def list_to_str(x):
    if isinstance(x, list):
        return ";".join(x)
    return ""

# Reuse recipient lists computed in A3; compute on-the-fly if missing
if 'to_list_preview' not in locals():
    to_list_preview  = core["to"].map(extract_emails)
if 'cc_list_preview' not in locals():
    cc_list_preview  = core["cc"].map(extract_emails)
if 'bcc_list_preview' not in locals():
    bcc_list_preview = core["bcc"].map(extract_emails)

nlp_df = pd.DataFrame({
    "message_id": core["message_id"],
    "thread_id": core["thread_id"],
    "timestamp_utc": core["timestamp_utc"],
    "sender": core["sender"],
    "to_list": to_list_preview.map(list_to_str),
    "cc_list": cc_list_preview.map(list_to_str),
    "bcc_list": bcc_list_preview.map(list_to_str),
    "to_count": core["to_count"],
    "cc_count": core["cc_count"],
    "bcc_count": core["bcc_count"],
    "subject": core["subject"],
    "body_raw": core["body_raw"],
    "body_text": core["body_text"],
    "body_char_len": core["body_char_len"],
    "body_token_est": core["body_token_est"],
    "in_reply_to": core["in_reply_to"],
    "references": core["references"],
    "has_attachment": core["has_attachment"],
    "channel": core["channel"]
})

# Auto-fix: if timestamp year is 1980, try to extract 10/13-digit epoch from message_id
nlp_df["timestamp_utc"] = pd.to_datetime(nlp_df["timestamp_utc"], errors="coerce", utc=True)
mask_1980 = nlp_df["timestamp_utc"].dt.year.eq(1980)
print(f"[NLP-FIX] rows with year=1980: {mask_1980.sum()}")

if mask_1980.any():
    pat_epoch = re.compile(r'(?<!\d)(\d{13}|\d{10})(?!\d)')
    msgid_str = nlp_df.loc[mask_1980, "message_id"].astype(str)
    extracted = msgid_str.map(lambda s: pat_epoch.search(s).group(0) if pat_epoch.search(s) else np.nan)
    num = pd.to_numeric(extracted, errors="coerce")
    is_ms = num.dropna().median() > 1_000_000_000_000
    unit = "ms" if is_ms else "s"
    dt_epoch = pd.to_datetime(num, unit=unit, errors="coerce", utc=True)

    def plausible(dt):
        if pd.isna(dt): return False
        y = dt.year
        return (1990 <= y <= 2035)

    fixed_epoch = dt_epoch.where(dt_epoch.map(plausible))
    to_replace = mask_1980 & fixed_epoch.notna()
    nlp_df.loc[to_replace, "timestamp_utc"] = fixed_epoch.loc[to_replace]

    print(f"[NLP-FIX] repaired by epoch: {to_replace.sum()} rows")
    print(f"[NLP-FIX] remaining 1980 after repair: {nlp_df['timestamp_utc'].dt.year.eq(1980).sum()}")

# Save
nlp_df.sort_values(by=["timestamp_utc","message_id"], inplace=True)
nlp_df.to_csv(OUTPUT_NLP, index=False)
print("Saved NLP corpus:", OUTPUT_NLP)
nlp_preview_cols = [
    "message_id","timestamp_utc","subject","body_text","to_count","cc_count","bcc_count"
]
nlp_preview_cols = [c for c in nlp_preview_cols if c in nlp_df.columns]
nlp_preview = nlp_df.head(10)[nlp_preview_cols] if nlp_preview_cols else nlp_df.head(10)
print("NLP corpus preview (first 10 rows):")
print(format_preview(nlp_preview, max_rows=len(nlp_preview), max_chars=50))


# In[6]:


# === A5: Deduplicate & save preprocessed output with raw IDs (includes thread_adjacent) ===
if 'edges_df' in locals():
    if not edges_df.empty:
        before = len(edges_df)
        edges_df = edges_df.drop_duplicates(
            subset=["message_id","sender","receiver","timestamp_utc","channel","recipient_type"],
            keep="first"
        )
        print("Deduplicated rows:", before - len(edges_df))

        prep_cols = [
            "message_id","thread_id","sender","receiver",
            "recipient_type","timestamp_utc","channel","weight"
        ]
        prep_cols = [c for c in prep_cols if c in edges_df.columns]
        edges_df[prep_cols] \
            .sort_values(by=["timestamp_utc","sender","receiver"]) \
            .to_csv(OUTPUT_PREP, index=False)

        stats = {
            "rows_preprocessed": int(len(edges_df)),
            "unique_senders_raw": int(edges_df["sender"].nunique()),
            "unique_receivers_raw": int(edges_df["receiver"].nunique()),
            "timespan_utc_min": str(edges_df["timestamp_utc"].min()),
            "timespan_utc_max": str(edges_df["timestamp_utc"].max()),
            "by_type": edges_df["recipient_type"].value_counts().to_dict()
        }
        with open(PREP_LOG, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        print("Saved preprocessed (raw IDs):", OUTPUT_PREP)
        print("Log written to:", PREP_LOG)

        # quick sample
        try:
            sample_df = edges_df.sample(5, random_state=42)[prep_cols]
        except Exception:
            sample_df = edges_df.head(5)[prep_cols]
        preview_df = edges_df.head(10)[prep_cols] if prep_cols else edges_df.head(10)
        print("Preprocessed edges preview (first 10 rows):")
        print(format_preview(preview_df, max_rows=len(preview_df), max_chars=40))
        print("Sample edges preview:")
        print(format_preview(sample_df, max_rows=len(sample_df), max_chars=40))
        print("Preprocessing stats:")
        print(pd.DataFrame([stats]).to_string(index=False))
    else:
        print("WARNING: edges_df is empty. Please revisit A4 recipient expansion/fallback logic.")
else:
    print("INFO: edges_df not found (maybe your input is already an anonymized edgelist). To review a non-anonymized edgelist, build edges_df in A4 first.")

