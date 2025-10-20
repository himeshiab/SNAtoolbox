#!/usr/bin/env python
# coding: utf-8

# # Privacy Module

# ### A. Privact Module

# In[1]:


import shutil, os
for p in [r"D:\anaconda3\Lib\site-packages\~andas.libs",
          r"D:\anaconda3\Lib\site-packages\~andas"]:
    try:
        shutil.rmtree(p, ignore_errors=True)
        print("Removed:", p)
    except Exception as e:
        print("Skip:", p, e)


# In[4]:

import sys, numpy, pandas
import spacy
from spacy.cli import download
download("en_core_web_sm")   # Waiting for a cue "✔ Download and installation successful"


# In[5]:


import spacy
nlp = spacy.load("en_core_web_sm")

# See if NER is in the current pipeline
print("Pipeline components:", nlp.pipe_names)  # Should contain 'ner'

# Correct entity extraction: iterate over doc. ents, not doc (tokens)
doc = nlp("Naomi spoke to Matt Lenhart and Vishal Apte.")
ents = [(ent.text, ent.label_) for ent in doc.ents]
print(ents)


# In[6]:


# === A0: Privacy config (updated for unified folder structure) ===
import os

# Determine script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define base and related directories
base_dir     = os.path.abspath(os.path.join(script_dir, "..", ".."))  # project/docker-testing
io_dir       = os.path.join(base_dir, "output-data")                  # input/output data
artifact_dir = os.path.join(base_dir, "artifacts")                    # deterministic mapping, secrets
log_dir      = os.path.join(base_dir, "logs")                         # ✅ unified log folder

# Ensure required folders exist
os.makedirs(artifact_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

# Input data (non-anonymized)
EDGES_IN  = os.path.join(io_dir, "messages_preprocessed_raw_ids.csv")
NLP_IN    = os.path.join(io_dir, "messages_nlp_corpus.csv")

# Output data (privacy-safe)
EDGES_OUT = os.path.join(io_dir, "messages_preprocessed_public.csv")
NLP_OUT   = os.path.join(io_dir, "messages_nlp_corpus_priv.csv")

# Artifacts and logs
REPORT_FILE = os.path.join(log_dir, "privacy_report.json")  # ✅ log goes here
MAP_FILE    = os.path.join(artifact_dir, "privacy_mapping.json")
SECRET_FILE = os.path.join(artifact_dir, "privacy_secret.json")

# Anonymization engine options
PRIVACY_MODE = "hash"      # "hash" or "faker"
FAKER_LOCALE = "en_US"

# Hash prefixes
HASH_PREFIX_USER = "U_"
HASH_PREFIX_DOM  = "D_"
HASH_PREFIX_MID  = "MID_"
HASH_PREFIX_TID  = "TID_"

# Optional subset
DRY_RUN_ROWS = None  # set to e.g. 1000 for sample


# In[7]:


# === A1: Imports & regex patterns ===
import os, json, re, hashlib, secrets, random
from typing import Dict, Tuple
import pandas as pd
from faker import Faker

# Redaction patterns
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
URL_RE   = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
IP_RE    = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?){2,4}\d{2,4}(?!\d)")
CC_RE    = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
MID_ANGLE_RE = re.compile(r"<[^>\s]{3,}>")


# In[8]:


# === A2: Secret salt and persistent mapping ===
def load_or_create_secret(path: str) -> Dict[str, str]:
    if os.path.exists(path):
        return json.load(open(path, "r", encoding="utf-8"))
    secret = {"salt": secrets.token_hex(16), "mode": PRIVACY_MODE}
    json.dump(secret, open(path, "w", encoding="utf-8"), indent=2)
    return secret

secret = load_or_create_secret(SECRET_FILE)
SALT = secret["salt"]

# Persistent mapping: original -> pseudo
if os.path.exists(MAP_FILE):
    MAP = json.load(open(MAP_FILE, "r", encoding="utf-8"))
else:
    MAP = {"email": {}, "domain": {}, "message": {}, "thread": {}}


# In[9]:


# === A3: Pseudonymization helpers ===
def stable_hash(s: str, ns: str, salt: str = None, n: int = 10) -> str:
    salt = SALT if salt is None else salt
    return hashlib.sha256(f"{salt}|{ns}|{s}".encode()).hexdigest()[:n]

def split_email(e: str):
    try:
        local, dom = e.split("@", 1); return local, dom
    except Exception:
        return e, ""

def make_faker(seed: int) -> Faker:
    fk = Faker(FAKER_LOCALE)
    Faker.seed(seed); random.seed(seed)
    return fk

def pseudo_email_hash(email: str) -> str:
    if email in MAP["email"]: return MAP["email"][email]
    local, domain = split_email(email)
    u = HASH_PREFIX_USER + stable_hash(email, "user", n=10)
    dkey = domain or email
    d = HASH_PREFIX_DOM  + stable_hash(dkey, "domain", n=8)
    fake = f"{u}@{d}.example"
    MAP["email"][email] = fake
    return fake

def pseudo_email_faker(email: str) -> str:
    if email in MAP["email"]: return MAP["email"][email]
    seed = int(hashlib.sha256((SALT + "|faker_email|" + email).encode()).hexdigest(), 16) % (2**32)
    fk = make_faker(seed)
    _, domain = split_email(email)
    dom_key = domain or "unknown.local"
    if dom_key not in MAP["domain"]:
        MAP["domain"][dom_key] = f"dom-{stable_hash(dom_key, 'domain', n=8)}.example"
    syn_domain = MAP["domain"][dom_key]
    username = fk.user_name()
    fake = f"{username}@{syn_domain}"
    MAP["email"][email] = fake
    return fake

def pseudo_email(x: str) -> str:
    x = (x or "").strip().lower()
    if not x: return x
    return pseudo_email_hash(x) if PRIVACY_MODE == "hash" else pseudo_email_faker(x)

def pseudo_message_id(mid: str) -> str:
    if pd.isna(mid) or str(mid).strip()=="":
        return mid
    s = str(mid)
    if s in MAP["message"]: return MAP["message"][s]
    t = HASH_PREFIX_MID + stable_hash(s, "message", n=12)
    MAP["message"][s] = t
    return t

def pseudo_thread_id(tid: str) -> str:
    if pd.isna(tid) or str(tid).strip()=="":
        return tid
    s = str(tid)
    if s in MAP["thread"]: return MAP["thread"][s]
    t = HASH_PREFIX_TID + stable_hash(s, "thread", n=10)
    MAP["thread"][s] = t
    return t

def pseudo_list_field(val: str) -> str:
    if pd.isna(val) or str(val).strip()=="":
        return val
    parts = [p.strip() for p in str(val).split(";") if p.strip()]
    return ";".join(pseudo_email(p) for p in parts)


def format_preview(df: pd.DataFrame, columns=None, max_rows: int = 10, max_chars: int = 60) -> str:
    """Return a condensed ASCII preview table for CLI output."""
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


# In[10]:


# === A4: Redaction for subject/body_text/in_reply_to/references ===
REDACT_STATS = {"emails":0, "phones":0, "urls":0, "ips":0, "cc":0, "mids":0}

def redact_text(text: str) -> str:
    if pd.isna(text) or text == "": return text

    def repl_email(m):
        REDACT_STATS["emails"] += 1
        return pseudo_email(m.group(0))
    def repl_url(m):
        REDACT_STATS["urls"] += 1
        return "URL_" + stable_hash(m.group(0), "url", n=10)
    def repl_ip(m):
        REDACT_STATS["ips"] += 1
        return "IP_" + stable_hash(m.group(0), "ip", n=8)
    def repl_phone(m):
        s = m.group(0); digits = re.sub(r"\D","", s)
        if len(digits) < 7: return s  # avoid short numbers
        REDACT_STATS["phones"] += 1
        return "PHONE_" + stable_hash(s, "phone", n=8)
    def repl_cc(m):
        s = m.group(0); digits = re.sub(r"\D","", s)
        if len(digits) < 13: return s
        REDACT_STATS["cc"] += 1
        return "CARD_" + stable_hash(s, "card", n=10)
    def repl_mid(m):
        REDACT_STATS["mids"] += 1
        inner = m.group(0)
        return "<" + (HASH_PREFIX_MID + stable_hash(inner, "midangle", n=12)) + ">"

    out = str(text)
    out = EMAIL_RE.sub(repl_email, out)
    out = URL_RE.sub(repl_url, out)
    out = IP_RE.sub(repl_ip, out)
    out = MID_ANGLE_RE.sub(repl_mid, out)
    out = CC_RE.sub(repl_cc, out)
    out = PHONE_RE.sub(repl_phone, out)
    return out


# In[11]:


# === A5: Load inputs ===
edges = pd.read_csv(EDGES_IN, nrows=DRY_RUN_ROWS)
nlp   = pd.read_csv(NLP_IN,   nrows=DRY_RUN_ROWS)

# Normalise timestamps to UTC (kept as pandas datetime)
edges["timestamp_utc"] = pd.to_datetime(edges["timestamp_utc"], errors="coerce", utc=True)
nlp["timestamp_utc"]   = pd.to_datetime(nlp["timestamp_utc"],   errors="coerce", utc=True)

print(f"Loaded edges: {len(edges):,} rows | NLP: {len(nlp):,} rows")


# In[12]:


# === A6: Anonymize edgelist ===
edges_priv = edges.copy()

# Pseudonymize IDs and participants
edges_priv["message_id"] = edges_priv["message_id"].map(pseudo_message_id)
edges_priv["thread_id"]  = edges_priv["thread_id"].map(pseudo_thread_id)
edges_priv["sender"]     = edges_priv["sender"].map(pseudo_email)
edges_priv["receiver"]   = edges_priv["receiver"].map(pseudo_email)

# Keep schema and order
edge_cols = ["message_id","thread_id","sender","receiver","recipient_type","timestamp_utc","channel","weight"]
edges_priv = edges_priv[edge_cols].sort_values(["timestamp_utc","sender","receiver"]).reset_index(drop=True)
edges_priv.head(3)


# In[13]:


# === A7: Anonymize + redact NLP corpus ===
nlp_priv = nlp.copy()

# Pseudonymize IDs and participants
nlp_priv["message_id"] = nlp_priv["message_id"].map(pseudo_message_id)
nlp_priv["thread_id"]  = nlp_priv["thread_id"].map(pseudo_thread_id)
nlp_priv["sender"]     = nlp_priv["sender"].map(pseudo_email)

for col in ["to_list","cc_list","bcc_list"]:
    if col in nlp_priv.columns:
        nlp_priv[col] = nlp_priv[col].map(pseudo_list_field)

# Redact text-bearing fields (emails/URLs/IP/phones/card-like/<message-id>)
for col in ["subject", "body_text", "in_reply_to", "references"]:
    if col in nlp_priv.columns:
        nlp_priv[col] = nlp_priv[col].map(redact_text)

# Keep schema/order (body_raw is kept as-is for now; will get name-redaction in A9)
nlp_cols = [
    "message_id","thread_id","timestamp_utc","sender",
    "to_list","cc_list","bcc_list","to_count","cc_count","bcc_count",
    "subject","body_raw","body_text","body_char_len","body_token_est",
    "in_reply_to","references","has_attachment","channel"
]
nlp_cols = [c for c in nlp_cols if c in nlp_priv.columns]
nlp_priv = nlp_priv[nlp_cols].sort_values(["timestamp_utc","message_id"]).reset_index(drop=True)
nlp_priv.head(3)


# In[14]:


# === A8: Save outputs and report ===
edges_priv.to_csv(EDGES_OUT, index=False)
nlp_priv.to_csv(NLP_OUT, index=False)

# Persist mapping for deterministic behavior across runs
json.dump(MAP, open(MAP_FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

report = {
    "mode": PRIVACY_MODE,
    "hash_salt_len": len(SALT),
    "rows_edges_in": int(len(edges)),
    "rows_edges_out": int(len(edges_priv)),
    "rows_nlp_in": int(len(nlp)),
    "rows_nlp_out": int(len(nlp_priv)),
    "unique_senders_before": int(edges["sender"].nunique()),
    "unique_senders_after": int(edges_priv["sender"].nunique()),
    "unique_receivers_before": int(edges["receiver"].nunique()),
    "unique_receivers_after": int(edges_priv["receiver"].nunique()),
    "redact_counts": REDACT_STATS
}
json.dump(report, open(REPORT_FILE, "w", encoding="utf-8"), indent=2)

print("Privacy Module finished.")
print(f"Edges (anonymized): {EDGES_OUT}")
print("Anonymized edges preview (first 10 rows):")
print(format_preview(edges_priv, columns=edge_cols, max_rows=10, max_chars=40))
print(f"NLP (anonymized/redacted): {NLP_OUT}")
print("Anonymized NLP preview (first 10 rows):")
nlp_preview_cols = [
    "message_id","timestamp_utc","sender","subject","body_text","channel"
]
print(format_preview(nlp_priv, columns=nlp_preview_cols, max_rows=10, max_chars=50))
print(f"Report: {REPORT_FILE}")
print(f"Mapping: {MAP_FILE}  -> add to .gitignore")
print(f"Secret:  {SECRET_FILE} -> add to .gitignore")


# In[15]:


# === A9: Name redaction on body_raw/body_text using privacy_mapping.json ===
import hashlib, random

NLP_IN_OUT = NLP_OUT         # overwrite the anonymized corpus; or set to a new filename to keep both
AGGRESSIVE_GLOBAL = True    # True = stronger: replace detected display names globally (word-boundary)

# (Re)load latest artifacts for safety
nlp_priv = pd.read_csv(NLP_IN_OUT)
MAP = json.load(open(MAP_FILE, "r", encoding="utf-8"))
SALT = json.load(open(SECRET_FILE, "r", encoding="utf-8")).get("salt", SALT)

# Build forward & reverse email maps
EMAIL_FWD = MAP.get("email", {})                 # original -> pseudo
EMAIL_REV = {v: k for k, v in EMAIL_FWD.items()} # pseudo -> original

def stable_hash_local(s: str, ns: str, n=10) -> str:
    return hashlib.sha256((SALT + "|" + ns + "|" + s).encode()).hexdigest()[:n]

def make_faker_local(seed: int) -> Faker:
    fk = Faker(FAKER_LOCALE)
    Faker.seed(seed); random.seed(seed)
    return fk

# Deterministic fake person name per ORIGINAL email
if "person" not in MAP:
    MAP["person"] = {}

def fake_person_for_email(orig_email: str) -> str:
    if not isinstance(orig_email, str) or not orig_email:
        return "Person-" + stable_hash_local("unknown", "person", 6)
    if orig_email in MAP["person"]:
        return MAP["person"][orig_email]
    seed = int(hashlib.sha256((SALT + "|person|" + orig_email).encode()).hexdigest(), 16) % (2**32)
    fk = make_faker_local(seed)
    name = fk.name()
    MAP["person"][orig_email] = name
    return name

# Patterns: headers like 'From: Name <email>' (body_raw may contain original; body_text has pseudo emails)
HEADER_RE = re.compile(r'(?im)^\s*(from|to|cc|bcc|x-from|x-to|x-cc|x-bcc)\s*:\s*("?[^"<\r\n]*"?)\s*<([^>\s]+)>')
ON_WROTE_RE = re.compile(r'(?im)^\s*on .*?\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b.*?wrote\s*:\s*$')
PSEUDO_EMAIL_RE = re.compile(r'\bU_[0-9a-f]+@D_[0-9a-f]+\.example\b', re.IGNORECASE)

def _clean_display_name(s: str) -> str:
    if not isinstance(s, str): return ""
    t = s.strip().strip('"').strip("'")
    if "@" in t or len(t) < 2:
        return ""
    return t

name_replace_stats = {"rows_changed": 0, "names_replaced": 0, "header_hits": 0, "wrote_hits": 0, "global_hits": 0}

def _replace_headers(text: str, already_pseudonymized: bool):
    if not isinstance(text, str) or not text:
        return text, {}, 0
    local_map = {}
    hits = 0

    def repl(m):
        nonlocal hits, local_map
        key = m.group(1)
        disp = _clean_display_name(m.group(2))
        email_in = m.group(3)

        if already_pseudonymized:
            orig_email = EMAIL_REV.get(email_in, None)   # map back from pseudo
            pseudo_email = email_in
        else:
            orig_email = email_in
            pseudo_email = EMAIL_FWD.get(orig_email, email_in)  # forward-map if known

        fake_name = fake_person_for_email(orig_email or pseudo_email)
        if disp:
            local_map[disp] = fake_name
        hits += 1
        return f"{key.title()}: {fake_name} <{pseudo_email}>"

    new_text = HEADER_RE.sub(repl, text)
    return new_text, local_map, hits

def _replace_on_wrote(text: str, already_pseudonymized: bool):
    if not isinstance(text, str) or not text:
        return text, 0
    hits = 0
    def repl(m):
        nonlocal hits
        hits += 1
        full = m.group(0)
        name = m.group(1).strip()
        # Try to bind to any email on the same line
        line_email = None
        for em in re.findall(r'<([^>]+)>', full):
            line_email = em; break
        if already_pseudonymized and line_email in EMAIL_REV:
            fake_name = fake_person_for_email(EMAIL_REV[line_email])
        elif (not already_pseudonymized) and line_email:
            fake_name = fake_person_for_email(line_email)
        else:
            fake_name = "Person-" + stable_hash_local(name, "person", 8)
        return full.replace(name, fake_name)
    return ON_WROTE_RE.sub(repl, text), hits

def _global_name_replace(text: str, local_map: dict):
    if not isinstance(text, str) or not text or not local_map:
        return text, 0
    hits = 0
    for real, fake in local_map.items():
        real_clean = real.strip()
        if not real_clean or len(real_clean) < 3 or " " not in real_clean:
            continue
        pat = re.compile(rf'\b{re.escape(real_clean)}\b', re.IGNORECASE)
        text, n = pat.subn(fake, text)
        hits += n
    return text, hits

def process_text_field(text: str, is_priv_field: bool):
    t1, name_map, h_hits = _replace_headers(text, already_pseudonymized=is_priv_field)
    t2, w_hits = _replace_on_wrote(t1, already_pseudonymized=is_priv_field)
    if AGGRESSIVE_GLOBAL and name_map:
        t3, g_hits = _global_name_replace(t2, name_map)
    else:
        t3, g_hits = t2, 0
    return t3, name_map, h_hits, w_hits, g_hits

rows_changed = 0
for idx, row in nlp_priv.iterrows():
    changed = False
    # body_raw: likely contains ORIGINAL headers/emails
    if "body_raw" in nlp_priv.columns:
        new_raw, nm1, h1, w1, g1 = process_text_field(row["body_raw"], is_priv_field=False)
        if new_raw != row["body_raw"]:
            nlp_priv.at[idx, "body_raw"] = new_raw
            changed = True
        name_replace_stats["header_hits"] += h1
        name_replace_stats["wrote_hits"]  += w1
        name_replace_stats["global_hits"] += g1
        name_replace_stats["names_replaced"] += len(nm1)

    # body_text: already pseudonymized emails; still can contain names
    if "body_text" in nlp_priv.columns:
        new_txt, nm2, h2, w2, g2 = process_text_field(row["body_text"], is_priv_field=True)
        if new_txt != row["body_text"]:
            nlp_priv.at[idx, "body_text"] = new_txt
            changed = True
        name_replace_stats["header_hits"] += h2
        name_replace_stats["wrote_hits"]  += w2
        name_replace_stats["global_hits"] += g2
        name_replace_stats["names_replaced"] += len(nm2)

    if changed:
        rows_changed += 1

name_replace_stats["rows_changed"] = rows_changed

# Save anonymised corpus (overwrites NLP_OUT by default)
nlp_priv.to_csv(NLP_IN_OUT, index=False)

# Persist updated mapping with 'person' section
json.dump(MAP, open(MAP_FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

print("Name redaction finished.")
print("Stats:", name_replace_stats)
print(f"Updated corpus: {NLP_IN_OUT}")
print(f"Mapping updated with MAP['person'] entries -> {MAP_FILE}")


# In[16]:


# === A10: Full-text PERSON redaction (gazetteer + optional spaCy NER) ===
import sys
sys.exit(0)

import os, re, json, hashlib, random
import pandas as pd

# -------- Settings --------
NLP_IN_OUT = globals().get("NLP_OUT", "messages_nlp_corpus_priv.csv")  # in-place update
MAP_FILE   = globals().get("MAP_FILE", "privacy_mapping.json")
SECRET_FILE= globals().get("SECRET_FILE", "privacy_secret.json")
FAKER_LOCALE = globals().get("FAKER_LOCALE", "en_US")

USE_GAZETTEER = True     # recommended: high-precision roster-based replacement
USE_SPACY_NER = False     # optional: requires `pip install spacy` and `python -m spacy download en_core_web_sm`

# -------- Load data & mapping --------
nlp_priv = pd.read_csv(NLP_IN_OUT)
MAP = json.load(open(MAP_FILE, "r", encoding="utf-8"))
SALT = json.load(open(SECRET_FILE, "r", encoding="utf-8")).get("salt", "static_fallback_salt")

EMAIL_FWD = MAP.get("email", {})                  # original_email -> pseudo_email
EMAIL_REV = {v: k for k, v in EMAIL_FWD.items()}  # pseudo_email   -> original_email
if "person" not in MAP:
    MAP["person"] = {}

# -------- Helpers --------
try:
    from faker import Faker
except Exception as e:
    raise RuntimeError("Faker is required. Please run: %pip install faker") from e

def stable_hash(s: str, ns: str, n=10) -> str:
    return hashlib.sha256((SALT + "|" + ns + "|" + s).encode()).hexdigest()[:n]

def make_faker(seed: int) -> Faker:
    fk = Faker(FAKER_LOCALE)
    Faker.seed(seed); random.seed(seed)
    return fk

def fake_person_for_key(key: str) -> str:
    """Return deterministic fake person for a key (email or name string)."""
    if key in MAP["person"]:
        return MAP["person"][key]
    seed = int(hashlib.sha256((SALT + "|person|" + key).encode()).hexdigest(), 16) % (2**32)
    fk = make_faker(seed)
    name = fk.name()
    MAP["person"][key] = name
    return name

def guess_name_from_email_local(local: str) -> str:
    """phillip.allen -> Phillip Allen; vishal_apte -> Vishal Apte; m_lenhart -> M Lenhart (keeps initial)."""
    if not isinstance(local, str) or not local:
        return ""
    # split by common separators
    tokens = re.split(r"[._\-+]+", local)
    tokens = [t for t in tokens if t and not t.isdigit()]
    if not tokens:
        return ""
    # normalise casing
    def norm(tok):
        if len(tok) == 1:  # initial
            return tok.upper()
        return tok.capitalize()
    cand = " ".join(norm(t) for t in tokens[:3])
    # filter out too short / nonsense
    if len(cand.strip()) < 3 or "@" in cand:
        return ""
    return cand.strip()

# A small stoplist to avoid false positives when matching single tokens
COMMON_WORDS = set("""
january february march april may june july august september october november december
mon tue wed thu fri sat sun
team meeting group office market gas power credit risk legal hr corp corp.
enron houston london austin trader trading desk
thanks thank regards best sincerely
""".split())

def make_name_patterns(names: list):
    """Compile regex patterns for full names with word boundaries and optional possessive 's."""
    pats = []
    for name in sorted(set(names), key=lambda s: (-len(s), s)):  # longer first
        safe = name.strip()
        if not safe or len(safe) < 3:
            continue
        # word-boundary, case-insensitive; optional "'s"
        pat = re.compile(rf"\b{re.escape(safe)}\b('s)?", re.IGNORECASE)
        pats.append((pat, name))
    return pats

def apply_name_map(text: str, name_map: dict):
    """Replace names by fake names using compiled patterns; returns (new_text, hits)."""
    if not isinstance(text, str) or not text:
        return text, 0
    hits = 0
    # compile once per call
    patterns = [(re.compile(rf"\b{re.escape(src)}\b('s)?", re.IGNORECASE), src) for src in name_map.keys()]
    out = text
    for pat, src in patterns:
        repl = name_map[src]
        out, n = pat.subn(lambda m: repl + (m.group(1) or ""), out)
        hits += n
    return out, hits

# -------- Build Gazetteer roster from emails & existing person map --------
roster_full_names = set()
firstname_counts = {}

if USE_GAZETTEER:
    # A) derive from original emails in mapping
    for orig_email in EMAIL_FWD.keys():
        local = orig_email.split("@", 1)[0].lower()
        name = guess_name_from_email_local(local)
        if name and " " in name:  # full name only
            roster_full_names.add(name)
            fn = name.split()[0]
            firstname_counts[fn] = firstname_counts.get(fn, 0) + 1

    # B) derive from existing MAP['person'] (keys may be emails or strings)
    for key, fake in MAP["person"].items():
        # If key looks like email, extract name from local too
        if "@" in key:
            local = key.split("@", 1)[0].lower()
            name = guess_name_from_email_local(local)
            if name and " " in name:
                roster_full_names.add(name)
                fn = name.split()[0]
                firstname_counts[fn] = firstname_counts.get(fn, 0) + 1

# -------- Optional spaCy NER (load gently) --------
nlp_spacy = None 
if USE_SPACY_NER:
    try:
        import spacy
        try:
            nlp_spacy = spacy.load("en_core_web_sm")
        except OSError:
            print("⚠️ spaCy model en_core_web_sm not found. Install with:\n"
                  "   %pip install spacy\n   python -m spacy download en_core_web_sm")
            nlp_spacy = None
    except ImportError:
        print("⚠️ spaCy not installed. Skipping NER. Install with `%pip install spacy`.")
        nlp_spacy = None

# -------- Pass: build per-row replacement maps and apply --------
stats = {"rows_changed": 0, "gazetteer_hits": 0, "ner_hits": 0, "unique_names_gz": 0, "unique_names_ner": 0}

def redact_names_text(text: str):
    if not isinstance(text, str) or not text:
        return text, 0, 0

    total_gz_hits = 0
    total_ner_hits = 0
    out = text

    # 1) Gazetteer (full names only; single names when unambiguous)
    if USE_GAZETTEER and (roster_full_names or firstname_counts):
        name_map = {}  # src -> fake
        # full names
        for full in roster_full_names:
            fake = fake_person_for_key(full)
            name_map[full] = fake
        # unambiguous first names
        for fn, cnt in firstname_counts.items():
            if cnt == 1 and fn.lower() not in COMMON_WORDS and len(fn) > 2:
                fake = fake_person_for_key(fn)
                name_map[fn] = fake

        if name_map:
            out, gz_hits = apply_name_map(out, name_map)
            total_gz_hits += gz_hits
            stats["unique_names_gz"] += len(name_map)

    # 2) spaCy NER for PERSON
    if nlp_spacy is not None:
        doc = nlp_spacy(out)
        ner_names = {}
        for ent in doc.ents:
            if ent.label_ != "PERSON":
                continue
            cand = ent.text.strip()
            # filter tiny/common tokens
            if len(cand) < 3: 
                continue
            if cand.lower() in COMMON_WORDS:
                continue
            # avoid tokens with digits or @
            if re.search(r"\d|@", cand):
                continue
            ner_names[cand] = fake_person_for_key(cand)
        if ner_names:
            out, ner_hits = apply_name_map(out, ner_names)
            total_ner_hits += ner_hits
            stats["unique_names_ner"] += len(ner_names)

    return out, total_gz_hits, total_ner_hits

rows_changed = 0
for i, row in nlp_priv.iterrows():
    changed = False
    for col in ("body_text", "body_raw"):
        if col in nlp_priv.columns:
            new_text, gz_h, ner_h = redact_names_text(row[col])
            if new_text != row[col]:
                nlp_priv.at[i, col] = new_text
                changed = True
            stats["gazetteer_hits"] += gz_h
            stats["ner_hits"] += ner_h
    if changed:
        rows_changed += 1

stats["rows_changed"] = rows_changed

# -------- Save & persist mapping --------
nlp_priv.to_csv(NLP_IN_OUT, index=False)
with open(MAP_FILE, "w", encoding="utf-8") as f:
    json.dump(MAP, f, indent=2, ensure_ascii=False)

print("A10 full-text PERSON redaction completed.")
print("Stats:", stats)
print(f"Updated corpus (in place): {NLP_IN_OUT}")
print(f"Mapping updated (MAP['person']) -> {MAP_FILE}")


# In[8]:


# A10.0 — Config, imports, timers, safe writers
import os, re, json, time, stat, hashlib, random, secrets
from pathlib import Path
import pandas as pd

# ---- Tune these if needed ----
NLP_IN_OUT   = "messages_nlp_corpus_priv.csv"   # corpus to modify IN-PLACE
MAP_FILE     = "privacy_mapping.json"
SECRET_FILE  = "privacy_secret.json"
FAKER_LOCALE = "en_US"

# Performance knobs
BATCH_SIZE      = 200   # regex alternation size per batch (100–300 are reasonable)
SAMPLE_SCAN     = 0     # >0 to only scan N rows per column for candidates (fast dry run)
PERSIST_UNIQUE_FN  = True
APPLY_INITIAL_LAST = True  # enable "F. Last"/"F Last"
APPLY_LAST_FIRST   = True  # enable "Last, First"

POSTCHECK_LIMIT = 150  # suspicious samples after redaction

# Common phrases to ignore (lowercased)
STOP_PHRASES = {
    "wall street journal","new york times","united states",
    "san francisco","los angeles","texas","houston","london","austin","chicago",
    "january","february","march","april","may","june","july","august","september","october","november","december",
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    "enron","bank of america","american express","new power",
    "subject","re","fw","fwd","inc","corp","llc","ltd","department","desk","office","committee"
}

# Timers
_T0 = time.perf_counter()
def tic(msg=""):
    dt = time.perf_counter() - _T0
    print(f"[{dt:8.2f}s] {msg}", flush=True)

# Safe writers
def safe_save_csv(df, dest_path: str, **to_csv_kwargs) -> str:
    tmp = dest_path + ".tmp"
    try:
        if os.path.exists(dest_path):
            try: os.chmod(dest_path, stat.S_IWRITE)
            except Exception: pass
        df.to_csv(tmp, **to_csv_kwargs)
        try:
            os.replace(tmp, dest_path)
            tic(f"Saved CSV -> {dest_path}")
            return dest_path
        except PermissionError:
            alt = dest_path.replace(".csv", f"_{time.strftime('%Y%m%d-%H%M%S')}.csv")
            os.replace(tmp, alt)
            tic(f"Target locked; saved as -> {alt}")
            return alt
    finally:
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception: pass

def safe_write_json(obj, dest_path: str):
    tmp = dest_path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        try:
            os.replace(tmp, dest_path)
            tic(f"Saved JSON -> {dest_path}")
            return dest_path
        except PermissionError:
            alt = dest_path.replace(".json", f"_{time.strftime('%Y%m%d-%H%M%S')}.json")
            os.replace(tmp, alt)
            tic(f"Target locked; saved as -> {alt}")
            return alt
    finally:
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception: pass


# In[9]:


# A10.1 — Load data, mapping and deterministic Faker
tic("Start load")

df = pd.read_csv(NLP_IN_OUT, low_memory=False)
TARGET_COLS = [c for c in ("body_text","body_raw") if c in df.columns]
if not TARGET_COLS:
    raise ValueError("No body columns found (expect 'body_text' and/or 'body_raw').")
tic(f"Loaded corpus: {df.shape}, target cols: {TARGET_COLS}")

MAP = json.load(open(MAP_FILE, "r", encoding="utf-8")) if os.path.exists(MAP_FILE) \
      else {"email": {}, "domain": {}, "person": {}}
if "person" not in MAP: MAP["person"] = {}
tic(f"Loaded mapping: person={len(MAP['person'])}, email={len(MAP.get('email',{}))}")

if os.path.exists(SECRET_FILE):
    SALT = json.load(open(SECRET_FILE, "r", encoding="utf-8")).get("salt")
else:
    SALT = None
if not SALT:
    SALT = secrets.token_hex(16)
    safe_write_json({"salt": SALT}, SECRET_FILE)

# Faker
try:
    from faker import Faker
except Exception as e:
    raise RuntimeError("Faker is required. Run: %pip install faker") from e

def make_faker(seed: int) -> "Faker":
    fk = Faker(FAKER_LOCALE)
    Faker.seed(seed); random.seed(seed)
    return fk

def fake_person_for_key(key: str) -> str:
    """Deterministic fake name for any key (email/name)."""
    if key in MAP["person"]:
        return MAP["person"][key]
    seed = int(hashlib.sha256((SALT + "|person|" + key).encode()).hexdigest(), 16) % (2**32)
    name = make_faker(seed).name()
    MAP["person"][key] = name
    return name

tic("Init faker done")


# In[10]:


# A10.2 — Build firstname counts from emails + existing person keys
def guess_name_from_local(local: str) -> str:
    if not isinstance(local, str) or not local: return ""
    toks = re.split(r"[._\-\+]+", local)
    toks = [t for t in toks if t and not t.isdigit()]
    if not toks: return ""
    def norm(t): return (t.upper() if len(t)==1 else t.capitalize())
    cand = " ".join(norm(t) for t in toks[:3])
    return cand if len(cand)>=3 and "@" not in cand else ""

def harvest_emails_from_df(df: pd.DataFrame):
    emails = set()
    for col in ("sender","to","cc","bcc","to_list","cc_list","bcc_list"):
        if col not in df.columns: continue
        ser = df[col].astype(str).fillna("")
        for e in re.findall(r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", " ".join(ser.tolist())):
            emails.add(e.lower())
    return emails

firstname_counts = {}
for em in harvest_emails_from_df(df):
    nm = guess_name_from_local(em.split("@",1)[0])
    if nm and " " in nm:
        fn = nm.split()[0]
        firstname_counts[fn] = firstname_counts.get(fn, 0) + 1

for key in MAP["person"].keys():
    if " " in key:
        fn = key.split()[0]
        firstname_counts[fn] = firstname_counts.get(fn, 0) + 1

tic(f"Firstname counts built: {len(firstname_counts)} uniques")


# In[11]:


# A10.3 — Mine PERSON-like candidates from text (fast scan only)
cap = r"[A-Z][a-z]+(?:[-'][A-Za-z]+)*"
PAT_TWO_CAPS     = re.compile(rf"\b{cap}\s+{cap}(?:\s+{cap})?\b")
PAT_LAST_FIRST   = re.compile(rf"\b{cap},\s+{cap}\b")
PAT_INITIAL_LAST = re.compile(rf"\b[A-Z]\.?\s+{cap}\b")

fake_vals_lower = {v.lower() for v in MAP["person"].values()}

def series_candidates(ser: pd.Series):
    ser = ser.dropna().astype(str)
    if SAMPLE_SCAN and len(ser) > SAMPLE_SCAN:
        ser = ser.sample(SAMPLE_SCAN, random_state=42)
    found = []
    for pat in (PAT_TWO_CAPS, PAT_LAST_FIRST, PAT_INITIAL_LAST):
        vals = ser.str.findall(pat)  # NOTE: no regex= kw for older pandas
        exploded = vals.explode().dropna()
        if not exploded.empty:
            for x in exploded.tolist():
                if isinstance(x, tuple):
                    x = "".join(x)  # unify tuple groups
                found.append(str(x))
    return found

candidates = set()
for col in TARGET_COLS:
    vals = series_candidates(df[col])
    for s in vals:
        s_norm = " ".join(s.split())
        if not s_norm: 
            continue
        if any(x in s_norm for x in ("@", "http", "www.")): 
            continue
        if re.search(r"\d", s_norm): 
            continue
        if s_norm.lower() in STOP_PHRASES: 
            continue
        if s_norm.lower() in fake_vals_lower: 
            continue
        if s_norm not in MAP["person"]:
            candidates.add(s_norm)

tic(f"Scan done. New PERSON-like candidates: {len(candidates)}")
print(sorted(list(candidates))[:20])


# In[12]:


# A10.4 — Persist new candidates into MAP['person'] (deterministic Faker)
added = 0
for cand in sorted(candidates, key=lambda s:(-len(s), s)):
    if cand not in MAP["person"]:
        fake_person_for_key(cand)  # writes into MAP['person']
        added += 1

# Optionally persist unique first names
unique_first_to_fake = {}
if PERSIST_UNIQUE_FN:
    for fn, cnt in firstname_counts.items():
        if cnt == 1 and len(fn) > 2 and fn.lower() not in STOP_PHRASES:
            if fn not in MAP["person"]:
                MAP["person"][fn] = fake_person_for_key(fn)
            unique_first_to_fake[fn] = MAP["person"][fn]

safe_write_json(MAP, MAP_FILE)
tic(f"Persisted new person keys: +{added}; unique-first persisted: {len(unique_first_to_fake)}")


# In[13]:


# A10.5 — Build variant→fake dictionary
def build_variants_map(person_map: dict):
    vmap = {}
    for full, fake in person_map.items():
        full = " ".join(str(full).split())
        if not full:
            continue
        parts = full.split()
        if len(parts) >= 2:
            first, last = parts[0], parts[-1]
            vmap[full.lower()] = fake
            if APPLY_LAST_FIRST:
                vmap[f"{last}, {first}".lower()] = fake
            if APPLY_INITIAL_LAST:
                vmap[f"{first[0]}. {last}".lower()] = fake
                vmap[f"{first[0]} {last}".lower()]  = fake
        else:
            vmap[full.lower()] = fake
    return vmap

VMAP = build_variants_map(MAP["person"])
tic(f"VMAP built: {len(VMAP)} keys (variants)")


# In[15]:


# A10.5.5 — Filter VMAP by corpus vocabulary (keep keys whose last token appears in corpus)
def build_wordset_from_corpus(df: pd.DataFrame, cols):
    # lowercased alphabetic tokens from target columns
    patt = re.compile(r"[A-Za-z]+")
    words = set()
    for col in cols:
        for text in df[col].dropna().astype(str):
            for w in patt.findall(text.lower()):
                words.add(w)
    return words

WORDSET = build_wordset_from_corpus(df, TARGET_COLS)
tic(f"WORDSET size: {len(WORDSET)}")

def last_token(s: str) -> str:
    toks = re.findall(r"[A-Za-z]+", s.lower())
    return toks[-1] if toks else ""

VMAP_keys = list(VMAP.keys())
VMAP_filtered = {k: VMAP[k] for k in VMAP_keys if last_token(k) in WORDSET}
tic(f"VMAP filtered: {len(VMAP_filtered)} / {len(VMAP)} keys retained")

# Swap VMAP to filtered one for replacement
VMAP = VMAP_filtered


# In[17]:


# A10.6_earlystop — Batch replacements with early-stop on plateaus
EARLY_STOP_AFTER = 20   # stop if last N chunks produced zero additional hits

def chunked(it, n):
    it = list(it)
    for i in range(0, len(it), n):
        yield it[i:i+n]

def apply_batch_replace(series: pd.Series, keys_chunk, vmap):
    alts = sorted([re.escape(k) for k in keys_chunk], key=len, reverse=True)
    if not alts:
        return series, 0
    patt = re.compile(r"(?<!\w)(" + "|".join(alts) + r")('s)?(?!\w)", re.IGNORECASE)
    def _repl(m):
        key = m.group(1).lower()
        fake = vmap.get(key, key)
        return fake + (m.group(2) or "")
    try:
        out = series.str.replace(patt, _repl, regex=True)
    except TypeError:
        out = series.str.replace(patt, _repl)
    hits_est = (series.str.len().fillna(0) - out.str.len().fillna(0)).sum()
    return out, int(hits_est)

total_hits = 0
nohit_streak = 0
for col in TARGET_COLS:
    s = df[col].astype(str)
    keys_all = list(VMAP.keys())
    total_chunks = (len(keys_all) + BATCH_SIZE - 1) // BATCH_SIZE
    tic(f"Start replace (early-stop) for {col} - {total_chunks} chunks total")
    for idx, keys in enumerate(chunked(keys_all, BATCH_SIZE), start=1):
        before = total_hits
        s, h = apply_batch_replace(s, keys, VMAP)
        total_hits += max(h, 0)
        delta = total_hits - before
        if idx % 5 == 0:
            tic(f"  chunk {idx}/{total_chunks}: delta={delta}, total~{total_hits}")
        # early-stop logic
        if delta == 0:
            nohit_streak += 1
        else:
            nohit_streak = 0
        if nohit_streak >= EARLY_STOP_AFTER:
            tic(f"Early stop at chunk {idx}: last {EARLY_STOP_AFTER} chunks had zero hits")
            break
    df[col] = s
    tic(f"Done replace for {col}.")
tic(f"All replacements done (early-stop). Estimated total replacements: {total_hits}")


# In[18]:


# A10.7 — Save updated corpus & mapping
safe_save_csv(df, NLP_IN_OUT, index=False)
safe_write_json(MAP, MAP_FILE)
tic("Artifacts saved")


# In[19]:


# A10.8 — Post-check suspicious PERSON-like leftovers
def still_personish(s: str, fake_vals_lower: set) -> bool:
    if not isinstance(s, str) or not s.strip(): return False
    if "u_" in s.lower() or "d_" in s.lower(): return False
    for pat in (PAT_TWO_CAPS, PAT_LAST_FIRST, PAT_INITIAL_LAST):
        m = pat.search(s)
        if m and m.group(0).strip().lower() not in fake_vals_lower:
            return True
    return False

fake_vals_lower = {v.lower() for v in MAP["person"].values()}
sus = []
for idx, row in df.iterrows():
    rec, bad = {"row_index": idx}, False
    for col in TARGET_COLS:
        txt = row[col]
        bad_here = still_personish(txt, fake_vals_lower)
        rec[col+"_suspect"] = bad_here
        if bad_here:
            rec[col+"_sample"] = (txt[:220] + "...") if isinstance(txt, str) and len(txt)>220 else txt
            bad = True
    if bad:
        sus.append(rec)
    if len(sus) >= POSTCHECK_LIMIT:
        break

pd.DataFrame(sus).to_csv("postcheck_suspects.csv", index=False)
tic(f"Post-check suspects: {len(sus)} -> postcheck_suspects.csv")


# In[ ]: