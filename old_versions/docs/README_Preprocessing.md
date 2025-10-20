# Preprocessing Module — README (EN)

This module converts the ingested CSV (`messages-20250927T032800.csv`) into two review-ready, **non-anonymized** artifacts for SNA and NLP, and records basic stats for the next step (Privacy Module).

---

## 1) Goals & Outputs

**Goals**
- Normalize and correct timestamps (true `datetime`, **UTC**).
- Standardize email/participant fields.
- Reconstruct recipient relationships even when original To/Cc/Bcc are missing.
- Produce an **edgelist** for network analysis and an **NLP corpus** for text analysis.

**Outputs**
- `messages_preprocessed_raw_ids.csv` — non-anonymized **edgelist** for SNA (sender → receiver).
- `messages_nlp_corpus.csv` — non-anonymized **NLP corpus** (keeps `subject`/`body_text`, etc.).
- `preprocess_log.json` — summary stats (row counts, time span, edge-type counts, …).

> Privacy (pseudonymization/redaction) is **not** done here; it’s handled in the Privacy Module.

---

## 2) Environment

- Python 3.9+ (recommended)
- Jupyter Notebook
- Libraries: `pandas`, `numpy`

```bash
pip install pandas numpy
```

---

## 3) Layout & Paths

Keep the notebook and the raw CSV in the **same folder**:
```
.
├─ messages-20250927T032800.csv         # raw input
├─ <your_notebook>.ipynb                # this module
├─ messages_preprocessed_raw_ids.csv    # output: edgelist (non-anonymized)
├─ messages_nlp_corpus.csv              # output: NLP corpus (non-anonymized)
└─ preprocess_log.json                  # output: preprocessing log
```

---

## 4) Run Order (Notebook Cells)

Run cells **A1 → A2 → A3 → A4 → A4.5 → A5** in sequence.

- **A1** — Minimal config (file names, `LOCAL_TZ`, thread adjacency window, etc.).  
- **A2** — Helper functions for preprocessing only (email parsing, HTML→text, safe boolean, etc.).  
- **A3** —
  - **Robust timestamp detection**: automatically finds a credible timestamp column (excludes `*_count/id`, prefers names like `date_utc/sent/received/created/timestamp`). If needed, extracts **10/13-digit epoch** from `message_id`.  
  - Standardizes and coalesces common fields (Enron-friendly: `X-From/X-To/...`).  
  - **NLP-critical fields are kept**: `subject`, `body_raw`, `body_text`, `in_reply_to`, `references`, `has_attachment`.  
  - Also computes: `to_count/cc_count/bcc_count`, `body_char_len`, `body_token_est`.  
- **A4** — Build the **edgelist** (sender → receiver) via multi-level fallbacks:
  1) Expand `To/Cc/Bcc` columns if present.  
  2) Parse `To/Cc/Bcc/From` from header-like blocks inside `body_raw` (top header or forwarded/original sections).  
  3) Use `in_reply_to/references` to build **reply** edges.  
  4) Detect **“On … wrote:”** pattern for reply targets.  
  5) **Subject-normalized adjacency** (remove `Re/Fwd` prefixes; link adjacent messages over time with the same base subject).  
  6) **Thread-adjacent** edges within the same `thread_id` (optionally constrained by a time window, default 14 days).  
- **A4.5** — Save `messages_nlp_corpus.csv`. Also **auto-fix rare `year=1980` timestamps** (try extracting epoch from `message_id`; update if plausible).  
- **A5** — Deduplicate and save the edgelist and log basic stats.

---

## 5) Input Assumptions & Auto-Detection

**Minimum requirements**
- At least one **parsable time signal**: e.g., columns resembling `date_utc / sent / received / created / timestamp`.
- A **sender** field: e.g., `from / sender / from_email / X-From`.

**Best-effort detection**
- Recipients: `to / cc / bcc / X-To / X-cc / X-bcc`
- Subject: `subject / title`
- Body: `body / text / content`
- Thread & Message IDs: `thread_id / message_id` (module still works with fallbacks if missing).

---

## 6) Output Schemas

### 6.1 Edgelist — `messages_preprocessed_raw_ids.csv`

| Column          | Meaning                                                                                 |
|-----------------|-----------------------------------------------------------------------------------------|
| message_id      | Original message ID (non-anonymized)                                                    |
| thread_id       | Original thread ID (non-anonymized)                                                     |
| sender          | Sender email (standardized)                                                             |
| receiver        | Receiver email (standardized)                                                           |
| recipient_type  | One of `to/cc/bcc` or fallback types: `to(hdr)/cc(hdr)/bcc(hdr)/reply/reply(on_wrote)/reply(from_hdr)/subject_adjacent/thread_adjacent` |
| timestamp_utc   | UTC timestamp (`datetime`, not string)                                                  |
| channel         | Default `email`                                                                          |
| weight          | Default `1` (can be aggregated downstream)                                              |

### 6.2 NLP Corpus — `messages_nlp_corpus.csv`

| Column            | Meaning                                                                 |
|-------------------|-------------------------------------------------------------------------|
| message_id        | Original message ID (non-anonymized)                                    |
| thread_id         | Original thread ID (non-anonymized)                                     |
| timestamp_utc     | UTC timestamp (`datetime`); **rare 1980 values auto-fixed if plausible** |
| sender            | Sender email (standardized)                                             |
| to_list/cc_list/bcc_list | Semicolon-separated recipients                                   |
| to_count/cc_count/bcc_count | Recipient counts                                             |
| subject           | Original subject                                                        |
| body_raw          | Original body (kept as-is; feel free to drop later)                     |
| body_text         | Lightweight HTML→text version                                           |
| body_char_len     | Character length of `body_text`                                         |
| body_token_est    | Token estimate for `body_text`                                          |
| in_reply_to       | Raw header value (unified string)                                       |
| references        | Raw header value (unified string)                                       |
| has_attachment    | Boolean (best-effort normalization)                                     |
| channel           | Default `email`                                                         |

---

## 7) Quality Checklist

- **Timestamps**: `timestamp_utc` is true `datetime` in UTC; very high non-null rate (~100%). Years fall into plausible ranges (2000–2002 mostly; rare 1980 fixed if possible).  
- **Emails**: `sender/receiver` are valid emails (no empty strings post-filtering).  
- **Network density**: Even if original To/Cc/Bcc are sparse, edges are reconstructed via **body headers / reply / subject / thread** to keep the network usable.  
- **Text availability**: `body_text` and `subject` are largely present; extremely long bodies can be truncated later in NLP.  
- **Deduplication**: Edges are deduped by `(message_id, sender, receiver, timestamp_utc, channel, recipient_type)`.  
- **Logging**: `preprocess_log.json` summarizes row counts, unique nodes, time span, edge-type breakdown, etc.

---

## 8) Tunables (A1)

- `LOCAL_TZ` — If raw timestamp strings are tz-naive, first localize in this tz and then convert to UTC.  
- `THREAD_ADJ_ENABLE` — Enable **thread-adjacent** edges (default: `True`).  
- `THREAD_ADJ_MAX_DAYS` — Time window for thread adjacency (default: `14`; set `None` to disable the window).  
- Timestamp detection — You can extend/override preferred column name tokens or hard-map a specific time column if your schema is fixed.

---

## 9) Troubleshooting

- **Error: no parsable timestamps found**  
  - Print `df_raw.columns` in A3; add your real time column to the preferred list (e.g., `date_utc`, `sent`, `received`, `timestamp`, `created`).  
- **Edgelist is empty or too sparse**  
  - Check whether `to/cc/bcc` are entirely missing; A4 will try **body header parsing**, **reply**, **subject**, and **thread** adjacency.  
  - Consider relaxing `THREAD_ADJ_MAX_DAYS` (e.g., 30).  
- **Year = 1980 timestamps**  
  - A4.5 attempts an **epoch-from-message_id** fix; you can add a secondary fallback to the original CSV time column if needed.  
- **Extremely long bodies**  
  - Enable truncation in A4.5 (e.g., 20–50k chars).  
- **Pandas dtype warnings**  
  - The notebook initializes critical series as `object` and casts explicitly to avoid newer pandas deprecations.

---

## 10) Handoff to the Privacy Module

This module outputs **non-anonymized** data for quick manual review and exploration. The Privacy Module then performs **pseudonymization and redaction** using **Hashlib or Faker** across:
- **Identity fields**: `sender/receiver/to_list/cc_list/bcc_list/message_id/thread_id`  
- **Text fields**: Replace PII-like patterns inside `subject/body_text/in_reply_to/references` (emails, URLs, IPs, phone numbers, card-like sequences, angle-bracket `<message-id>`).

> The Privacy Module outputs:  
> `messages_preprocessed_public.csv` (anonymized edgelist),  
> `messages_nlp_corpus_priv.csv` (anonymized & redacted NLP corpus),  
> `privacy_report.json` (redaction counts), and  
> `privacy_mapping.json` (**contains PII mappings → add to `.gitignore`**).

---

## 11) Design Notes

- The pipeline borrows proven practices from Enron-style email cleaning (timestamp normalization, header parsing, multi-source recipient extraction) and keeps **minimal-but-sufficient fields** for both SNA and NLP, consistent with your Final Concept.  
- When recipients are missing, edges are still constructed in a **transparent** order of confidence: column-based → body header → reply → subject adjacency → thread adjacency. Downstream, you can filter by `recipient_type` (e.g., analyze only `to/cc/bcc` as the primary network and treat others as robustness checks).

