# Privacy Module — README (EN)

This module transforms **non-anonymized** preprocessing outputs into **privacy-safe artifacts** for analysis and sharing. It performs
1) **pseudonymization** of identifiers (Hashlib *or* Faker), and  
2) **redaction** of sensitive patterns inside free text (emails, URLs, IPs, phone numbers, card-like numbers, `<message-id>`).

The design is **deterministic** across runs (same input → same pseudonyms) and **schema-aligned** with your Final Concept.

---

## 1) Inputs & Outputs

**Inputs (non-anonymized)**
- `messages_preprocessed_raw_ids.csv` — edgelist for SNA (sender → receiver).
- `messages_nlp_corpus.csv` — NLP corpus (subject/body, etc.).

**Outputs (privacy-preserving)**
- `messages_preprocessed_public.csv` — anonymized edgelist.
- `messages_nlp_corpus_priv.csv` — anonymized & redacted NLP corpus.
- `privacy_report.json` — redaction counts and summary stats.
- `privacy_mapping.json` — mapping tables for deterministic replacements (**PII present → add to `.gitignore`**).
- `privacy_secret.json` — salt & metadata (**add to `.gitignore`**).

> The mapping and secret are required for deterministic behavior across sessions. Treat them as **confidential project artifacts**.

---

## 2) Methods

### 2.1 Pseudonymization engines
- **Hashlib (default, irreversible):**
  - Email → `U_<hash>@D_<hash>.example` (keeps an email-like shape)
  - Message ID → `MID_<hash>`
  - Thread ID → `TID_<hash>`
  - Pros: irreversible, compact; Cons: synthetic, not human-like.
- **Faker (deterministic synthetic):**
  - Email → `<username>@dom-<hash>.example`
  - Pros: human-like; Cons: still synthetic, but reversible only with mapping file (which you keep private).

Both modes are **deterministic** given the same `privacy_secret.json` (`salt`) and `privacy_mapping.json` (saved after each run).

### 2.2 Text redaction
Patterns detected and replaced inside `subject`, `body_text`, `in_reply_to`, `references`:
- **Emails** → replaced with your pseudonymized email (consistent with IDs)
- **URLs** → tokens like `URL_<hash>`
- **IP addresses** → `IP_<hash>`
- **Phone numbers** → `PHONE_<hash>` (conservative; avoids short numeric strings)
- **Card-like numbers (13–19 digits)** → `CARD_<hash>`
- **Angle-bracket message-ids** (`<...>`) → `<MID_<hash>>`

> **Note:** `body_raw` is kept by default for internal use; drop it before external sharing if required.

---

## 3) How to Run (Jupyter Notebook)

1) **Install deps** (once):
```bash
%pip install pandas faker
```

2) **Configure** (cell `A0`):
```python
EDGES_IN  = "messages_preprocessed_raw_ids.csv"
NLP_IN    = "messages_nlp_corpus.csv"

EDGES_OUT = "messages_preprocessed_public.csv"
NLP_OUT   = "messages_nlp_corpus_priv.csv"

REPORT_FILE = "privacy_report.json"
MAP_FILE    = "privacy_mapping.json"     # add to .gitignore
SECRET_FILE = "privacy_secret.json"      # add to .gitignore

PRIVACY_MODE = "hash"    # or "faker"
FAKER_LOCALE = "en_US"
```

3) **Run cells** `A1 → A8` as provided in the notebook (“Imports & patterns”, “Secrets & mapping”, helpers, redaction, load, transform, save).  
4) (Optional) **Sanity checks** (`A9`) to validate determinism and redaction counts.

---

## 4) Output Schemas

### 4.1 Edgelist — `messages_preprocessed_public.csv`
| Column         | Notes                                                                                  |
|----------------|----------------------------------------------------------------------------------------|
| message_id     | Pseudonymized `MID_<hash>`                                                             |
| thread_id      | Pseudonymized `TID_<hash>`                                                             |
| sender         | Pseudonymized email (`U_<hash>@D_<hash>.example` or Faker-based)                       |
| receiver       | Pseudonymized email                                                                    |
| recipient_type | One of: `to/cc/bcc` or fallback: `to(hdr)/cc(hdr)/bcc(hdr)/reply/…/subject_adjacent/thread_adjacent` |
| timestamp_utc  | UTC timestamp (unchanged)                                                              |
| channel        | Typically `email`                                                                       |
| weight         | Default `1`                                                                             |

### 4.2 NLP corpus — `messages_nlp_corpus_priv.csv`
| Column            | Notes                                                                |
|-------------------|----------------------------------------------------------------------|
| message_id        | Pseudonymized                                                        |
| thread_id         | Pseudonymized                                                        |
| timestamp_utc     | UTC timestamp                                                        |
| sender            | Pseudonymized                                                        |
| to_list/cc_list/bcc_list | Pseudonymized (semicolon-separated)                          |
| to_count/cc_count/bcc_count | Counts unchanged                                          |
| subject           | **Redacted** (PII patterns replaced)                                |
| body_raw          | **Not redacted** (keep internal; drop for external sharing)         |
| body_text         | **Redacted** (PII patterns replaced)                                |
| body_char_len     | Length of `body_text` (post-redaction)                              |
| body_token_est    | Token estimate for `body_text`                                      |
| in_reply_to       | **Redacted**                                                        |
| references        | **Redacted**                                                        |
| has_attachment    | Boolean                                                              |
| channel           | Typically `email`                                                    |

---

## 5) Governance & Security

- Add `privacy_mapping.json` and `privacy_secret.json` to **`.gitignore`** (and don’t share them outside the project).  
- To **rotate pseudonyms** (re-key), delete both files and rerun (new salt → new pseudonyms).  
- Keep **input files** in a secure area according to your data policy.  
- If you must share data externally, remove `body_raw` and re-check `privacy_report.json` for redaction coverage.

---

## 6) Quality Assurance

- **Determinism**: The same email/ID maps to the same pseudonym in *both* outputs.  
- **Coverage**: `privacy_report.json` shows counts for each redaction type (emails/URLs/IPs/phones/cards/mids).  
- **Integrity**: Row counts are preserved; timestamps unchanged; graph structure (`recipient_type`) remains analyzable.  
- **Sampling**: Compare a few rows pre/post (internally) to ensure replacements meet expectations.

---

## 7) Tuning & Extensions

- Switch engine: set `PRIVACY_MODE` to `"faker"` for human-like usernames (still deterministic).  
- Add patterns: extend the regex set for custom project-specific PII.  
- Stricter text policy: drop `body_raw` entirely at export time.  
- Domain-level grouping: replace domains with coarse categories like `internal` vs `external` if needed.

---

## 8) Troubleshooting

- **I need to change pseudonyms** → delete `privacy_secret.json` and `privacy_mapping.json` and rerun.  
- **Some numbers were over-redacted** → relax phone/card regex or add exceptions.  
- **URLs still appear** → confirm `http/https/www` patterns are present; extend regex if custom schemes exist.  
- **Performance** with very long bodies → acceptable for most corpora; consider truncation upstream in Preprocessing.

---

## 9) Compliance Notes

This module supports data minimization and purpose limitation by pseudonymizing direct identifiers and redacting common indirect identifiers within text. It **does not** guarantee full de-identification; residual disclosure risk depends on downstream use and context. Apply organizational controls (access, storage, retention) in addition to this technical layer.

---

## 10) Next Steps

- Proceed with SNA on `messages_preprocessed_public.csv` and NLP on `messages_nlp_corpus_priv.csv`.  
- Keep `privacy_report.json` for audits and reproducibility.

