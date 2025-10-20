# SNA Toolbox — Privacy Module (Final)

> This README documents the end‑to‑end **Preprocessing → Privacy** workflow used in the SNA toolbox.  
> It reflects the latest pipeline where manual name fixes can be folded back into `privacy_mapping.json` for deterministic behavior.

---

## Table of Contents
1. Purpose & Scope  
2. Repository Layout & Key Artifacts  
3. Environment Setup (Conda / pip)  
4. Inputs & Outputs  
5. How to Run in Jupyter (step‑by‑step cells)  
6. Privacy Strategy (emails, domains, person names)  
7. Performance Knobs  
8. Quality Assurance (auto + manual)  
9. Troubleshooting (FAQ)  
10. Collaboration & PR Hygiene  
11. Changelog Template  
12. Handy Snippets (micro‑tuning)

---

## 1) Purpose & Scope

- **Preprocessing Module**: clean the raw message dump into a standard schema that keeps NLP‑critical fields (including `body_text` / `body_raw`) and produces an edgelist for SNA.  
- **Privacy Module**: pseudonymize personally identifying info while **preserving analytical utility**. The process is deterministic (stable under a fixed `salt`) and auditable via `privacy_mapping.json`.

**Goals**
- Reproducibility: same plaintext → same pseudonym given the same `salt`.  
- Auditability: mappings stored in `privacy_mapping.json` (keep internal).  
- Control: preserve structure (timestamps, threads, relations, text length, etc.) while masking direct identifiers.

---

## 2) Repository Layout & Key Artifacts

```
project-root/
├─ notebooks/
│  ├─ Preprocessing.ipynb
│  └─ Privacy.ipynb                 ← this README focuses on this
├─ data/
│  ├─ messages-20250927T032800.csv  ← raw ingestion
│  ├─ messages_preprocessed_raw_ids.csv
│  ├─ messages_nlp_corpus.csv
│  ├─ messages_nlp_corpus_priv.csv  ← final pseudonymized corpus
│  ├─ postcheck_suspects.csv        ← post-redaction sampling for manual QA
│  ├─ privacy_mapping.json          ← mapping dicts (email/domain/person)
│  └─ privacy_secret.json           ← only contains the salt (handle securely)
├─ src/
│  └─ privacy_utils.py              ← optional: move notebook logic to library
└─ README.md / README_Privacy.md
```

---

## 3) Environment Setup (Conda / pip)

> **Recommendation:** use a fresh Conda env to avoid NumPy binary compatibility pitfalls.

### Option A — Conda (recommended)
```bash
conda create -n sna-privacy python=3.10 -y
conda activate sna-privacy
pip install pandas==2.1.4 numpy==1.26.4 faker==19.13.0
# Optional NER:
pip install spacy==3.7.5
python -m spacy download en_core_web_sm
```

### Option B — inside an existing Jupyter kernel (works but not ideal)
```python
# Run inside a notebook cell:
%pip install --upgrade pip setuptools wheel
%pip install numpy==1.26.4 pandas==2.1.4 faker
# Optional NER:
%pip install spacy==3.7.5
!python -m spacy download en_core_web_sm
```

> If you see “A module compiled against NumPy 1.x cannot run on 2.x”:  
> - pin `numpy==1.26.4` and `pandas==2.1.4`, then **Restart Kernel**.

---

## 4) Inputs & Outputs

- **Inputs**  
  - `messages_preprocessed_raw_ids.csv`: post‑preprocessing table with fields such as `sender/receiver/subject/body_text/body_raw/timestamp_utc`.  
  - or `messages_nlp_corpus.csv`: if you already consolidated an NLP‑friendly corpus.

- **Outputs**  
  - `messages_nlp_corpus_priv.csv`: in‑place (or alternative path) pseudonymized corpus.  
  - `privacy_mapping.json`: persistent mappings (`email` / `domain` / `person`).  
  - `privacy_secret.json`: holds `salt` (generated once).  
  - `postcheck_suspects.csv`: sample of possible residual person‑like strings for manual QA.

---

## 5) How to Run in Jupyter (step‑by‑step cells)

The notebook is split into small, timed cells so you can quickly identify where run‑time hotspots are.

1. **A10.0 – Config & utilities**  
   - Set data paths (e.g., under `data/`).  
   - Performance toggles: `BATCH_SIZE` (default 200), `SAMPLE_SCAN` (0 = full), `POSTCHECK_LIMIT`, etc.

2. **A10.1 – Load corpus/mapping & init Faker**  
   - If `privacy_secret.json` doesn’t exist, generate a `salt`.  
   - Faker uses seeded RNG so fake names are deterministic.

3. **A10.2 – Build first‑name counts**  
   - Guess full names from email local part (e.g., `phillip.allen` → “Phillip Allen”), used to safely replace **unique** first names.

4. **A10.3 – Mine PERSON‑like candidates (scan only)**  
   - Regex captures `First Last`, `Last, First`, `F. Last`.  
   - To dry‑run quickly, set `SAMPLE_SCAN` (e.g., 5000), then switch back to 0 for full run.

5. **A10.4 – Persist new candidates into `MAP['person']`**  
   - Generate deterministic fake name per candidate and save to `privacy_mapping.json`.  
   - (Optional) also persist unique first names (more aggressive; enable cautiously).

6. **A10.5 – Build variant→fake dictionary**  
   - Expand to several variants: `First Last` / `Last, First` / `F. Last` / `F Last`.

7. **A10.5.5 – Filter VMAP by corpus vocabulary (highly recommended)**  
   - Keep only keys whose **last token** actually appears in the corpus; this drastically reduces no‑hit regex work.

8. **A10.6 – Batch replacements (hot path)**  
   - Use the **A10.6_earlystop** variant: stop after N consecutive chunks with zero new hits.  
   - **Update target columns** to include subjects: `("body_text", "body_raw", "subject")`.

9. **A10.7 – Save artifacts**  
   - Safe writers (temp+replace) to avoid Windows file‑lock issues.

10. **A10.8 – Post‑check**  
    - Export `postcheck_suspects.csv` (default 150 rows) to drive manual QA and pattern/stoplist tweaks.

> You manually fixed some names: that’s fine. Please also add them to `MAP['person']` so future runs remain consistent.

---

## 6) Privacy Strategy (emails, domains, person names)

- **Emails**: `local@domain.tld` → `u_<stable_hash>@d_<stable_hash>.tld` (or a private pseudo domain).  
- **Domains**: map to stable pseudo domain identifiers (e.g., `d_abc123.local`) to avoid exposing org info.  
- **Person names**:  
  - **Roster‑driven + rule‑based expansion**: candidates from email locals, existing mapping, and free text scan.  
  - **Deterministic Faker**: per key (email/name) using `salt` → stable fake person.  
  - **Variants**: `First Last`, `Last, First`, `F. Last`, `F Last`, and optional unique first names.  
  - **Stoplist**: orgs/places/months/etc. in `STOP_PHRASES` to reduce false positives.  
  - **Optional NER**: if enabled (spaCy), catch non‑canonical formats; off by default to reduce deps.

---

## 7) Performance Knobs

- `SAMPLE_SCAN`: try `5000` for the first pass to build the mapping quickly; then set back to `0` for full corpus replacement.  
- `BATCH_SIZE`: regex alternation size (100–300). With many keys and short texts, 120–200 works well.  
- **A10.5.5**: filter by corpus vocabulary.  
- **A10.6_earlystop**: cut off long zero‑hit tails (e.g., `EARLY_STOP_AFTER=20`).

---

## 8) Quality Assurance (auto + manual)

- **Auto checks** (already in the notebook):  
  - `@enron.com` occurrences → should be **0**.  
  - **Any** email‑shaped strings → will remain due to pseudo emails; track volume by column.  
  - Known sensitive names (e.g., “Phillip Allen”) → verify no leaks across `subject` / `body_*`.  
  - `postcheck_suspects.csv` → export top N suspected person‑like fragments.

- **Manual sampling**:  
  - Inspect `postcheck_suspects.csv` and confirm entries are pseudonyms or non‑persons.  
  - If real names leak:  
    1) Append them to `MAP['person']`;  
    2) Adjust regex patterns or `STOP_PHRASES` if they’re orgs/places;  
    3) Re‑run **A10.5 → A10.6 → A10.7 → A10.8** only (no need to re‑scan earlier steps).

---

## 9) Troubleshooting (FAQ)

- **PermissionError when saving CSV**  
  - Close Excel/viewers; the notebook uses safe write with fallback renaming.

- **NumPy/Pandas binary incompatibility**  
  - Pin `numpy==1.26.4` + `pandas==2.1.4`; restart the kernel; use a fresh Conda env if possible.

- **spaCy model not found or extension conflicts**  
  - `pip install spacy==3.7.5` then `python -m spacy download en_core_web_sm`;  
  - Or **disable NER** and rely on roster+rules (covers the majority of cases).

- **Replacement is slow**  
  - Use `SAMPLE_SCAN` + **A10.5.5** (vocabulary filter) + **A10.6_earlystop**;  
  - Replace columns separately (e.g., `body_text` first, then `body_raw`, then `subject`).

---

## 10) Collaboration & PR Hygiene

- Branch naming: `feature/privacy-redaction`, `fix/subject-names`, `perf/early-stop`, etc.  
- Commit style (prefer English):  
  - `feat(privacy): add subject column to PERSON redaction`  
  - `perf(privacy): filter VMAP by corpus wordset to cut no-hit chunks`  
  - `fix(mapping): append manual name patches into MAP['person']`
- PR template (suggested)  
  - **Summary**: what/why.  
  - **Evidence**: runtime logs, replacement deltas, suspect samples.  
  - **Risk/Impact**: expected effects on NLP/SNA.  
  - **How to test**: minimal steps (A10.5.5 → A10.6_earlystop → A10.8).

---

## 11) Changelog Template

```
## [YYYY-MM-DD] vX.Y.Z
### Added
- Extend PERSON redaction to subject column
- A10.5.5 vocabulary filter; A10.6_earlystop logic

### Changed
- Expanded STOP_PHRASES (orgs/places)

### Fixed
- Manual patches for Naomi / Vishal Apte etc. added to MAP['person']

### Performance
- 10k rows: replacement stage reduced from ~1800s → ~500s (see PR logs for env/params)
```

---

## 12) Handy Snippets (micro‑tuning)

**Append a new leak to the mapping (deterministic fake)**
```python
import json, hashlib, secrets
from faker import Faker

MAP_FILE, SECRET_FILE = "data/privacy_mapping.json", "data/privacy_secret.json"
MAP = json.load(open(MAP_FILE, "r", encoding="utf-8"))
SALT = json.load(open(SECRET_FILE, "r", encoding="utf-8"))["salt"]

def fake_name(key: str, locale="en_US"):
    seed = int(hashlib.sha256((SALT + "|person|" + key).encode()).hexdigest(), 16) % (2**32)
    fk = Faker(locale); Faker.seed(seed)
    return fk.name()

for k in ["Naomi", "Jeff Shankman"]:
    if k not in MAP["person"]:
        MAP["person"][k] = fake_name(k)

json.dump(MAP, open(MAP_FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("Updated:", MAP_FILE)
```

**Expand stop phrases to avoid false positives**
```python
STOP_PHRASES.update({"credit suisse","new power","houston office","risk committee"})
```

---

**Contact / Ownership**: Privacy pipeline owners – please keep `privacy_secret.json` secure and rotate `salt` only with a controlled re‑run plan (rotation will change all pseudonyms).  
**Data retention**: follow your course/project policy and applicable privacy regulations.

