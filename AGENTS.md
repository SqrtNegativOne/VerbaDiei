# AGENTS.md — VerbaDiei Contributor & Agent Guide

This file is the working reference for AI agents and contributors modifying **VerbaDiei**, a local-first English vocabulary trainer built around Bayesian IRT calibration, deterministic FSRS-6 spaced repetition, semantic sense clustering, and document/domain coverage imports.

Read [SPEC.md](SPEC.md) for product requirements and [ALGORITHMS.md](ALGORITHMS.md) for the exact mathematical models behind every stage.

---

## 1. Repository Layout

```text
VerbaDiei/
├── SPEC.md                          # Product & technical specification
├── ALGORITHMS.md                    # Mathematical models & algorithmic reference
├── TODO.md                          # Deferred / post-MVP roadmap items
├── pyproject.toml                   # Python package & uv dependency definitions
├── scripts/
│   └── run_dev.py                   # Starts FastAPI + serves compiled frontend/dist
├── backend/verbadiei/
│   ├── config.py                    # AppConfig + env overrides (single source of truth)
│   ├── db/
│   │   ├── catalog_schema.py        # Read-only CatalogDB (RLock-guarded, URI mode=ro)
│   │   ├── user_schema.py           # WAL-mode UserDB (RLock-guarded, append-only review_log)
│   │   └── seed_catalog.py          # Deterministic 215-card catalog for dev/tests
│   ├── engine/
│   │   ├── irt.py                   # 200-pt discrete Bayesian IRT, branch-and-bound MI, Beta guess_g
│   │   ├── fsrs_replay.py           # Deterministic FSRS-6 replay & interval previews
│   │   ├── scheduler.py             # StudyEngine orchestrating placement, daily study, Undo
│   │   └── backup.py                # Schema-v1 JSON export/import with strict validation
│   ├── services/
│   │   ├── images.py                # On-demand Wikimedia/Pexels/Unsplash thumbnail cache
│   │   └── importer.py              # PDF/EPUB/TXT/Topic parser, lemmatizer & coverage curves
│   └── api/
│       ├── app.py                   # FastAPI routes + SPA static serving
│       ├── deps.py                  # AppContainer lifecycle + auto-seed fallback
│       └── schemas.py               # Pydantic v2 request/response models
├── pipeline/
│   ├── config.py                    # Offline pipeline constants & source URLs
│   ├── sources.py                   # Ghent norms, wordfreq Zipf, Kaikki streaming, pseudowords
│   ├── clustering.py                # 3-stage sense clustering & chunked neighbor graph
│   └── build_catalog.py             # End-to-end offline builder writing data/catalog.sqlite
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  # Main stage, shortcuts, drawers, progress HUD
│   │   ├── api/client.ts            # Typed fetch wrapper for /api/*
│   │   ├── types/api.ts             # TypeScript API contracts (keep synced with schemas.py)
│   │   ├── styles.css               # Warm dark editorial theme, 3D flip & drag physics
│   │   └── components/              # Flashcard, CardBack, PseudowordCard, OnboardingSlider, Drawers
│   └── dist/                        # Compiled SPA bundle served by FastAPI
├── tests/
│   ├── backend/                     # Unit & API E2E tests (pytest)
│   └── pipeline/                    # Offline pipeline tests (pytest)
├── data/                            # GITIGNORED runtime DBs (catalog.sqlite, user.sqlite, raw/)
└── image_cache/                     # GITIGNORED local thumbnail cache
```

---

## 2. Core Architectural Invariants (Do Not Violate)

1. **Backend owns all domain logic:** Scheduling, FSRS replay, IRT math, neighbor deferral, import lemmatization, and image caching belong exclusively in `backend/verbadiei/`. The frontend in `frontend/src/` must remain a thin, stateless UI over `/api/*`.
2. **Event-sourced determinism:**
   - Never mutate FSRS card states directly in SQLite; always reconstruct from the append-only `review_log` via `replay_all_cards()` with `enable_fuzzing=False` and UTC-aware datetimes.
   - Redo (`redo_last()`, persisted `redo_stack`) must re-apply undone events via `grade_card`/`grade_pseudoword` with their original timestamps; any new grade clears the stack.
   - Never break deterministic Undo: IRT state must always remain reconstructible via `replay_theta_from_history()` from the placement epoch's initial prior (`placement_prior` / `placement_baseline_theta`).
3. **IRT sign convention:** Difficulty is $d_w = -\text{prevalence\_z}(w)$. Higher $\theta$ means stronger vocabulary (knows rarer / more-negative `prevalence_z` words). Pseudowords target $z_{\text{target}} = -(\hat{\theta} + 0.5)$.
4. **Thread-safe SQLite access:** FastAPI runs sync routes in a threadpool alongside async routes. All queries, transactions, and `close()` calls in `CatalogDB` and `UserDB` must hold `self._lock` (`threading.RLock`). `CatalogDB` opens read-only via `Path.resolve().as_uri() + "?mode=ro"` (safe for paths containing `#` or spaces).
5. **URL-encode `card_id`:** Card IDs contain `#` (e.g. `bank#noun#e2#c1`). Always percent-encode (`quote(card_id, safe='')` in Python, `encodeURIComponent` in TS) in URL paths so browsers don't truncate at `#`.
6. **Flip-only images:** Background image collages must never be revealed on the front of a flashcard. Always pass empty images until `isFlipped` is true, and keep image fetches non-blocking with graceful offline fallback.
7. **Never commit runtime/cache files:** `data/`, `image_cache/`, `.env`, `node_modules/`, and `.venv/` are gitignored and must stay untracked.

---

## 3. Development & Verification Commands

### Backend & Full-Stack Dev Server
```bash
# Run FastAPI + compiled frontend/dist on http://127.0.0.1:8000
uv run python scripts/run_dev.py

# Run full backend + pipeline test suite (uses isolated tmp_path & deterministic seed catalog)
uv run pytest -q
```

### Frontend (Vite + React + TypeScript)
```bash
cd frontend
npm install          # only when package.json changes
npx tsc --noEmit     # strict TypeScript check
npm run build        # compiles frontend/dist/ served by FastAPI
npm run dev          # optional HMR dev server (proxies /api -> 127.0.0.1:8000)
```

### Offline Catalog Pipeline (Full ~96k-Card Build)
Requires `sentence-transformers`, `torch` (CUDA recommended), `wordfreq`, and `openpyxl`:
```bash
# Note: on this workstation, data/pipeline_venv reuses system PyTorch CUDA
data/pipeline_venv/Scripts/python.exe -m pipeline.build_catalog \
  --ghent data/raw/English_Word_Prevalences.xlsx \
  --kaikki data/raw/kaikki.org-dictionary-English.jsonl.gz \
  --output data/catalog.sqlite \
  --verbose
```

---

## 4. Environment Variables (`.env`)

Loaded automatically via `load_config()` in `backend/verbadiei/config.py`:
- `VERBADIEI_DATA_DIR`, `VERBADIEI_CATALOG_DB`, `VERBADIEI_USER_DB`, `VERBADIEI_IMAGE_CACHE_DIR` — override storage paths.
- `VERBADIEI_USER_AGENT` — custom Wikimedia Commons User-Agent with contact URL/email (Wikimedia rejects anonymous UAs with HTTP 403).
- `PEXELS_API_KEY`, `UNSPLASH_ACCESS_KEY` — optional extra image providers.

---

## 5. Testing & Change Checklist

Before finishing any change:
1. If you modified `backend/verbadiei/api/schemas.py`, update `frontend/src/types/api.ts` and `frontend/src/api/client.ts` to match.
2. If you modified `frontend/src/`, run `cd frontend && npm run build` so `frontend/dist/` stays current for `scripts/run_dev.py`.
3. Never write tests that hit live remote networks (mock `httpx.AsyncClient` with `httpx.MockTransport` in `ImageService` tests).
4. Run `uv run pytest -q` and ensure all tests pass with zero regressions.
5. Update `ALGORITHMS.md` / `SPEC.md` if you change algorithm formulas or default tunables in `config.py`.
