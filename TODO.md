# VerbaDiei — Deferred Ideas & Future TODOs

Items deliberately kept out of [SPEC.md](SPEC.md) for now so the initial downloadable Python + React app stays focused and fast to experiment with.

---

## Future Web App & Cross-Device Sync
- **Static PWA / Web Deployment:** Port scheduling (`ts-fsrs`), IRT posterior, queue builder, and client-side PDF parsing (`pdf.js`) to run in desktop & mobile browsers (or host a lightweight backend), handling iOS Safari's 7-day script-storage eviction (Add to Home Screen prompt + `navigator.storage.persist()` + backups).
- **Live Cross-Device Sync:** Sync the append-only `review_log` (conflict-free union merge) plus settings/theta across devices. Candidate sync adapters:
  - **atproto Spaces** (single-member private space + optional client-side WebCrypto passphrase encryption + custom lexicon for batched session records),
  - **Supabase / Firebase** (lowest implementation friction if a vendor account system is acceptable), or
  - **Syncthing** (for syncing exported backup files on desktop/Android).

## Card Types & Learning Mechanics
- **Production / Cloze Cards:** Definition-to-word or cloze-sentence recall (needs disambiguation so multiple valid synonyms don't make prompts feel awkward).
- **Automatic Leech-Splitting for Multi-Sense Cards:** Track per-sense lapses within a cluster and automatically split a repeatedly failing sense into its own standalone card.
- **Per-Card Desired Retention:** Optionally map word importance onto per-card FSRS retention targets (e.g., `0.80` for obscure words up to `0.92` for high-frequency words) instead of a single global setting.
- **Per-User FSRS Parameter Optimization:** Periodically re-fit FSRS weights from the user's own `review_log` once enough review history accumulates.

## Catalog, Queue & Visual Polish
- **Dispersion-Adjusted Frequency:** Incorporate SUBTLEX-US contextual diversity (`CDcount`) so widely dispersed words rank above bursty domain-specific words in the general English distribution.
- **Concreteness Filter for Background Images:** Add Brysbaert concreteness norms (~40k words) to fall back to gradients for abstract words if stock/Wikimedia photos feel distracting or noisy.
- **Stricter Near-Synonym Spacing:** Upgrade the simple adjacent-card neighbor filter to a ring buffer of the last `K` reviews and/or exclude neighbors of "young" cards (low FSRS stability or recently introduced) if semantic interference shows up in practice.
- **Public-Domain Book Library:** Bundle or link curated Project Gutenberg books directly inside the Import drawer.
