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

## Lexical Architecture & Deferred Design Questions
- **Better Handling of Stub, Variant & Redirect Cards:** Beyond inlining target definitions for alternate spellings (e.g., `fleapit` → `flea pit`), think through a cleaner long-term model for Wiktionary stub entries (`alt-of`, `form-of`, `initialism`, `abbreviation`, `clipping`, archaic variants):
  - **Alias-folding:** Merge variant/inflection frequency and surface forms into the canonical target card while auto-mapping document imports to the canonical entry.
  - **Opt-in Abbreviations & Acronyms Deck:** Separate high-utility initialisms/acronyms (`GDP`, `RSVP`, `ETA`) into an optional domain rather than dropping them outright or letting them pollute general vocabulary.
- **Multi-Meaning Sense Clustering & Front-Face Disambiguation:** Long-term design for polysemous words:
  - **Merge closely related senses** onto a single card (e.g., *bottle* as a container + *bottle* as the quantity held by a bottle) and show the bare word on the front.
  - **Different Part of Speech (POS):** When a word's distinct meanings differ by POS (*book* noun vs. *book* verb), keep separate cards and show only a subtle POS cue (`noun` / `verb`) beneath the bare word on the front—no example sentence needed.
  - **Multiple distinct meaning clusters within the same POS:** (*bank* financial vs. *bank* river) Show a contextual example sentence on the front (with the target word highlighted) to disambiguate which meaning is being tested without giving the definition away.
  - **Open challenges to think through:** Ensuring reliable sense-cluster boundaries across diverse dictionaries, handling clusters whose Wiktionary senses lack clean example sentences, and avoiding example sentences that make the definition trivially guessable from context.
- **Idioms & Multi-Word Expressions (MWEs):** Leverage the 112,870 MWEs already in Brysbaert (2025) `Full_list_GPT4_familiarity_Multilex.xlsx` alongside Kaikki's `phrase`, `proverb`, phrasal verb, and open-compound entries:
  - **Cleaning & filtering:** Strip non-idiom noise from the MWE list (e.g., Bible chapters like `1 timothy`, calibers like `.22 caliber`, orgs like `4-h club`, and parenthetical templates like `(draw a) bead on`).
  - **Importance scoring:** Since `Multilex_Zipf` is `NA` for MWEs, design an alternative utility/frequency signal (or rank within an opt-in **"Idioms & Expressions"** category excluded from single-word placement).
  - **Document import matching:** Extend `importer.py` with phrase/n-gram matching (e.g., spaCy `PhraseMatcher` or Aho–Corasick) so imported books can surface unfamiliar idioms alongside single words.
