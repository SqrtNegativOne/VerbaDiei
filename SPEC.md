# VerbaDiei — Product & Technical Specification

> **Status:** Ready to build (local desktop/laptop application)
> **Archive:** Early exploratory notes remain in [VerbaDiei-design-notes.md](VerbaDiei-design-notes.md) for reference. Future/deferred work (web app port, live sync, production cards) is tracked in [TODO.md](TODO.md).

---

## 1. Overview & Product Principles

**VerbaDiei** is a calm, minimal English vocabulary trainer built for native and advanced non-native speakers who want to push their vocabulary past the beginner/intermediate ceiling.

### Core Principles
- **Open straight to the card:** Launching the app lands directly on the current flashcard—no dashboard, streak widgets, or "Start Studying" interstitials.
- **No guilt mechanics:** When due reviews exceed the daily budget, overflow is dropped silently. There is no backlog counter.
- **Adaptive, not static:** A mandatory first-run placement test estimates your vocabulary frontier, and every subsequent new card refines that estimate.
- **Python owns the brain, React owns the glass:** All scheduling, adaptive testing, queue logic, document parsing, and image caching live in a local Python backend; React is a thin, responsive presentation layer.
- **Local-first and self-contained:** Runs locally on your laptop with zero accounts, analytics, or cloud servers.

### User Flow
1. **First run → Placement test:** Mandatory adaptive test using normal flip-to-check flashcards (with optional post-flip pseudowords enabled by default) until the level estimate converges.
2. **Daily study → Unified queue:** Due FSRS reviews come first; remaining daily budget is filled with new cards—draining your staged Book/PDF/Domain queue first, then falling back to the general English priority distribution.
3. **Card interaction:** View front → recall → flip to reveal the dictionary entry over a blurred background image collage → grade via swipe or keyboard → FSRS updates, review appends to the log, and new-card outcomes update your level estimate.
4. **Session end:** When today's budget is met, show a calm *"Done for today"* screen with an optional *"Keep studying"* button.

---

## 2. System Architecture

VerbaDiei is packaged as a downloadable local application consisting of an offline catalog builder, a FastAPI backend, and a Vite + React + TypeScript frontend served on `localhost`.

```mermaid
flowchart LR
  subgraph Offline["Offline Pipeline (Python, runs in minutes)"]
    Sources["Ghent Prevalence + wordfreq + Kaikki JSONL + Wuggy"]
    Embed["GPU Embeddings (all-MiniLM-L6-v2)"]
    Sources --> Embed --> CatalogDB[("catalog.sqlite\n(read-only)")]
  end

  subgraph Runtime["Local App Runtime"]
    React["React + TS (Vite)\nThin UI Only"]
    API["FastAPI (Python)\npy-fsrs • IRT • Queue • Book Parser"]
    UserDB[("user.sqlite\n(append-only log & state)")]
    ImgCache[("image_cache/\n(local disk)")]
    Wikimedia["Wikimedia Commons\n(+ optional Pexels/Unsplash)"]

    React <-->|"JSON REST API"| API
    API --> CatalogDB
    API <--> UserDB
    API <--> ImgCache
    API -.->|"on-demand fetch"| Wikimedia
  end
```

### Key Architectural Choices
- **Python backend (`FastAPI` + `uvicorn`):** Owns 100% of core logic (`py-fsrs` FSRS-6 scheduler, Bayesian IRT engine, queue & neighbor filter, PDF/TXT/EPUB ingestion, Wiktionary lemmatizer, and on-demand background image fetcher/cache).
- **Thin React frontend (`React` + `TypeScript` + `Vite`):** Renders cards, swipe/drag animations, keyboard shortcuts, and subtle corner drawers (Settings, Book/Domain Import, Undo). Contains no scheduling or ranking math.
- **Two-database SQLite split:**
  - `catalog.sqlite` (read-only): Reproducible static dictionary, prevalence/frequency scores, sense clusters, near-synonym graph, inflection lookup table, Wiktionary topics, and Wuggy pseudoword lures. Can be rebuilt or upgraded without touching user progress.
  - `user.sqlite` (mutable): Append-only `review_log`, placement history, `theta` posterior grid, `settings`, and `staged_queue` (imported books/PDFs/domains). Supports one-click JSON export and import for backups.

---

## 3. Word Catalog & Offline Data Pipeline

The catalog is **English-only** and built by a repeatable Python pipeline that runs in a few minutes on a laptop GPU (e.g., RTX 4050, ~5–6 GB VRAM).

### 3.1 Data Sources & Licensing
| Data | Source | Notes / License |
|---|---|---|
| **Prevalence (difficulty)** | Ghent English Word Prevalence Norms (Brysbaert et al., 2019) | 61,858 English lemmas on a probit z-score scale (mean `+1.14`, SD `1.00`, range `-2.11` to `+2.58`). |
| **Frequency (importance)** | `wordfreq` (Zipf scale) | Frozen ~2021 pre-LLM human English snapshot; log frequency per billion words. |
| **Dictionary entries** | Kaikki.org pre-parsed English Wiktionary JSONL | Provides `word`, `pos`, `etymology_number`, `senses` (`glosses`, `examples`, `topics`, `tags`, `synonyms`, `form_of`/`alt_of`), and IPA. **CC BY-SA** (retain attribution). |
| **Pseudowords** | `wuggy` (`orthographic_english` plugin) | Offline generation of level-matched non-words for placement. |

### 3.2 Catalog Scope & Filtering
There is **no arbitrary word-count cap** (such as 30,000); catalog size is determined strictly by the data filters:
1. **Prevalence cutoff:** Keep lemmas with Ghent prevalence `z > -1.0` (known by ≥ ~16% of native speakers; tunable in pipeline config).
2. **Granularity:** Key entries by **(lemma, part of speech)**.
3. **Proper noun removal:** Exclude proper nouns (`pos == "name"` / capitalized-only proper entries).
4. **Derived-form exclusion:** Exclude transparent regular derivatives (e.g., `-ly`, `-ness`, `-ity`, `-er`, `-ment` such as *quizzically*) whenever the base lemma is already in the catalog and Wiktionary marks the derivative as a transparent `form_of` / regular derivation without a distinct idiomatic sense.
5. **Expected yield:** Out of 61,858 Ghent lemmas, ~58k–60k pass `z > -1.0`, landing around **~35,000–45,000 distinct lemma+POS entries** after filtering (plus extra cards where words split across unrelated etymologies or distant sense clusters).

### 3.3 Sense Clustering (Wiktionary Structure + GPU Embeddings — No LLM)
Homographs and polysemous words are handled in a fast, deterministic 3-stage pipeline:
1. **Hard split by etymology (`etymology_number`):** Unrelated homographs (*bank* = river edge vs. *bank* = financial institution) live in separate Wiktionary etymology sections and always become separate cards.
2. **Free pre-merge via nested sub-glosses:** Within a single etymology + POS, Kaikki's `glosses` array preserves Wiktionary's parent/child bullet nesting. Sub-glosses under the same parent gloss automatically stay in the same cluster.
3. **GPU embedding merge (`all-MiniLM-L6-v2`):** For any etymology + POS with multiple remaining top-level senses, embed each sense string (`"<lemma> (<pos>): <gloss>"`) on GPU (takes under a minute for the entire catalog) and agglomeratively merge pairs whose cosine similarity exceeds `SENSE_MERGE_THRESHOLD` (e.g., `0.65`), capping clusters at **3–4 senses**.
   - Sense ordering preserves Wiktionary's primary-first order.
   - **Staged unlocking:** Only Cluster 1 (the primary cluster) of a lemma enters the candidate pool initially. Distant clusters of the same lemma unlock as separate cards once Cluster 1 reaches **~21 days of FSRS stability** (tunable).

### 3.4 Near-Synonym Neighbor Graph
Reusing the exact same `all-MiniLM-L6-v2` embeddings from Section 3.3:
1. Compute cosine similarity across cards in chunks (~2,000 rows per batch in NumPy/PyTorch—never materializing the full $N \times N$ matrix) and keep the top $k \approx 10$ neighbors above `NEIGHBOR_SIM_THRESHOLD`.
2. Union with Wiktionary's explicit `synonyms` lists as hard edges.
3. Store as a compact adjacency table in `catalog.sqlite`.

*(Embeddings also capture close antonyms and co-hyponyms, which likewise cause cross-association interference and are fine to separate.)*

### 3.5 Pipeline Steps Summary
1. Join Ghent prevalence norms and `wordfreq` Zipf scores by lemma; apply `z > -1.0`, proper-noun, and transparent-derivative filters.
2. Stream Kaikki English JSONL to extract senses, nested glosses, IPA, examples, sense-level `topics`, `synonyms`, `etymology_number`, and an **inflection-to-lemma lookup table** (used by Book/PDF import).
3. Embed all top-level glosses once on GPU with `all-MiniLM-L6-v2`; build sense clusters and the near-synonym adjacency table.
4. Generate Wuggy pseudoword lures across prevalence bands; filter out any real words, foreign/offensive strings, or low-plausibility artifacts.
5. Write and index `catalog.sqlite`.

---

## 4. Placement Test (Bayesian IRT)

### 4.1 UX & Rules
- **Mandatory on first open** (cannot be skipped) and **retakable anytime** from Settings.
- **No item cap:** Continues until the posterior uncertainty drops below the convergence threshold (`POSTERIOR_SD_THRESHOLD`).
- **Normal flashcard feel:** Displays a real word on the front → user recalls → flips to inspect the real dictionary entry (giving immediate feedback) → grades using the active grading controls.
- **FSRS carryover:** Words graded `Again` during placement enter your FSRS learning queue immediately so you learn what you missed. Words graded `Good` or `Easy` are recorded as known and do not clutter initial reviews.

### 4.2 Adaptive IRT Model
Symbols:
- $\theta$: user vocabulary level, tracked as a discrete probability distribution over a **200-point grid** with a single broad initial prior.
- $d_w$: word difficulty, seeded from Ghent prevalence as $d_w = -z_w$ (rescaled).
- $\tau$: logistic scale parameter; $g$: guess/false-alarm floor; $s$: slip ceiling; $\sigma$: logistic sigmoid.

Observed pass probability for real word $w$:
$$P(\text{pass} \mid w, \theta) = g + (1 - g - s)\,\sigma\!\left(\frac{\theta - d_w}{\tau}\right)$$

Latent probability the user actually knows word $w$ (used for new-card ranking):
$$P(\text{know} \mid w, \theta) = \sigma\!\left(\frac{\theta - d_w}{\tau}\right)$$

- **Posterior update:** After each real card outcome $a$, update $\text{post}(\theta) \propto \text{prior}(\theta) \cdot L(a \mid \theta)$ and renormalize:
  - `Good` / `Easy` $\rightarrow L = P(\text{pass} \mid w, \theta)$
  - `Again` $\rightarrow L = 1 - P(\text{pass} \mid w, \theta)$
  - `Hard` (when 4-button mode is active) $\rightarrow$ soft partial evidence (e.g., weighted midpoint between pass and fail) without treating it as a failure in FSRS.
- **Next-item selection:** Choose the unused real word minimizing expected posterior entropy (in practice, a word near $P(\text{know}) \approx 0.50$ under the current posterior).
- **Continuous calibration:** After placement completes, every new card introduced during regular study continues feeding this same posterior so $\theta$ tracks your growth over time.

### 4.3 Post-Flip Pseudowords (Settings Toggle, ON by Default)
- Toggleable in Settings (**ON by default**).
- When enabled, ~20–25% of placement items are level-matched Wuggy pseudowords drawn from a prevalence band slightly above the user's current $\hat{\theta}$.
- **Post-flip reveal:** Flipping a pseudoword reveals: *"Not a real English word (pseudoword) — did you think you knew it?"* with two honest buttons:
  - **Yes, fooled me** $\rightarrow$ increments the false-alarm count, updating $g$ via a regularized Beta prior so overclaiming does not inflate $\theta$.
  - **No, didn't know it** $\rightarrow$ correct rejection.
- Pseudowords are never added to FSRS.

---

## 5. Scheduling, Grading & Daily Budgets

### 5.1 Grading Modes
All three grading modes are selectable in Settings:

| Mode | Default? | Controls (Swipe / Keys) | FSRS Rating Mapping |
|---|---|---|---|
| **2-button (Pass / Fail)** | **Default** | Left / `←` = Again; Right / `→` = Good | `Again`, `Good` |
| **3-button** | Optional | Left / `←` = Again; Right / `→` = Good; Up / `↑` = Easy | `Again`, `Good`, `Easy` |
| **4-button** | Optional | Left / `←` = Again; Right / `→` = Good; Up / `↑` = Easy; Down / `↓` = Hard | `Again`, `Hard`, `Good`, `Easy` |

*(Research note: FSRS optimizes on binary recall/lapse; 2-button Pass/Fail minimizes human grading noise and prevents misusing `Hard` as a fail, while 3- and 4-button modes remain available for users who want `Easy` to dismiss known words quickly or `Hard` as a strict pass.)*

### 5.2 FSRS & Separation of Retention vs. Importance
- Powered by **`py-fsrs`** (FSRS-6).
- **Desired Retention:** Single global setting (default **`0.90`**, configurable in Settings). Controls how tightly FSRS schedules cards you are actively learning.
- **Word Importance:** Completely separate from Desired Retention. Derived from frequency weight $\text{weight}(f_w)$ (e.g., damped frequency $f_w^\alpha$ or Zipf score) and used **only** for:
  1. Ranking general-English new cards (Section 6.2), and
  2. Ordering due reviews when daily volume exceeds your budget: sort by $(1 - R) \times \text{importance}$ descending, so valuable cards closest to being forgotten come first.

### 5.3 Daily Budget Modes
All three modes share one scheduler loop: **due reviews come first**, and **new cards fill whatever budget remains**.

| Mode | Unit | Behavior |
|---|---|---|
| **New words / day** | Count of new cards | Due reviews are uncapped; stops after $N$ new cards are introduced. *(Settings UI notes that steady-state daily reviews settle at several times the new-card count.)* |
| **Total cards / day** | Total reviews + new | Fixed daily card cap. New cards fill any slack remaining after due reviews. |
| **Minutes / day** | Minutes | Estimates seconds per card via a moving average of your own review durations (maintaining a separate, higher estimate for new cards) and fills the time budget. |

- **Overload handling:** Excess due cards beyond the budget are silently deferred to future days; no backlog count is displayed.
- **Append-only review log:** Every grade writes `(id, card_id, timestamp, rating, duration_ms, source)` to `review_log` in `user.sqlite`. FSRS card states are deterministically rebuilt from the log (enabling safe Undo, easy algorithm upgrades, and clean JSON backup/restore).

---

## 6. New-Card Selection, Book/PDF/Domain Queue & Neighbor Filter

### 6.1 Two-Stage New-Card Pipeline
Whenever the scheduler needs a new card:
1. **Staged New-Card Queue (first):** If you have enqueued words from an imported Book, PDF, or Domain, draw the next eligible unstudied card from the staged queue.
2. **General English Distribution (fallback):** Once the staged queue is empty, sample from the general catalog using the priority formula below.

### 6.2 General English Priority Formula
$$\text{priority}(w) = \text{weight}(f_w) \cdot \bigl(1 - P(\text{know} \mid w, \theta)\bigr)$$

- Automatically suppresses both ultra-common words ($P(\text{know}) \approx 1$) and ultra-obscure jargon ($\text{weight}(f_w) \approx 0$).
- Shifts upward automatically as $\theta$ increases.
- Sampled from the top candidates via **temperature-controlled softmax** rather than rigid top-1 sorting so sessions feel natural.

### 6.3 Book, PDF & Domain Import Mode
- **Built-in Domains:** Powered directly by Kaikki/Wiktionary's sense-level `topics` tags (e.g., *law*, *medicine*, *philosophy*, *computing*). Selecting a domain scores its unknown lemmas against your current $\theta$ and lets you enqueue them into the staged queue.
- **Uploaded Documents (PDF / TXT / EPUB):**
  1. Python extracts text locally (`pymupdf` for PDF, lightweight parsers for EPUB/TXT).
  2. Tokenizes and lemmatizes using the Wiktionary inflection-to-lemma lookup table in `catalog.sqlite`; drops proper nouns and already-known/studied words.
  3. Computes running-word coverage and previews it before enqueueing: *"You know ~93% of this text's running words; adding these 150 words brings you to 97%."*
  4. User picks a **target coverage %** (e.g., 95–98%) or an explicit **word count**, and chooses ranking by:
     - **`count_in_text * (1 - P(know))`** (default), or
     - **Keyness** (over-representation relative to general English `wordfreq`).
  5. Selected words are pushed onto `staged_queue` tagged with their `source_id`.
- **Queue management:** In the Import drawer, users can inspect remaining unstudied words per source and **remove/clear** any book or domain from the staged queue at any time. All already-introduced words continue reviewing normally in the single unified FSRS pool.

### 6.4 Simple Adjacent-Card Neighbor Filter
To avoid back-to-back near-synonym confusion without over-engineering:
- When picking the next card (review or new), check if it is in the **neighbor set** of—or shares the **same lemma** as—the **immediately preceding card**.
- If so, defer it behind the first non-similar eligible candidate in the queue.
- If no non-similar candidate exists, give up and show it anyway.

---

## 7. Card & UI Design

### 7.1 Layout & Controls
- **Calm, minimal surface:** Opens straight to the active flashcard. No eyebrow labels, counters, or dashboard chrome.
- **Subtle corner controls:** Unobtrusive icons (plus keyboard shortcuts) for **Settings**, **Import (Book / PDF / Domain)**, and **Undo last swipe** (`Z`).
- **Interactions:**
  - Tap card or press `Space` to flip.
  - Drag/swipe card (touch or mouse) or press arrow keys to grade.
  - During drag, display a subtle color wash, the grade label, and FSRS's predicted next interval (e.g., `"4d"`); commit only past a distance threshold.
  - **"Done for today":** Calm completion screen once the daily budget finishes, with a single unobtrusive **"Keep studying"** button.

### 7.2 Card Front
- **Single-sense cards (and initial reviews of multi-sense cards):** Just the bare word.
- **Multi-sense cluster cards:** After initial reviews, display the word **highlighted inside a short Wiktionary example sentence** rotated across senses in the cluster so every sense in the cluster is actively tested (falling back to bare word if a sense lacks an example sentence).

### 7.3 Card Back & Background Images (On Flip Only)
- **Background image collage (flip-only):** Behind the card back, render a blurred image collage topped with a dark scrim so dictionary text stays effortlessly readable.
  - **On-demand fetch + local disk cache:** When a card is queued/viewed, the Python backend fetches candidate images on-demand from **Wikimedia Commons** (free, no API key required; optional Pexels/Unsplash providers via `.env`) and caches thumbnails locally in `image_cache/`.
  - **No concreteness filter:** Attempt image lookup for all words; fall back gracefully to a calm gradient if offline or if no images are returned.
- **Dictionary layout:** Dense, crisp dictionary entry showing IPA/pronunciation, definitions grouped by part of speech (**top 3–4 senses expanded**, remaining senses collapsed behind a tap), and example sentences.

### 7.4 Settings Panel
- **Daily budget mode & target:** New words/day, Total cards/day, or Minutes/day.
- **Desired retention:** Slider/input (default `0.90`).
- **Grading buttons:** 2-button Pass/Fail (default), 3-button (`Again/Good/Easy`), or 4-button (`Again/Hard/Good/Easy`).
- **Placement pseudowords:** Toggle (default ON).
- **Actions:** Retake placement test; Export user data (JSON); Import user data (JSON).

---

## 8. Data Schema & API Contract

### 8.1 `catalog.sqlite` (Read-Only)
- `cards (card_id, lemma, pos, etymology_num, cluster_idx, prevalence_z, zipf, importance, ipa, unlock_after_card_id)`
- `senses (sense_id, card_id, sense_order, parent_gloss, gloss, example_sentence, tags_json)`
- `card_topics (card_id, topic)` — indexed on `topic` for built-in domains
- `neighbors (card_id, neighbor_card_id, similarity, is_wiktionary_syn)` — indexed on `card_id`
- `inflections (form, lemma)` — indexed on `form` for fast offline Book/PDF lemmatization
- `pseudowords (lure_id, word, source_lemma, prevalence_z)` — indexed on `prevalence_z`

### 8.2 `user.sqlite` (Mutable)
- `review_log (id, card_id, reviewed_at, rating, duration_ms, context)` — append-only (`context`: `'placement' | 'study'`)
- `theta_state (id, grid_json, posterior_json, guess_g, false_alarms, pseudowords_seen, placement_complete, updated_at)`
- `settings (key, value_json)`
- `import_sources (source_id, name, source_type, created_at, stats_json)`
- `staged_queue (id, source_id, card_id, rank_score, position, status)` — `status`: `'queued' | 'introduced' | 'removed'`

### 8.3 FastAPI Endpoints (Local)
- `GET /api/next-card` — Returns placement card (if incomplete), next due review, next new card (staged queue → general priority), or `{ status: "done_for_today" }` (supports `?extra=true` for *"Keep studying"*). Includes pre-computed FSRS interval previews for active grading buttons and cached background image URLs.
- `POST /api/grade` — Records a real-card rating (updates `review_log`, FSRS state, and `theta` posterior) or a post-flip pseudoword response (updates `g`).
- `POST /api/undo` — Reverts the most recent `review_log` entry and recomputes affected card/posterior state.
- `POST /api/placement/retake` — Resets placement state to restart the adaptive test.
- `GET /api/images/{card_id}` — Serves locally cached background thumbnails (triggering on-demand fetch on cache miss).
- `POST /api/import/preview` — Accepts uploaded PDF/TXT/EPUB or selected Wiktionary `topic`; returns coverage curve and ranked unknown candidates.
- `POST /api/import/commit` — Enqueues selected candidates into `staged_queue`.
- `GET /api/import/sources` & `DELETE /api/import/sources/{source_id}` — Lists or clears remaining queued words for an imported source.
- `GET /api/settings` & `PATCH /api/settings` — Reads/updates user settings.
- `GET /api/export` & `POST /api/import-backup` — Full JSON backup/restore of `user.sqlite`.

---

## 9. Tunable Parameters

| Parameter | Default / Starting Value | Subsystem |
|---|---|---|
| Prevalence cutoff (`z_min`) | `-1.0` (~16% population known) | Catalog pipeline |
| Sense merge cosine threshold / max senses per cluster | `~0.65` / `3–4` senses | Sense clustering |
| Distant sense-cluster unlock stability | `21 days` | Multi-sense unlock |
| Neighbor similarity threshold / max neighbors $k$ | Tuned by inspection / `10` | Neighbor graph |
| IRT scale $\tau$, slip $s$, initial guess $g$, Beta prior on $g$ | Tuned via simulation/use | Placement IRT |
| Placement stopping threshold (posterior SD) | Tuned to converge cleanly | Placement IRT |
| Pseudoword share (when enabled) | `20–25%` | Placement IRT |
| Frequency importance damping $\alpha$, softmax temperature | `0 < α ≤ 1`, tuned | New-card priority |
| Global desired retention | `0.90` | FSRS scheduling |
| Book/PDF default coverage target | `95–98%` | Book/PDF import |

---

## 10. Suggested Build Order

1. **Offline catalog pipeline:** Build `catalog.sqlite` from Ghent prevalence + `wordfreq` + Kaikki JSONL + GPU `all-MiniLM-L6-v2` (sense clusters + neighbor graph) + Wuggy lures.
2. **Core Python engine:** `user.sqlite` schema, `py-fsrs` replay from `review_log`, placement IRT + post-flip pseudowords, daily budget scheduler, general priority sampling, and adjacent-card neighbor filter.
3. **Minimal React card UI:** Open-to-card view, flip animation, swipe + keyboard grading with interval preview, Undo, Settings drawer, and *"Done for today"* state.
4. **Background image fetcher & cache:** On-demand Wikimedia Commons (+ optional Pexels/Unsplash) download/cache in Python + blurred collage & dark scrim on card back.
5. **Book, PDF & Domain import:** Local `pymupdf`/EPUB/TXT parser, coverage preview, `staged_queue` management, and Wiktionary `topics` domain picker.
6. **JSON backup export/import** & polish.

---

## 11. References

- **Ghent Word Prevalence Norms:** Brysbaert et al. (2019), *Word prevalence norms for 62,000 English lemmas* — https://link.springer.com/10.3758/s13428-018-1077-9
- **Vocabulary Size:** Brysbaert et al. (2016), *How many words do we know?* — https://pmc.ncbi.nlm.nih.gov/articles/PMC4965448
- **Wiktionary / Kaikki JSONL:** https://kaikki.org/dictionary/rawdata.html
- **FSRS (`py-fsrs`):** https://github.com/open-spaced-repetition/py-fsrs
- **Wuggy Pseudoword Generator:** https://github.com/WuggyCode/wuggy
