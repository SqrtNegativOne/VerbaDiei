# VerbaDiei: Algorithms, Mathematical Models & System Architecture

> **Scope:** A technical monograph bridging the mathematical models (psychometrics, information theory, spaced repetition, lexical semantics) and their exact implementations across the VerbaDiei codebase.
>
> **Empirical Catalog Baseline:** Built on an NVIDIA GeForce RTX 4050 Laptop GPU from Ghent English Word Prevalence norms (Brysbaert et al., 2019) and the Kaikki English Wiktionary extract: **54,527 distinct lemmas**, **96,041 cards** (`77,895` primary + `18,146` staged secondary sense clusters), **196,329 senses**, **589,671 neighbor edges**, **147,221 inflections**, **121,395 card-topic tags** (`635` domains), and **700 level-matched pseudowords**.

---

## 1. Architectural Overview

VerbaDiei separates **heavy offline lexical construction** from **deterministic, local-first runtime inference**. All scheduling, Bayesian ability estimation, document analysis, and media caching live in Python; the browser client is a stateless presentation surface over a local REST API.

```mermaid
flowchart LR
    subgraph Offline["Stage 1: Offline Catalog Pipeline (GPU/CPU)"]
        G["Ghent Prevalence Norms<br/>(prevalence_z > -1.0)"]
        K["Kaikki English Wiktionary<br/>(.jsonl.gz)"]
        W["wordfreq Zipf Norms"]
        E["3-Stage Sense Clustering<br/>(all-MiniLM-L6-v2)"]
        N["Chunked Near-Synonym<br/>Neighbor Graph"]
        P["Pseudoword Generator"]
        G & K & W --> E --> N --> DB[("catalog.sqlite<br/>(read-only)")]
        G & K --> P --> DB
    end

    subgraph Runtime["Stages 2–6: Deterministic Local Engine"]
        U[("user.sqlite<br/>(append-only review_log)")]
        IRT["Bayesian IRT Engine<br/>(Placement + Continuous)"]
        FSRS["FSRS-6 Log Replay<br/>(enable_fuzzing=False)"]
        IMP["Book / PDF / EPUB / Topic<br/>Coverage Importer"]
        SCHED["StudyEngine Orchestrator"]
        IMG["On-Demand Image Cache"]
        DB --> IRT & SCHED & IMP & IMG
        U <--> IRT & FSRS & SCHED & IMP
        IRT & FSRS & IMP --> SCHED
    end

    SCHED & IMG <--> API["FastAPI REST API"] <--> UI["React + TS UI<br/>(3D Flip & Swipe)"]
```

### Core Design Invariant: Event-Sourced Determinism
Both FSRS-6 memory states and Bayesian IRT posteriors are **pure functions of the append-only `review_log`** (plus persisted placement metadata). Neither subsystem relies on fragile incremental mutations that drift under Undo or settings changes:
- Undoing a review deletes the latest event and replays history from the epoch's initial state.
- **Redo:** each undo pushes the removed event (card: id, rating, duration, context, original timestamp; pseudoword: lure, answer, duration, timestamp) onto a persisted `redo_stack` setting. `redo_last()` pops it and re-appends it through the normal grading path with the original timestamp, so FSRS/IRT state is reproduced exactly. Any new grade, or a placement retake, clears the stack. `GET /api/next-card` exposes `can_undo` / `can_redo`; `POST /api/redo` applies a redo.
- Changing `desired_retention` immediately recomputes all intervals and due dates on the fly without corrupting historical reviews.

---

## 2. Stage 1 — Offline Lexical Catalog Construction

**Implementation:** [`pipeline/build_catalog.py`](pipeline/build_catalog.py), [`pipeline/sources.py`](pipeline/sources.py), [`pipeline/clustering.py`](pipeline/clustering.py), [`pipeline/config.py`](pipeline/config.py).

### 2.1 Vocabulary Selection & Lexical Norms

English Wiktionary contains hundreds of thousands of archaic, regional, taxonomic, and proper-noun entries. Rather than scraping Wiktionary blindly, VerbaDiei takes the **intersection** of Wiktionary with human-measured lexical prevalence from the **Ghent English Word Prevalence** dataset (Brysbaert et al., 2019; ~61,800 words tested across ~220,000 native speakers).

1. **Prevalence Cutoff:** Only lemmas with Ghent probit prevalence $z_w > z_{\min} = -1.0$ are admitted (corresponding to $\ge 15.9\%$ native-speaker recognition; `60,324` raw words in Ghent).
2. **Corpus Frequency & Damped Importance:** Each surviving lemma receives a Zipf log-frequency score $f_w \in [0, 7.5]$ from `wordfreq` (`en`), mapped to a bounded utility weight:
   $$\text{importance}(w) = \operatorname{clip}\!\left(10^{(\operatorname{clip}(f_w, 0, 7.5) - 7.5)\cdot 0.35\alpha_{\text{pipe}}},\; 0.005,\; 1.0\right)$$
   with pipeline exponent $\alpha_{\text{pipe}} = 0.7$ ([`compute_importance`](pipeline/sources.py#L385-L389)). Damping prevents ultra-common function/mid-tier words from monopolizing new-card sampling while still favoring words a learner will actually encounter in print.

### 2.2 Streaming Wiktionary Extraction & Linguistic Filtering

[`stream_kaikki_jsonl`](pipeline/sources.py#L599) streams the compressed `.jsonl.gz` dump in constant memory and applies four structural filters:
- **Language & POS filter:** Retains English entries only; excludes proper nouns (`name`, `proper noun`, `propn`).
- **Inflection extraction:** Harvests both forward `forms` arrays (excluding metadata tags like `table-tags`, `romanization`, `canonical`) and reverse `form_of` pointers into the `inflections(form, lemma)` lookup table used later for book lemmatization. Pure `form_of`-only entries do not generate standalone flashcards.
- **Transparent derivational filter:** Drops predictable regular derivatives ending in `-ly`, `-ness`, `-ity`, `-er`, `-ment` *only if* both (a) the base lemma is already in the Ghent catalog and (b) every sense matches a transparent formulaic gloss pattern (e.g., *"in a … manner"*, *"the state or quality of being …"*). Semantically drifted derivatives (e.g., *hardly*, which is not *"in a hard manner"*) are automatically retained.

### 2.3 Three-Stage Deterministic Sense Clustering

A central lexical UX problem in vocabulary trainers is **polysemy**: cramming 14 senses of *bank* or *run* onto one flashcard causes interference, while splitting every minor nuance into separate cards wastes review time. [`cluster_entries`](pipeline/clustering.py#L226) solves this deterministically in three stages:

1. **Stage 1 — Hard Structural Split (`lemma`, `pos`, `etymology_num`):**
   Entries with distinct parts of speech or distinct Wiktionary etymology indices are never merged. Homographs like *bank* (river edge, `e1`) and *bank* (financial institution, `e2`) become independent cards immediately.
2. **Stage 2 — Free Sub-Gloss Pre-Merge (`parent_gloss`):**
   Wiktionary's hierarchical sub-senses sharing the same parent gloss are grouped atomically before embedding ([`_group_by_parent_gloss`](pipeline/clustering.py#L153)).
3. **Stage 3 — Single-Pass Semantic Embedding + Bounded Agglomerative Merge:**
   Each top-level sense group is formatted as `"{lemma} ({pos}): {primary_gloss}"` and embedded once into $\mathbb{S}^{d-1}$ using `all-MiniLM-L6-v2` (fp16 on CUDA, `batch_size=256`). Within each `(lemma, pos, etymology_num)` bucket, [`_agglomerative_merge_groups`](pipeline/clustering.py#L169) performs greedy centroid-linkage clustering:
   - At each iteration, find the pair $(i, j)$ ($i < j$) maximizing cosine similarity $\mathbf{u}_i^\top \mathbf{u}_j$ subject to:
     $$\mathbf{u}_i^\top \mathbf{u}_j \ge \theta_{\text{merge}} = 0.65 \quad\text{and}\quad |C_i| + |C_j| \le M_{\max} = 4$$
   - Fold the later cluster $C_j$ into the earlier cluster $C_i$ (preserving Wiktionary's primary-sense ordering) and re-normalize the centroid $\mathbf{u}_i \leftarrow \frac{\sum_{g \in C_i} \mathbf{v}_g}{\|\sum_{g \in C_i} \mathbf{v}_g\|_2}$.
   - Assign card IDs `{lemma}#{pos}#e{etym}#c{k}`. Primary clusters ($k = 1$) enter the catalog unlocked (`unlock_after_card_id = NULL`); distant secondary clusters ($k > 1$) receive `unlock_after_card_id = "{lemma}#{pos}#e{etym}#c1"` so the learner masters the primary meaning before encountering distant secondary meanings.

### 2.4 Chunked Near-Synonym Interference Graph

Studying near-synonyms back-to-back (*ephemeral* followed immediately by *transient*) causes associative interference. [`build_neighbor_graph`](pipeline/clustering.py#L360) constructs a sparse interference graph $G = (V, E)$ over all $N = 96{,}041$ cards without materializing the $N \times N$ matrix ($\sim 37\text{ GiB}$ in fp32):

- **Blocked Cosine Top-$K$:** Let $E \in \mathbb{R}^{N \times d}$ be the row-normalized card centroid matrix. For contiguous row blocks $B_m$ of size $b = 1024$:
  $$S_m = E_{B_m} E^\top \in \mathbb{R}^{b \times N}$$
  On CUDA, $E$ is held in fp16 and `torch.topk` extracts the top $K = 10$ distinct-lemma neighbors with $s_{ij} \ge \theta_{\text{nbr}} = 0.68$ per row (`4.0s` total on RTX 4050 for 96k cards). On CPU, `np.argpartition` achieves $O(N)$ per-row selection.
- **Explicit Synonym Union:** Wiktionary's curated `synonyms` lists are unioned into $E$ as symmetric hard edges (`is_wiktionary_syn = 1`), guaranteeing interference avoidance even when gloss phrasings diverge lexically.

### 2.5 Level-Matched Pseudoword Synthesis

[`generate_pseudowords`](pipeline/sources.py) synthesizes `700` plausible English non-words stratified across 7 Ghent prevalence bands spanning $z \in [-1.0, +3.0]$ (`100` lures per band). Each lure is generated from a real source lemma in that band (via Wuggy when installed, or a built-in orthotactic syllable/nucleus-coda mutator) and filtered against:
- exact collision with any Ghent lemma or Wiktionary inflection,
- illegal English consonant bigrams (`_FORBIDDEN_CLUSTERS`),
- length (`4..18` lowercase ASCII letters), vowel presence, and profanity substrings.

Each lure inherits its source lemma's `prevalence_z` so calibration can serve orthographically realistic lures matched to the user's current ability band.

---

## 3. Stage 2 — Adaptive Placement & Bayesian IRT Calibration

**Implementation:** [`backend/verbadiei/engine/irt.py`](backend/verbadiei/engine/irt.py), [`backend/verbadiei/engine/scheduler.py`](backend/verbadiei/engine/scheduler.py).

### 3.1 Discrete-Grid 4PL-Style Logistic IRT Model

Let $\theta \in [-4.0, +4.0]$ denote a learner's latent vocabulary ability, discretized onto a uniform grid $\mathcal{G} = \{\theta_1, \dots, \theta_{200}\}$ ($\Delta\theta \approx 0.0402$). Using an exact discrete posterior over 200 grid points avoids Laplace/Gaussian approximation errors (especially under multimodal mixture priors and asymmetric guess/slip tails) while remaining vectorized in microseconds.

#### Sign Convention & Item Response Curve
Because Ghent `prevalence_z` is *higher* for *easier* words, item difficulty is defined with inverted sign:
$$d_w = -\text{prevalence\_z}(w)$$
A learner's latent knowledge probability and observed self-report pass probability are modeled as:
$$P(\text{know} \mid w, \theta) = \sigma\!\left(\frac{\theta - d_w}{\tau}\right) = \frac{1}{1 + \exp\!\left(-(\theta - d_w)/\tau\right)}$$
$$P(\text{pass} \mid w, \theta) = g + (1 - g - s)\,P(\text{know} \mid w, \theta)$$
with scale $\tau = 0.5$, slip floor $s = 0.03$, and dynamic guess/overclaim floor $g \in [0, 0.95 - s)$ (initialized at $g_0 = 0.05$).

#### Rating Likelihoods & Monotone Likelihood Ratio Property (MLRP)
Given a rating $r \in \{\text{again}, \text{hard}, \text{good}, \text{easy}\}$ on word $w$, letting $p_k = P(\text{pass} \mid w, \theta_k)$:
$$L(r \mid w, \theta_k) = \begin{cases}
1 - p_k & r = \text{again} \\
p_k^{\omega}(1 - p_k)^{1 - \omega} & r = \text{hard} \quad (\omega = 0.65) \\
p_k & r \in \{\text{good}, \text{easy}\}
\end{cases}$$
Because $\frac{L(\text{hard})}{L(\text{again})} = \left(\frac{p_k}{1 - p_k}\right)^{\omega}$ and $\frac{L(\text{good})}{L(\text{hard})} = \left(\frac{p_k}{1 - p_k}\right)^{1 - \omega}$ are both strictly increasing in $\theta_k$, the update strictly satisfies the **Monotone Likelihood Ratio Property**:
$$\mathbb{E}[\theta \mid \text{again}] < \mathbb{E}[\theta \mid \text{hard}] < \mathbb{E}[\theta \mid \text{good}]$$
Posterior updating is exact Bayes' rule in log-space with log-sum-exp stabilization.

### 3.2 Continuous Self-Estimate Onboarding & Mixture Safety Prior

Before placement card #1, the user may position themselves continuously anywhere along the scale (including between CEFR/Cambridge/Native landmarks), or skip entirely.

**Non-linear landmark mapping.** Ghent $z$ is heavily skewed: CEFR A1–C2 vocabulary is compressed into $z \in [+2.5, +1.55]$, so a linear slider would make B1/C1 absurdly hard. The slider position $\text{pos} \in [0,1]$ is instead piecewise-linearly interpolated between empirically calibrated landmark frontiers $(\text{landmark}, \theta)$: A1–A2 $-2.5$, B1 $-2.36$, B2 $-2.16$, C1 $-1.9$, C2 $-1.55$, Native $-1.1$, Well-read $-0.5$, Word nerd $+0.25$. Each landmark carries a label for equivalent certificates (CEFR, Cambridge, IELTS, TOEFL, SAT/GRE).

**Sample words.** `GET /api/placement/prior-samples` returns example words at 16 $\theta$ values (`get_prior_sample_bands`). Words are the lemmas nearest the band's median Zipf frequency among clean candidates: alphabetic lowercase adjectives/verbs, length $\ge 5$, Zipf $\ge 2.0$, and not ending in `-ly/-ness/-less/-ing/-ed/-ment/-ity/-ers` (this removes proper-noun outliers, zero-frequency oddities, and trivial derivatives).

- **If skipped (`theta_guess = None`):**
  $$p_0(\theta) \propto \mathcal{N}(0.0,\; 1.5^2)$$
- **If self-estimated (`theta_guess = μ₀`):** [`initial_state_with_prior`](backend/verbadiei/engine/irt.py#L345) constructs a **two-component defensive mixture prior**:
  $$p_0(\theta) = 0.80\,\tilde{\mathcal{N}}(\mu_0,\; 0.85^2) + 0.20\,\tilde{\mathcal{N}}(0.0,\; 1.5^2)$$
  where $\tilde{\mathcal{N}}$ denotes normalization on $\mathcal{G}$.
  - *Honest/accurate self-estimate:* concentrates 80% of initial mass near $\mu_0$, starting card #1 right at the learner's frontier and saving ~4–6 calibration cards.
  - *Overclaiming, underclaiming, or adversarial self-estimate:* the 20% heavy-tailed safety component prevents likelihood collapse far from $\mu_0$. After 2–3 contradicting responses, posterior mass shifts cleanly into the tail, $\text{SD}(\theta)$ temporarily widens, and the adaptive test automatically extends until the learner's true frontier is pinned down.

### 3.3 Exact Concavity Branch-and-Bound Entropy Item Selection

In Bayesian active learning (BALD / maximum expected information gain), the optimal next placement word $w^*$ minimizes expected posterior Shannon entropy — equivalently, maximizes mutual information $I(\Theta; Y_w)$:
$$I(\Theta; Y_w) = H_b\!\left(\bar{p}(d_w)\right) - \sum_{k=1}^{G} q_k\,H_b\!\left(p_k(d_w)\right)$$
where $q_k = P(\theta_k \mid \mathcal{D})$, $p_k(d) = g + (1 - g - s)\sigma((\theta_k - d)/\tau)$, $\bar{p}(d) = \sum_k q_k p_k(d)$, and $H_b(p) = -p\ln p - (1-p)\ln(1-p)$.

Naively evaluating $I(\Theta; Y_w)$ across $N = 77{,}895$ primary cards $\times G = 200$ grid points requires $\sim 1.56 \times 10^7$ transcendentals per turn. [`select_next_placement_word`](backend/verbadiei/engine/irt.py#L600) computes the **exact global optimum** in $\sim 40\text{ ms}$ via a **6-round concavity branch-and-bound** over sorted difficulties $d_{(1)} \le \dots \le d_{(N)}$:

1. **Grid support pruning:** Drop grid points with negligible mass $q_k < 10^{-12}$.
2. **Exact interval upper bound:** For any sub-interval $[a, b]$ in difficulty space:
   - Since $\bar{p}(d)$ is strictly decreasing in $d$, $\max_{d \in [a,b]} H_b(\bar{p}(d))$ equals $\ln 2$ if $\bar{p}(a) \ge \tfrac{1}{2} \ge \bar{p}(b)$, and $\max(H_b(\bar{p}(a)), H_b(\bar{p}(b)))$ otherwise.
   - Since $H_b(p_k(d))$ is quasi-concave in $d$ (unimodal in $p_k$, monotonic $p_k(d)$), its minimum over $[a,b]$ is attained at an endpoint: $\min_{d \in [a,b]} H_b(p_k(d)) = \min(H_b(p_k(a)), H_b(p_k(b)))$.
   - Therefore, for **every** candidate $d \in [a, b]$:
     $$I(\Theta; Y_d) \le \max_{d' \in [a,b]} H_b(\bar{p}(d')) - \sum_k q_k \min\!\big(H_b(p_k(a)),\, H_b(p_k(b))\big)$$
3. **Pruning:** Sample 128 anchor indices across surviving candidates, update the incumbent best $I^*$, discard all intervals whose exact upper bound $< I^* - 10^{-12}$, and repeat until $\le 256$ candidates remain, then evaluate unique surviving difficulties exactly.

### 3.4 Post-Flip Pseudoword Calibration of the Guess Floor

Self-report vocabulary tests are vulnerable to *criterion inflation* (claiming to recognize words that merely look familiar). During placement, [`should_serve_pseudoword`](backend/verbadiei/engine/irt.py#L721) interleaves pseudoword lures with probability $p_{\text{pw}} = 0.12$ (~1 in 8 cards, never before the first real word and never back-to-back).

- **Difficulty matching:** Lures are sampled from a band slightly harder than the current ability estimate:
  $$d_{\text{target}} = \hat{\theta} + 0.5 \iff z_{\text{target}} = -(\hat{\theta} + 0.5)$$
  within half-width $\pm 0.5$, where real-word uncertainty is highest.
- **Post-flip honest disclosure:** The lure appears identically to a real word on the front. Only *after* flipping does the card reveal it is a pseudoword and ask *"No, didn't know it"* (`fooled = False`) vs. *"Yes, fooled me"* (`fooled = True`).
- **Beta-Binomial Update on $g$:** With prior $g \sim \text{Beta}(\alpha_g = 0.5,\; \beta_g = 9.5)$ (prior mean $0.05$, effective sample size $10$):
  $$g \leftarrow \operatorname{clip}\!\left(\frac{\alpha_g + F}{\alpha_g + \beta_g + M},\; 0,\; 0.9499 - s\right)$$
  where $F$ is false alarms and $M$ is pseudowords seen. As $g$ rises, each future *"Good"* rating carries less upward Fisher information, automatically damping overestimation and extending placement until true uncertainty falls below threshold.

### 3.5 Stopping Criterion ($\text{SD}(\theta) \le 0.25$): Mathematical Floors & Live Progress

Placement completes once posterior standard deviation reaches $\sigma_\theta \le \sigma_{\text{thresh}} = 0.25$. Why `0.25` specifically? Four quantitative noise floors govern the trade-off:

1. **Ghent Finite-Sample Item Noise:** Since Ghent prevalence $z_w = \Phi^{-1}(p_w)$ is estimated from $N_{\text{obs}}$ respondents (on our catalog: median $N_{\text{obs}} = 398$, min $101$), the delta-method standard error per word is:
   $$\text{SE}(z_w) \approx \frac{\sqrt{p_w(1 - p_w)/N_{\text{obs}}}}{\phi(z_w)}$$
   yielding **median $\text{SE}(z_w) = 0.076$** and **90th percentile $= 0.109$**.
2. **Quadrature Floor in Marginal Predictions (MacKay Convolution):** Downstream ranking uses the posterior-predictive probability $E_\theta[P(\text{know} \mid w, \theta)]$. Approximating the logistic ($\sigma_{\text{logistic}} = \frac{\pi}{\sqrt{3}}\tau$) convolved with $\mathcal{N}(\hat{\theta}, \sigma_\theta^2)$ gives:
   $$E_\theta\!\left[\sigma\!\left(\frac{\theta - d_w}{\tau}\right)\right] \approx \sigma\!\left(\frac{\hat{\theta} - d_w}{\sqrt{\tau^2 + \frac{3}{\pi^2}\sigma_\theta^2}}\right)$$
   At $\tau = 0.5$ and $\sigma_\theta = 0.25$, $\sqrt{0.25 + 0.304 \times 0.0625} = 0.519$ — epistemic uncertainty inflates the predictive width by only **+3.7%** over the irreducible person×word scale $\tau$.
3. **Human Criterion Drift:** Yes/no lexical tests exhibit day-to-day test-retest criterion noise of $\sigma_{\text{retest}} \approx 0.10\text{–}0.15$ z-units.
4. **Cramér–Rao $1/\sigma_\theta^2$ Card Cost:** Maximum Fisher information per optimally placed card is:
   $$I_{\max}(\theta) \approx \frac{(1 - g - s)^2}{4\tau^2} \approx 0.85 \quad (\text{at } g=0.05,\, s=0.03,\, \tau=0.5)$$
   By Cramér–Rao, required real cards scale as $n \gtrsim (1/\sigma_\theta^2 - P_0)/I_{\max}$: tightening from `0.25` to `0.15` trims predictive inflation from `+3.7%` to `+1.4%` while nearly **tripling** placement length.

#### Live `~N left` Progress Estimator
Because precision $P = 1/\sigma_\theta^2$ grows approximately linearly per informative card, [`_next_placement_card`](backend/verbadiei/engine/scheduler.py#L510-L550) estimates remaining cards dynamically using a Bayesian-smoothed precision rate:
$$\text{rate} = \frac{\max(0, P_{\text{now}} - P_0) + 4 \cdot 0.65}{n_{\text{real}} + 4}, \qquad N_{\text{rem}} = \operatorname{round}\!\left(\frac{\lceil \max(0, P_{\text{target}} - P_{\text{now}})/\max(\text{rate}, 0.25)\rceil}{1 - p_{\text{pw}}}\right)$$
and progress bar fraction $\operatorname{clip}((P_{\text{now}} - P_0)/(P_{\text{target}} - P_0), 0, 1)$.

### 3.6 Continuous Calibration & Deterministic Replay

After placement finishes, every new card's **first-ever study review** (`context == "study"` and first row in `review_log` for that `card_id`) continues updating $\theta$ (subsequent FSRS reviews of already-studied cards do *not*, because they measure memory of explicit study rather than baseline English knowledge). On Undo, [`_recompute_and_save_irt_state`](backend/verbadiei/engine/scheduler.py#L1230) replays all current-epoch real and pseudoword events in exact causal order from the epoch's initial prior via [`replay_theta_from_history`](backend/verbadiei/engine/irt.py#L794).

---

## 4. Stage 3 — Deterministic FSRS-6 Spaced Repetition

**Implementation:** [`backend/verbadiei/engine/fsrs_replay.py`](backend/verbadiei/engine/fsrs_replay.py) (wrapping `fsrs==6.3.4`).

### 4.1 Append-Only Replay & Placement Carryover
[`replay_all_cards`](backend/verbadiei/engine/fsrs_replay.py) reconstructs every card's `CardFSRSState` (`status`, `due`, `stability`, `difficulty`, `reps`, `lapses`) from `review_log` using `Scheduler(desired_retention=R_target, enable_fuzzing=False)` and deterministic 63-bit card IDs derived via BLAKE2b:

- **Placement Carryover Rule:**
  - During `context == "placement"`, rating `good` or `easy` records the card as `status = "placement_known"` (`fsrs_card = None`, `due = None`) — excluded from due queues and new-card selection, while still counting as a known parent for unlocking secondary clusters.
  - Rating `again` or `hard` during placement immediately instantiates an FSRS `Card` and replays the review so missed placement words enter active learning right away.
- **Study Reviews:** Every review with `context == "study"` is replayed into FSRS-6 with UTC-normalized timestamps.

### 4.2 Interval Previews & Grading Modes
[`preview_intervals`](backend/verbadiei/engine/fsrs_replay.py) clones the card's current FSRS state and simulates each rating permitted by the active UI mode (`2btn`: Again/Good; `3btn`: Again/Good/Easy; `4btn`: Again/Hard/Good/Easy) at `now_utc`, formatting exact human-readable intervals (`<1m`, `10m`, `1d`, `2.3mo`, `1.4y`) shown on buttons and swipe badges.

---

## 5. Stage 4 — Daily Study Orchestration & Anti-Interference Scheduling

**Implementation:** [`backend/verbadiei/engine/scheduler.py`](backend/verbadiei/engine/scheduler.py).

### 5.1 Daily Selection Hierarchy

On each `GET /api/next-card` after placement completes, [`_next_study_card`](backend/verbadiei/engine/scheduler.py#L610) follows a strict three-tier priority order gated by the active daily budget:

1. **Tier 1 — Due FSRS Reviews (Urgency-Ranked):**
   All cards with `state.due <= now_utc` are ranked descending by expected utility at risk:
   $$U_{\text{due}}(c) = \big(1 - R_c(t)\big)\cdot \text{importance}(c)$$
   where $R_c(t) \in [0, 1]$ is FSRS-6 retrievability at time $t$. High-importance words that are slipping fastest are rescued first.

2. **Tier 2 — Staged Import Queue:**
   Eligible unstudied cards from active book/PDF/EPUB/domain imports (`staged_queue.status == 'queued'`) are introduced in descending `rank_score` order before general English cards.

3. **Tier 3 — General English Frontier (Softmax Sampling):**
   Eligible new cards comprise all unstudied primary cards (`cluster_idx = 1`) **plus** secondary sense clusters whose parent `unlock_after_card_id` has either reached FSRS `stability >= 21.0` days or `status == "placement_known"`.
   Each eligible card is scored by expected learning value:
   $$v(c) = \text{importance}(c)^{\alpha} \cdot \Big(1 - \mathbb{E}_\theta\!\big[P(\text{know} \mid c, \theta)\big]\Big), \qquad \alpha = 0.5$$
   The top $K = 100$ candidates are converted into a softmax distribution with temperature $T = 0.25$ over normalized scores $\tilde{v}_i = v_i / \max_j v_j$:
   $$P(\text{pick } i) = \frac{\exp(\tilde{v}_i / T)}{\sum_{j=1}^{K} \exp(\tilde{v}_j / T)}$$
   This keeps introductions tightly focused on high-value frontier words while adding pleasant lexical variety and preventing deterministic monotonicity.

### 5.2 Adjacent-Card Interference & Same-Lemma Deferral
Before finalizing any chosen card (due, staged, or general), [`_apply_neighbor_filter`](backend/verbadiei/engine/scheduler.py) checks the immediately preceding reviewed card $c_{\text{prev}}$. Any candidate sharing the same `lemma` or connected to $c_{\text{prev}}$ in the `neighbors` table (`cos >= 0.68` or Wiktionary synonym) is deferred in favor of the highest-ranked non-interfering candidate (falling back gracefully only if no non-neighbor exists).

### 5.3 Multi-Sense Front Presentation
[`_build_card_front`](backend/verbadiei/engine/scheduler.py#L153) adapts the front cue as mastery deepens:
- **Placement or first review (`reps == 0`) or single-sense cards:** bare target word.
- **Multi-sense cards on subsequent reviews (`reps >= 1`):** rotates through Wiktionary example sentences belonging to that sense cluster via index `(reps - 1) % len(with_examples)`, highlighting the target word (including inflected stems) in context.

### 5.4 Adaptive Daily Budgets
[`_compute_daily_budget_stats`](backend/verbadiei/engine/scheduler.py) enforces three budget modes (all bypassable on demand via `extra=true`):
- **`new_per_day` (default `15`):** All due reviews are allowed; new cards stop once `new_today >= target`.
- **`total_per_day`:** Both due reviews and new cards stop once `total_today >= target`.
- **`minutes_per_day`:** Tracks elapsed study seconds today plus separate 30-review moving averages for review duration (`default = 8s`) and new-card duration (`default = 20s`), each clamped to `[1s, 180s]` to ignore AFK outliers. Allows a review iff `remaining >= est_review_sec` and a new card iff `remaining >= est_new_sec` (always permitting at least 1 card on a fresh day).

---

## 6. Stage 5 — Document & Domain Import Engine

**Implementation:** [`backend/verbadiei/services/importer.py`](backend/verbadiei/services/importer.py).

### 6.1 Extraction, Proper-Noun Filtering & Lemmatization
- **Extractors:** PyMuPDF (`pymupdf`) for PDFs with hyphenated line-break rejoining (`vocabu-\nlary` → `vocabulary`); stdlib `zipfile` + XML/HTML parser following `META-INF/container.xml` → OPF `<spine>` reading order for EPUBs; UTF-8/cp1252/Latin-1 decoding for TXT.
- **Casing-Based Proper-Noun Filter:** Tracks sentence-initial vs. non-sentence-initial capitalization per token. Tokens appearing exclusively capitalized in mid-sentence positions that do not match any catalog lemma, inflection, or stopword are dropped so character/place names don't distort coverage curves.
- **Inflection Lemmatization:** Resolves surface forms (plus possessive-stripped and hyphen-split components) against `catalog.sqlite`'s `147,221`-entry Wiktionary `inflections` table.

### 6.2 Running-Word Coverage Curves & Ranking Modes
Let $c_w$ be the occurrence count of lemma $w$ in a document of $N_{\text{tok}}$ valid running words, and $\hat{p}_w = \mathbb{E}_\theta[P(\text{know} \mid w, \theta)]$ for unstudied catalog cards (studied cards, stopwords, and non-catalog tokens contribute known mass $1.0$).

- **Current Estimated Running-Word Coverage:**
  $$\text{Cov}_0 = 1 - \frac{1}{N_{\text{tok}}} \sum_{w \in \mathcal{U}} c_w (1 - \hat{p}_w)$$
- **Candidate Ranking:**
  - *Frequency mode (maximize raw text coverage fastest):*
    $$\text{score}_{\text{freq}}(w) = c_w \cdot (1 - \hat{p}_w)$$
  - *Keyness mode (surface domain-distinctive vocabulary overrepresented relative to general English):*
    $$\text{keyness}(w) = \max\!\left(0,\; \log_2 \frac{c_w / N_{\text{tok}} + 10^{-7}}{10^{f_w - 9} + 10^{-7}}\right), \qquad \text{score}_{\text{key}}(w) = \text{keyness}(w)\cdot (1 - \hat{p}_w)$$
- **Coverage Curve & Cutoff:** Adding ranked words greedily yields the concave cumulative curve $\text{Cov}(k) = \text{Cov}_0 + \frac{1}{N_{\text{tok}}}\sum_{i=1}^{k} c_{w_i}(1 - \hat{p}_{w_i})$, allowing the user to select a target coverage (default `96%`) or exact word cap and commit the resulting ranked queue to `staged_queue`. Built-in Wiktionary `topics` (`635` domains) use the same preview/commit workflow ranked by `importance(w) * (1 - p_know(w))`.

---

## 7. Stage 6 — On-Demand Visual Context & Caching

**Implementation:** [`backend/verbadiei/services/images.py`](backend/verbadiei/services/images.py).

Images are never bundled into the catalog and never displayed on the front face (preserving clean recall testing). Instead:
1. **Query Synthesis:** Extracts up to 2 non-stopword content hints from the card's primary gloss to form a sense-disambiguated query (`"{lemma} {hint1} {hint2}"`), falling back to bare `"{lemma}"` if fewer than 2 hits return.
2. **Provider Cascade:** Queries Wikimedia Commons (`action=query&generator=search&gsrnamespace=6&iiurlwidth=500`, zero API key, compliant User-Agent overridable via `VERBADIEI_USER_AGENT`), optionally filling remaining slots (up to `4`) from Pexels (`PEXELS_API_KEY`) and Unsplash (`UNSPLASH_ACCESS_KEY`).
3. **Filtering & Disk Persistence:** Rejects non-raster MIME types and non-photographic filenames (SVGs, icons, flags, maps, diagrams, PDFs, coats of arms), downloads thumbnails concurrently (`<= 5 MiB` each), stores them permanently under `image_cache/{card_id}/`, deduplicates concurrent requests with a per-card `asyncio.Lock`, and applies TTL negative caching (`24h` for empty hits, `10m` for transient network errors) so offline sessions degrade silently to an atmospheric gradient.

---

## 8. Appendix — Consolidated Parameter Reference

| Subsystem | Parameter | Default | Role | Source |
|---|---|---:|---|---|
| Catalog | `prevalence_z_min` | `-1.0` | Minimum Ghent probit prevalence for inclusion | [`config.py`](backend/verbadiei/config.py#L45) |
| Catalog | `sense_merge_threshold` | `0.65` | Cosine similarity cutoff for Stage-3 sense merge | [`config.py`](backend/verbadiei/config.py#L46) |
| Catalog | `max_senses_per_cluster` | `4` | Hard cap on senses per card cluster | [`config.py`](backend/verbadiei/config.py#L47) |
| Catalog | `neighbor_sim_threshold` | `0.68` | Cosine threshold for near-synonym edges | [`config.py`](backend/verbadiei/config.py#L49) |
| Catalog | `max_neighbors_k` | `10` | Max embedding neighbors per card | [`config.py`](backend/verbadiei/config.py#L50) |
| IRT | Grid $[\theta_{\min}, \theta_{\max}], G$ | $[-4, 4],\; 200$ | Discrete Bayesian posterior support | [`irt.py`](backend/verbadiei/engine/irt.py#L56-L58) |
| IRT | Prior $\mathcal{N}(\mu_0, \sigma_0^2)$ | $\mathcal{N}(0.0, 1.5^2)$ | Uninformed prior; mixture uses $0.80\,\mathcal{N}(\mu_{\text{guess}}, 0.85^2) + 0.20\,\mathcal{N}(0, 1.5^2)$ | [`irt.py`](backend/verbadiei/engine/irt.py#L345) |
| IRT | Logistic scale $\tau$ | `0.5` | Slope of $P(\text{know} \mid w, \theta)$ | [`irt.py`](backend/verbadiei/engine/irt.py#L65) |
| IRT | Slip $s$, initial guess $g_0$ | `0.03`, `0.05` | Response floor/ceiling bounds | [`irt.py`](backend/verbadiei/engine/irt.py#L66-L67) |
| IRT | Guess Beta prior $(\alpha_g, \beta_g)$ | `(0.5, 9.5)` | Regularized false-alarm estimator on $g$ | [`irt.py`](backend/verbadiei/engine/irt.py#L72-L73) |
| IRT | `hard_pass_weight` $\omega$ | `0.65` | Partial-evidence exponent for 4-button *Hard* | [`irt.py`](backend/verbadiei/engine/irt.py#L88) |
| IRT | `posterior_sd_threshold` | `0.25` | Placement convergence stopping threshold | [`irt.py`](backend/verbadiei/engine/irt.py#L76) |
| IRT | `pseudoword_share` / band offset | `0.12` / `+0.5` | Lure frequency (non-consecutive) & difficulty offset | [`irt.py`](backend/verbadiei/engine/irt.py#L79-L82) |
| FSRS | `default_desired_retention` | `0.90` | Target recall probability (FSRS-6, fuzzing off) | [`fsrs_replay.py`](backend/verbadiei/engine/fsrs_replay.py#L31) |
| Scheduler | `unlock_stability_days` | `21.0` | Parent FSRS stability unlocking secondary clusters | [`config.py`](backend/verbadiei/config.py#L48) |
| Scheduler | `importance_damping_alpha` | `0.5` | Exponent $\alpha$ on `importance` in new-card priority | [`config.py`](backend/verbadiei/config.py#L78) |
| Scheduler | `new_card_softmax_temperature` | `0.25` | Softmax sampling temperature over top-`100` cards | [`config.py`](backend/verbadiei/config.py#L79-L80) |
| Scheduler | `default_review_seconds` / `new` | `8.0s` / `20.0s` | Cold-start duration priors for `minutes_per_day` | [`config.py`](backend/verbadiei/config.py#L74-L75) |
| Import | `default_coverage_target` | `0.96` | Default target running-word text coverage | [`config.py`](backend/verbadiei/config.py#L83) |
