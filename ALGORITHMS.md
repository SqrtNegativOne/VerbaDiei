# VerbaDiei: Algorithms, Mathematical Models & System Architecture

> **Scope:** A technical monograph bridging the mathematical models (psychometrics, information theory, spaced repetition, lexical semantics) and their exact implementations across the VerbaDiei codebase.
>
> **Empirical Catalog Baseline (Pipeline v2):** Built on an NVIDIA GeForce RTX 4050 Laptop GPU from Ghent English Word Prevalence norms (Brysbaert et al., 2019), Brysbaert et al. (2025) 417k GPT-4o familiarity + Multilex norms, Brysbaert et al. (2021) L2 norms, SUBTLEX-US `Lg10CD`, Brysbaert Concreteness 40k, Open English WordNet (`oewn:2024`), ECP human-tested nonwords (`osf.io/rpx87`), and Kaikki English Wiktionary: **81,070 distinct lemmas** (`55,332` human Ghent + `25,738` XGBoost-calibrated Kaikki-only, 5-fold CV $R^2 = 0.8471$, Spearman $\rho = 0.9245$, $\text{MAE} = 0.2818$), **125,887 cards** (`31,753` imputed, `19,982` technical across 12 domains), **246,884 senses**, **1,369,927 neighbor edges** (`BAAI/bge-base-en-v1.5` + Wiktionary + OEWN synsets), **200,327 inflections**, **157,359 card-topic tags**, and **700 ECP human-tested pseudowords**.

---

## 1. Architectural Overview

VerbaDiei separates **heavy offline lexical construction** from **deterministic, local-first runtime inference**. All scheduling, Bayesian ability estimation, document analysis, and media caching live in Python; the browser client is a stateless presentation surface over a local REST API.

```mermaid
flowchart LR
    subgraph Offline["Stage 1: Offline Catalog Pipeline v2 (GPU/CPU)"]
        G["Ghent 2019 Prevalence<br/>+ L2 Norms + SUBTLEX-US<br/>+ Concreteness 40k"]
        B25["Brysbaert 2025 417k<br/>(GPT-4o Fam + Multilex)"]
        K["Kaikki English Wiktionary<br/>+ OEWN 2024"]
        E["3-Stage Sense Clustering<br/>(BAAI/bge-base-en-v1.5)"]
        CAL["XGBoost + OOF Ridge<br/>Prevalence Calibration"]
        N["Chunked Near-Synonym<br/>+ Wiktionary/OEWN Graph"]
        P["ECP Human-Tested<br/>Pseudowords"]
        G & B25 & K --> E --> CAL --> N --> DB[("catalog.sqlite<br/>(read-only)")]
        G & K & P --> DB
    end

    subgraph Runtime["Stages 2–6: Deterministic Local Engine"]
        U[("user.sqlite<br/>(append-only review_log)")]
        IRT["Bayesian IRT Engine<br/>(General-Register Placement)"]
        FSRS["FSRS-6 Log Replay<br/>(enable_fuzzing=False)"]
        STATS["Vocab Size, L1/L2 Percentiles<br/>& Session Results"]
        IMP["Book / PDF / EPUB / Topic<br/>(spaCy + lemminflect)"]
        SCHED["StudyEngine Orchestrator<br/>(12-Domain Opt-In)"]
        IMG["Concreteness-Gated<br/>Image Cache"]
        DB --> IRT & SCHED & IMP & IMG & STATS
        U <--> IRT & FSRS & SCHED & IMP & STATS
        IRT & FSRS & IMP --> SCHED
    end

    SCHED & IMG & STATS <--> API["FastAPI REST API"] <--> UI["React + TS UI<br/>(Tutorials, 3D Flip, Results)"]
```

### Core Design Invariant: Event-Sourced Determinism
Both FSRS-6 memory states and Bayesian IRT posteriors are **pure functions of the append-only `review_log`** (plus persisted placement metadata). Neither subsystem relies on fragile incremental mutations that drift under Undo or settings changes:
- Undoing a review deletes the latest event and replays history from the epoch's initial state.
- **Redo:** each undo pushes the removed event (card: id, rating, duration, context, original timestamp; pseudoword: lure, answer, duration, timestamp) onto a persisted `redo_stack` setting. `redo_last()` pops it and re-appends it through the normal grading path with the original timestamp, so FSRS/IRT state is reproduced exactly. Any new grade, or a placement retake, clears the stack. `GET /api/next-card` exposes `can_undo` / `can_redo`; `POST /api/redo` applies a redo.
- Changing `desired_retention` immediately recomputes all intervals and due dates on the fly without corrupting historical reviews.

---

## 2. Stage 1 — Offline Lexical Catalog Construction (Pipeline v2)

**Implementation:** [`pipeline/build_catalog.py`](pipeline/build_catalog.py), [`pipeline/sources.py`](pipeline/sources.py), [`pipeline/clustering.py`](pipeline/clustering.py), [`pipeline/calibration.py`](pipeline/calibration.py), [`pipeline/config.py`](pipeline/config.py), [`backend/verbadiei/domains.py`](backend/verbadiei/domains.py).

### 2.1 Vocabulary Selection, Complementary Norms & Technical Domain Tagging

VerbaDiei anchors its core vocabulary on human-measured lexical prevalence from **Ghent English Word Prevalence** (Brysbaert et al., 2019; ~61,800 lemmas, ~220,000 native speakers) and left-joins four complementary open psycholinguistic datasets keyed on lowercase lemma:

1. **Prevalence Cutoff:** Core human-normed lemmas require Ghent probit prevalence $z_w > z_{\min} = -1.0$ ($\ge 15.9\%$ native-speaker recognition; `60,322` raw lemmas).
2. **Complementary Open Datasets:**
   - **Brysbaert, Martínez & Reviriego (2025, `osf.io/c2yef`, CC BY 4.0):** `417,118` entries (`263,780` single words) with probability-weighted GPT-4o familiarity (`GPT_Fam_probs`, 1–7) and **Multilex** multi-register Zipf frequencies.
   - **Brysbaert, Keuleers & Mandera (2021, `osf.io/gakre`):** `61,851` non-native (L2) English recognition proportions (`l2_prevalence`).
   - **SUBTLEX-US (`SUBTLEXus74286wordstextversion.txt`):** `74,286` film/TV contextual diversity scores (`Lg10CD` across 8,388 films) stored as `subtlex_cd`.
   - **Brysbaert Concreteness Ratings (2014, CC BY 4.0):** `37,058` single-word concreteness ratings (`Conc.M` in `[1, 5]`) stored as `concreteness`.
3. **Dispersion-Blended Damped Importance:** [`compute_importance`](pipeline/sources.py) maps `wordfreq` Zipf $f_w \in [0, 7.5]$ — optionally blended with `Multilex` Zipf and SUBTLEX `Lg10CD` contextual diversity — to a bounded utility weight in `[0.005, 1.0]` with exponent $\alpha_{\text{pipe}} = 0.7$, down-ranking bursty jargon in favor of broadly dispersed vocabulary.
4. **12-Bucket Technical Domain Taxonomy (`domains.py`):** Wiktionary sense-level `topics` and entry-level `categories` (e.g. `en:SI derived units`, `en:Chemical compounds`) are mapped into 12 canonical buckets (`biology_medicine`, `physics_chemistry`, `mathematics`, `computing_engineering`, `earth_environment`, `law_government`, `finance_business`, `linguistics_philosophy`, `arts_music`, `military_nautical`, `sports_games`, `crafts_industry`). High-prevalence everyday words (`prevalence_z >= 1.5`) are never gated; specialized cards (`prevalence_z < 1.5`) with technical domains and low dispersion (`subtlex_cd < 1.8`, `prevalence_z < 1.0`, or all senses domain-tagged) receive `is_technical = 1`.

### 2.2 Streaming Wiktionary Extraction, Capitalization & Prevalence-Aware Derivations

[`stream_kaikki_jsonl`](pipeline/sources.py) streams the compressed `.jsonl.gz` dump in constant memory and extracts rich lexical metadata:
- **Language, POS & Capitalization Fix:** Retains English entries only; excludes proper nouns (`name`, `proper noun`, `propn`), non-lexical POS (`character`, `symbol`, `num`, `punct`, `abbrev`, `contraction`, affixes, phrases, proverbs), and 1-character lemmas (`len < 2`). Capitalized non-proper words (`Machiavellian`, `Celsius`, `Boolean`) are preserved with canonical casing in `display_word` while normalizing `lemma` lowercase.
- **Inflections, Notable Forms & Alternate Spellings:** Harvests forward `forms` arrays and reverse `form_of` pointers into `inflections(form, lemma)` (`200,327` rows); stores up to 4 non-trivial comparative/superlative/irregular forms on `notable_forms_json` (e.g., `able` $\to$ `["abler", "ablest"]`); and harvests clean `alt_of` spelling variants into `alt_spellings_json` (e.g., `encyclopaedia` $\to$ `encyclopedia`) and `inflections`. Pure `form_of`-only stubs are skipped while lexicalized inflections with substantive senses (*wrought*, *shod*, *drunken*) are kept.
- **OEWN + Prevalence-Gap Derivational Filter:** Combines **Open English WordNet (`oewn:2024`)** derivation links (`29,090` lemmas), Kaikki `etymology_templates`, and regular suffixes (`-ly`, `-ness`, `-ity`, `-er`, `-ment`, `-less`, `-ful`, `-able`, `-ible`, `-ability`, `-ibility`, `-ization`, `-isation`). A transparent derivative is dropped *only if* every sense is formulaic **and** its Ghent prevalence does not drop sharply below its base — whenever $z_{\text{base}} - z_{\text{deriv}} \ge 0.8$ and $z_{\text{deriv}} < 1.2$, the derivative is retained because empirical norms prove knowing the base does not imply knowing the derived form.

### 2.3 Three-Stage Deterministic Sense Clustering

A central lexical UX problem in vocabulary trainers is **polysemy**: cramming 14 senses of *bank* or *run* onto one flashcard causes interference, while splitting every minor nuance into separate cards wastes review time. [`cluster_entries`](pipeline/clustering.py) solves this deterministically in three stages:

1. **Stage 1 — Hard Structural Split (`lemma`, `pos`, `etymology_num`):**
   Entries with distinct parts of speech or distinct Wiktionary etymology indices are never merged. Homographs like *bank* (river edge, `e1`) and *bank* (financial institution, `e2`) become independent cards immediately.
2. **Stage 2 — Free Sub-Gloss Pre-Merge (`parent_gloss`):**
   Wiktionary's hierarchical sub-senses sharing the same parent gloss are grouped atomically before embedding ([`_group_by_parent_gloss`](pipeline/clustering.py)).
3. **Stage 3 — Single-Pass Semantic Embedding (`BAAI/bge-base-en-v1.5`) + Bounded Agglomerative Merge:**
   Each top-level sense group is formatted as `"{lemma} ({pos}): {primary_gloss}"` and embedded once into $\mathbb{S}^{767}$ using `BAAI/bge-base-en-v1.5` (fp16 on CUDA, `batch_size=256`). Within each `(lemma, pos, etymology_num)` bucket, [`_agglomerative_merge_groups`](pipeline/clustering.py) performs greedy centroid-linkage clustering:
   - At each iteration, find the pair $(i, j)$ ($i < j$) maximizing cosine similarity $\mathbf{u}_i^\top \mathbf{u}_j$ subject to:
     $$\mathbf{u}_i^\top \mathbf{u}_j \ge \theta_{\text{merge}} = 0.72 \quad\text{and}\quad |C_i| + |C_j| \le M_{\max} = 4$$
   - Fold the later cluster $C_j$ into the earlier cluster $C_i$ (preserving Wiktionary's primary-sense ordering) and re-normalize the centroid $\mathbf{u}_i \leftarrow \frac{\sum_{g \in C_i} \mathbf{v}_g}{\|\sum_{g \in C_i} \mathbf{v}_g\|_2}$.
   - Assign card IDs `{lemma}#{pos}#e{etym}#c{k}`. Primary clusters ($k = 1$) enter the catalog unlocked (`unlock_after_card_id = NULL`); distant secondary clusters ($k > 1$) receive `unlock_after_card_id = "{lemma}#{pos}#e{etym}#c1"` so the learner masters the primary meaning before encountering distant secondary meanings.

### 2.4 Ghent-Calibrated Prevalence Imputation for Kaikki-Only Lemmas

To extend Study mode beyond Ghent's 62k ceiling (admitting literary, modern, and "word nerd" lemmas like *sonder* or *Machiavellian*) without compromising IRT placement validity, [`pipeline/calibration.py`](pipeline/calibration.py) runs a 5-fold cross-validated **XGBoost** regressor (`XGBRegressor`, with `HistGradientBoostingRegressor` and linear Ridge fallbacks) on all `55,332` lemmas observed in both Ghent 2019 and Kaikki:
- **Features:** `GPT_Fam_probs`, `Multilex` Zipf, `wordfreq` Zipf, `subtlex_cd`, `in_subtlex`, character length, sense count, Wiktionary `translation_count`, technical-domain flag, rare/formal tag flag, `base_lemma_ghent_z`, plus a leak-free 5-fold out-of-fold **Ridge** score projected from the card's 768-dim `BAAI/bge-base-en-v1.5` embedding.
- **Empirical Accuracy (5-fold CV, `n_train = 55,332`):** $R^2 = 0.8471$, Spearman $\rho = 0.9245$, $\text{MAE} = 0.2818$, $\text{RMSE} = 0.3716$, rare-tail $\text{MAE}(z < 0.5) = 0.3644$.
- **Admission & Safety Guardrails:** Clean non-archaic Kaikki-only lemmas passing `GPT_Fam_probs > 2.0` & `Zipf >= 1.0` (or `Zipf >= 1.8` fallback when absent from Brysbaert 2025) are admitted with calibrated `prevalence_z` clipped to `[-1.5, +0.8]` and flagged `is_imputed = 1` so **Placement never samples them**.

### 2.5 Chunked Near-Synonym & OEWN Synset Interference Graph

Studying near-synonyms back-to-back (*ephemeral* followed immediately by *transient*) causes associative interference. [`build_neighbor_graph`](pipeline/clustering.py) constructs a sparse interference graph $G = (V, E)$ over all $N = 125{,}887$ cards without materializing the full $N \times N$ matrix:

- **Blocked Cosine Top-$K$:** Let $E \in \mathbb{R}^{N \times 768}$ be the row-normalized card centroid matrix. For contiguous row blocks $B_m$, on CUDA $E$ is held in fp16 and `torch.topk` extracts the top $K = 10$ distinct-lemma neighbors with $s_{ij} \ge \theta_{\text{nbr}} = 0.78$ per row (`32.6s` total on RTX 4050 for 125.9k cards). On CPU, `np.argpartition` achieves $O(N)$ per-row selection.
- **Wiktionary + OEWN Synset Union:** Both Wiktionary's curated `synonyms` lists and **Open English WordNet (`oewn:2024`)** synset co-members (`40,446` lemmas) are unioned into $E$ as symmetric hard edges (`is_wiktionary_syn = 1`), producing `1,369,927` total edges.

### 2.6 Human-Tested ECP Pseudoword Lures

[`load_ecp_pseudowords`](pipeline/sources.py) replaces synthetic character mutation with **700 real human-tested Wuggy nonwords** sampled from the **English Crowdsourcing Project (ECP, `osf.io/rpx87`)** — aggregated across 22.3 million human lexical-decision trials (`329,851` unique nonwords; `nobs >= 30`):
- Filters to clean alphabetic nonwords not colliding with any catalog lemma or inflection whose empirical human false-alarm rate lies in $[0.04, 0.35]$.
- Stratifies across the 7 prevalence bands $z \in [-1.0, +2.6]$ (`100` lures per band), mapping higher human false-alarm rates monotonically onto rarer/harder bands and storing `false_alarm_rate` on `pseudowords`.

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

Naively evaluating $I(\Theta; Y_w)$ across all primary human-normed general-register cards $\times G = 200$ grid points requires $>10^7$ transcendentals per turn. Placement restricts candidates strictly to **non-imputed, non-technical** primary cards (`is_imputed = 0` and `is_technical = 0`) so domain-specific jargon (e.g., medical/physics exam terms) cannot distort general-vocabulary ability estimates. [`select_next_placement_word`](backend/verbadiei/engine/irt.py) computes the **exact global optimum** in $\sim 40\text{ ms}$ via a **6-round concavity branch-and-bound** over sorted difficulties $d_{(1)} \le \dots \le d_{(N)}$:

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

- **Placement Isolation Rule:**
  - Placement responses (`context == "placement"`) calibrate $\theta$ only and never create or mutate FSRS schedules.
  - Rating `good` or `easy` on an unstudied card during placement records `status = "placement_known"` (`fsrs_card = None`, `due = None`) — excluded from due queues and new-card selection, while still counting as a known parent for unlocking secondary clusters.
  - Rating `again` or `hard` during placement is **not** scheduled by FSRS (`replay_single_card` returns `None`), so rare/extreme placement probe words are never forced into the user's learning queue; they remain naturally eligible later only if they belong at the user's vocabulary frontier.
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

3. **Tier 3 — General English Frontier (Softmax Sampling + Per-Domain Technical Opt-In):**
   Eligible new cards comprise all unstudied primary cards (`cluster_idx = 1`) **plus** secondary sense clusters whose parent `unlock_after_card_id` has either reached FSRS `stability >= 21.0` days or `status == "placement_known"`, excluding `is_technical = 1` cards unless at least one of the card's domains is opted into via `settings.allowed_technical_domains` (Tier 1 due reviews and Tier 2 staged imports remain unfiltered).
   Each eligible card is scored by expected learning value:
   $$v(c) = \text{importance}(c)^{\alpha} \cdot \Big(1 - \mathbb{E}_\theta\!\big[P(\text{know} \mid c, \theta)\big]\Big), \qquad \alpha = 0.5$$
   The top $K = 100$ candidates are converted into a softmax distribution with temperature $T = 0.25$ over normalized scores $\tilde{v}_i = v_i / \max_j v_j$:
   $$P(\text{pick } i) = \frac{\exp(\tilde{v}_i / T)}{\sum_{j=1}^{K} \exp(\tilde{v}_j / T)}$$
   This keeps introductions tightly focused on high-value frontier words while adding pleasant lexical variety and preventing deterministic monotonicity.

### 5.2 Adjacent-Card Interference & Same-Lemma Deferral
Before finalizing any chosen card (due, staged, or general), [`_apply_neighbor_filter`](backend/verbadiei/engine/scheduler.py) checks the immediately preceding reviewed card $c_{\text{prev}}$. Any candidate sharing the same `lemma` or connected to $c_{\text{prev}}$ in the `neighbors` table (`cos >= 0.78`, Wiktionary synonym, or OEWN synset co-member) is deferred in favor of the highest-ranked non-interfering candidate (falling back gracefully only if no non-neighbor exists).

### 5.3 Multi-Sense Front Presentation
[`_build_card_front`](backend/verbadiei/engine/scheduler.py#L153) adapts the front cue as mastery deepens:
- **Placement or first review (`reps == 0`) or single-sense cards:** bare target word.
- **Multi-sense cards on subsequent reviews (`reps >= 1`):** rotates through Wiktionary example sentences belonging to that sense cluster via index `(reps - 1) % len(with_examples)`, highlighting the target word (including inflected stems) in context.

### 5.4 Adaptive Daily Budgets
[`_compute_daily_budget_stats`](backend/verbadiei/engine/scheduler.py) enforces three budget modes (all bypassable on demand via `extra=true`):
- **`new_per_day` (default `15`):** All due reviews are allowed; new cards stop once `new_today >= target`.
- **`total_per_day`:** Both due reviews and new cards stop once `total_today >= target`.
- **`minutes_per_day`:** Tracks elapsed study seconds today plus separate 30-review moving averages for review duration (`default = 8s`) and new-card duration (`default = 20s`), each clamped to `[1s, 180s]` to ignore AFK outliers. Allows a review iff `remaining >= est_review_sec` and a new card iff `remaining >= est_new_sec` (always permitting at least 1 card on a fresh day).

### 5.5 Active Vocabulary Size, Adaptive Percentiles & Session Results
**Implementation:** [`backend/verbadiei/engine/stats.py`](backend/verbadiei/engine/stats.py) (`GET /api/level`, `GET /api/stats/session-summary`).

- **Estimated Active Vocabulary Size:** Because $\hat{\theta}$ only updates on first-ever encounters (`reps == 0`), newly missed-then-learned words would not grow raw $\hat{\theta}$. Instead, VerbaDiei computes lemma-deduplicated active vocabulary size scaled onto the 62,000-lemma Ghent space:
  $$\widehat{V}(t) = \frac{62{,}000}{|\mathcal{L}|} \left(\sum_{w \notin \text{studied}} \mathbb{E}_\theta[P(\text{know} \mid w, \theta)] + \sum_{w \in \text{studied}} \max\!\big(R_w(t),\; \mathbb{E}_\theta[P(\text{know} \mid w, \theta)]\big)\right)$$
  where `placement_known` lemmas contribute $1.0$ and actively studied lemmas contribute live FSRS-6 retrievability $R_w(t)$, so learning and retaining new words grows $\widehat{V}(t)$ across daily, weekly, and monthly windows.
- **Adaptive Native vs. Non-Native Percentiles:** Compares $\widehat{V}(t)$ against Brysbaert et al. (2016) adult native norms ($\mathcal{N}(42{,}000,\; 7{,}600^2)$) and Brysbaert, Keuleers & Mandera (2021) global L2 norms ($\mathcal{N}(16{,}500,\; 8{,}500^2)$), surfacing the native percentile when $\ge 50\%$ and switching gracefully to the global non-native comparison below the native median.
- **Rarest Word Highlight:** Among cards passed (`good`/`easy`) today with `prevalence_z <= 0.8` (preferring non-technical, non-imputed cards), surfaces the exact empirical native-speaker recognition rate $\Phi(z_w) \times 100\%$.

---

## 6. Stage 5 — Document & Domain Import Engine

**Implementation:** [`backend/verbadiei/services/importer.py`](backend/verbadiei/services/importer.py).

### 6.1 Extraction, Proper-Noun Filtering & POS-Disambiguated Lemmatization
- **Extractors:** PyMuPDF (`pymupdf`) for PDFs with hyphenated line-break rejoining (`vocabu-\nlary` → `vocabulary`); stdlib `zipfile` + XML/HTML parser following `META-INF/container.xml` → OPF `<spine>` reading order for EPUBs; UTF-8/cp1252/Latin-1 decoding for TXT.
- **NER/POS Proper-Noun Filtering & Lemmatization (`spaCy` + `lemminflect`):** Runs lazy-loaded `spacy` (`en_core_web_sm` with `parser` disabled) over paragraph chunks to drop proper nouns (`PROPN` and `PERSON`/`GPE`/`LOC`/`ORG`/`FAC`/`NORP`/`WORK_OF_ART` entities while preserving lowercase common words) and resolves multi-lemma collisions (`left -> leave|left`, `rose -> rise|rose`) via `lemminflect.getLemma(tok.text, upos=tok.pos_)` against `catalog.sqlite`'s `200,327`-entry `inflections` table. Falls back cleanly to an abbreviation-aware (`Dr.`, `Mr.`, `Mrs.`, `Ms.`, `Prof.`, `U.S.`, `St.`) casing filter if the spaCy model is unavailable.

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
1. **Concreteness Gating:** Cards with Brysbaert concreteness rating `concreteness < 3.0` (abstract words such as *albeit*, *able*, *ubiquitous*) skip remote image searches immediately and render a calm atmospheric gradient (`image_min_concreteness = 3.0`).
2. **Query Synthesis:** Extracts up to 2 non-stopword content hints from the card's primary gloss to form a sense-disambiguated query (`"{lemma} {hint1} {hint2}"`), falling back to bare `"{lemma}"` if fewer than 2 hits return.
3. **Provider Cascade:** Queries Wikimedia Commons (`action=query&generator=search&gsrnamespace=6&iiurlwidth=500`, zero API key, compliant User-Agent overridable via `VERBADIEI_USER_AGENT`), optionally filling remaining slots (up to `4`) from Pexels (`PEXELS_API_KEY`) and Unsplash (`UNSPLASH_ACCESS_KEY`).
4. **Filtering & Disk Persistence:** Rejects non-raster MIME types and non-photographic filenames (SVGs, icons, flags, maps, diagrams, PDFs, coats of arms), downloads thumbnails concurrently (`<= 5 MiB` each), stores them permanently under `image_cache/{card_id}/`, deduplicates concurrent requests with a per-card `asyncio.Lock`, and applies TTL negative caching (`24h` for empty hits, `10m` for transient network errors) so offline sessions degrade silently to an atmospheric gradient.

---

## 8. Appendix — Consolidated Parameter Reference

| Subsystem | Parameter | Default | Role | Source |
|---|---|---:|---|---|
| Catalog | `prevalence_z_min` | `-1.0` | Minimum Ghent probit prevalence for inclusion | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `embedding_model` | `BAAI/bge-base-en-v1.5` | 768-dim sentence embedder for clustering, neighbors & calibration | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `sense_merge_threshold` | `0.72` | Cosine similarity cutoff for Stage-3 sense merge | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `max_senses_per_cluster` | `4` | Hard cap on senses per card cluster | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `neighbor_sim_threshold` | `0.78` | Cosine threshold for near-synonym edges | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `max_neighbors_k` | `10` | Max embedding neighbors per card | [`pipeline/config.py`](pipeline/config.py) |
| Catalog | `ecp_false_alarm_range` | `[0.04, 0.35]` | Human false-alarm filter for ECP placement lures | [`pipeline/config.py`](pipeline/config.py) |
| Images | `image_min_concreteness` | `3.0` | Minimum Brysbaert concreteness (`1..5`) for remote image fetch | [`config.py`](backend/verbadiei/config.py) |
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
