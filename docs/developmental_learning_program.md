# JimsAI Developmental Learning Program

Status: living research plan — started 2026-10-08. Companion to `docs/ele_cll_grounding_review.md` (milestone ledger) and `docs/jimsai_llm_free_architecture.md`.

**Decision recorded (2026-10-08):** JimsAI stays a pure, LLM-free system, pursued as a long research program with an honest narrow product (a trustworthy, editable, multilingual memory assistant) shipping along the way.

**Why a developmental frame.** Humans do not learn everything at once. They start with a few innate priors, learn statistics of their input, map words, build constructions, learn whom to trust, consolidate memories, read, reason, and eventually do research — each stage building on the last, with evidence and correction throughout. Decades of developmental and cognitive research describe *how* each stage works and how much input it takes. This program uses that research as the blueprint: each stage names the established findings, what JimsAI already has, what is missing, a falsifiable test with a kill criterion, and the hard constraints that bind it.

---

## 0. Rules of the program (non-negotiable)

1. **Freeze code, grow by data.** Code changes only for genuine bugs or a genuinely missing general mechanism. Capability improves by adding data (corpora, QA pairs, corrections) with code frozen. *(User directive 2026-10-08.)*
2. **Every claim is a learning curve.** Frozen code, data in stages, a fixed held-out set. The curve must rise; a flat curve is a recorded negative result, not something to patch around.
3. **Real, messy, unseen, multilingual data.** Held-out sets nobody on the project wrote (SQuAD v2, NaijaRC Yoruba, BLiMP, …) in at least two languages, one of them low-resource. Templated harnesses (`genuine_eval.py`) guard regressions; they do not prove capability.
4. **Developmentally fair baselines.** Compare at human-scale input (≤100M words, the BabyLM budget) and against published equal-resource baselines (n-gram, small neural) — not against frontier LLMs trained on trillions of tokens.
5. **Learn and unlearn with evidence.** Every learned item keeps provenance; any of it can be inspected, corrected, or removed exactly. Base + workspace + user layers.
6. **Fail-safe.** Unknown ⇒ honest gap, never fabrication. A stage that raises capability but opens a fabrication path does not ship.
7. **No hand-written vocabulary or per-language rules.** Sourced data (Wiktionary, Wikidata, corpora) and learned statistics only.
8. **Record negative results** in this file so they are not re-tried blindly.

---

## 1. The stages

Each stage: **Research** (established findings) · **JimsAI has** · **Gap** · **Test & kill criterion** · **Hard constraints**.

### Stage 0 — Innate priors ("core knowledge")

- **Research.** Infants start with a few core systems — objects, agents, number (approximate magnitude), space/geometry (Spelke & Kinzler, 2007). Exact counting and arithmetic come later, scaffolded by language (Carey, 2009). Everything else is learned.
- **JimsAI has.** The *base* layer: Unicode/orthography handling (NFC, mark folding), symbolic math/physics solver (`math_extract.py`, sympy), physical-consistency checks (M12, `experiments/media`), concept IDs from Wikidata (CLL), sourced grammatical paradigms (`grammar.jsonl`).
- **Gap.** Exact math exists without the earlier layer — mapping quantities in prose to the solver (the "car accelerates from 0 to 20 m/s" word problem still fails).
- **Test.** Word-problem set with locally computed ground truth (generated + real, e.g. GSM8K-style items), ≥2 languages. Kill: if parsing quantities from prose needs per-domain rules, re-scope.
- **Constraints.** Priors must be *few and universal* (the base is shared by every tenant); domain knowledge belongs in later, learned stages.

### Stage 1 — Statistical learning of the input (infancy, 0–12 months)

- **Research.** 8-month-olds segment words from a continuous stream using transitional probabilities alone (Saffran, Aslin & Newport, 1996). Learning is driven by input statistics long before meaning.
- **JimsAI has.** M-DB: the language model as database rows (`experiments/dbmodel/store.py`) — counts, real-time `observe()`, exact `forget()`, per-layer evidence. **Measured:** scales log-linearly (1M→16M English tokens: hard-gap fluency 35.6%→52.4%); a new language learned live with no rebuild (Pidgin 25%→47.5%, Yoruba 12%→50%); unlearning exact. Learned vocabulary signals: question openers from usage (`question_openers.py`), names-vs-ordinary words from casing (`learn_common_from_casing.py`, SQuAD +7.7 pts, log-linear 70.1→77.8% over 0→16M tokens).
- **Gap.** No standard grammatical-knowledge benchmark yet; M-DB not wired into production.
- **Test.** **BLiMP** (Warstadt et al., 2020): 67k grammatical/ungrammatical minimal pairs. Score each pair by M-DB sentence probability. Published references: 5-gram ≈ 61%, LSTM ≈ 70%, GPT-2 ≈ 82%, humans ≈ 89%. Curve over 1M/4M/16M/80M tokens. Kill: if the curve is flat below the n-gram reference, count statistics alone have hit their ceiling — move capacity to Stage 3 constructions.
- **Constraints.** Count models plateau (data sparsity); expect n-gram-level ceilings without generalisation from Stages 2–3. Storage grows ~23 MB per million tokens — production needs a database store, not Lambda `/tmp`.

### Stage 2 — Word learning (12–24 months)

- **Research.** *Fast mapping*: a word's meaning from one or two exposures (Carey & Bartlett, 1978). *Cross-situational learning*: word→referent mappings from co-occurrence across ambiguous scenes (Smith & Yu, 2008). *Mutual exclusivity*: a novel word goes to a novel referent (Markman & Wachtel, 1988). *Incidental learning from context* drives most later vocabulary growth (Nagy, Herman & Anderson, 1985).
- **JimsAI has.** Fast mapping = inline teach (one statement is enough). Mutual exclusivity ≈ "unknown word ⇒ new entity" in CLL. Concepts sourced from Wikidata (CLL lexicon, 41k concepts, en/fr/yo/zh/sw).
- **Gap.** Concepts are *sourced*, not *learned*: a new word's meaning is never inferred from context. Learned similarity (PPMI+SVD) was measured **flat** on SQuAD (see §3) — distributional context alone did not help answer questions.
- **Test.** Few-shot word learning: nonce words introduced in context (1, 2, 4, 8 exposures); probe meaning by category/relation questions; curve over exposures. Cross-lingual: same probe in Yoruba/Pidgin.
- **Constraints.** No embodiment: JimsAI's "scenes" are text and structured data only (symbol-grounding problem, Harnad, 1990). Meaning must ground in Wikidata structure + co-occurrence, which is weaker than perception.

### Stage 3 — Constructions and grammar (2–4 years)

- **Research.** Children learn item-based constructions ("where's the X", "more X") and generalise slowly to abstract ones (Tomasello, 2003; Goldberg, 2006). Sentence frames constrain verb meaning (*syntactic bootstrapping*, Gleitman, 1990). Over-regularisation ("goed") shows rules induced from data (Marcus et al., 1992).
- **JimsAI has.** ELE (`experiments/ele`): construction discovery from raw text without a parser (proven on controlled corpora); construction-based relation extraction at 100% precision on clean frames, abstaining on passive/negated ones (`grammar_relations.py`); M4b realizer that decodes only licensed content.
- **Gap.** Real-corpus construction discovery with self-supervised labels (same relation stated many ways) not yet run at scale; recall on messy prose is 37%.
- **Test.** Relation extraction on real prose with gold relations (Wikidata facts aligned to Wikipedia sentences, already fetched in `experiments/ele/data`); curve over corpus size; precision must stay ≥85% (fabrication guard). Plus BLiMP subsets for argument structure.
- **Constraints.** Construction inventories must be discovered, never hand-listed; every construction keeps its evidence count and can be unlearned.

### Stage 4 — Social learning and trust (3–5 years)

- **Research.** Children track informant reliability and prefer accurate sources (Koenig & Harris, 2005); *epistemic vigilance* filters testimony (Sperber et al., 2010). Theory of mind — modelling what others believe — emerges around age 4 (Wellman, Cross & Watson, 2001). Learning is scaffolded by others within the zone of proximal development (Vygotsky; Wood, Bruner & Ross, 1976).
- **JimsAI has.** Provenance on every signature, `source_trust` at ingest, workspace/user layers, user corrections, contradiction latest-wins, exact unlearning (`forget`, memory delete).
- **Gap.** Trust is *declared* per ingest, not *learned* from each source's track record; no model of what the user already knows.
- **Test.** Conflicting-sources benchmark: sources with known accuracy (generated + real conflicting claims); JimsAI must learn per-source reliability from corrections and prefer reliable sources on held-out conflicts. Curve over number of corrections.
- **Constraints.** Learned trust is per workspace/user (a tenant's corrections must not bias another tenant). Corrections are evidence, not overrides.

### Stage 5 — Memory over a lifetime

- **Research.** Multi-store memory (Atkinson & Shiffrin, 1968). *Complementary learning systems*: fast hippocampal episodic learning + slow neocortical consolidation through interleaved replay, which avoids catastrophic interference (McClelland, McNaughton & O'Reilly, 1995; Kumaran, Hassabis & McClelland, 2016). Retrieval strengthens memory (testing effect, Roediger & Karpicke, 2006); spaced exposure beats massed (Cepeda et al., 2006); forgetting follows a curve (Ebbinghaus, 1885). Learning is driven by prediction error (Rescorla & Wagner, 1972).
- **JimsAI has.** `memory.py` FourLayerMemoryStore (sensory / working / episodic / semantic), world-model promotion of repeated causal patterns (`world_model_promotion.py`), novelty tag at ingest (`senses.py`).
- **Gap.** Layers are assigned once, by a confidence threshold at insert — there is no consolidation over time, no replay, no strengthening on retrieval, no decay. Learning is not weighted by surprise.
- **Test.** Lifelong stream: facts taught, re-taught, contradicted, and left unused over simulated time; measure retention of useful facts, interference between similar facts, and generalisation of repeated patterns into semantic structure. Kill: if consolidation adds fabrication or interference, keep episodic-only.
- **Constraints.** Real-time: consolidation must run incrementally (projection pattern), never as a batch retrain. Everything stays deletable — consolidated structure keeps links to the episodes it came from.

### Stage 6 — Reading comprehension (school age)

- **Research.** *Simple view of reading*: comprehension = decoding × language comprehension (Gough & Tunmer, 1986). Background knowledge is a dominant predictor: weak readers with domain knowledge outperform strong readers without it (Recht & Leslie, 1988).
- **JimsAI has.** Document ingestion, retrieval, claim selection, answer focusing with answer types learned from 75k QA pairs. **Measured (real data):** SQuAD v2 — finds the answer sentence 77.8%, direct answer 31.6%; NaijaRC Yoruba — 11.5% (below the 25% chance rate; 70% abstain).
- **Gap.** Almost no background knowledge (only what users teach); no inference beyond the text ("alájọ" never appears in its story); direct-answer extraction has plateaued at 31.6% regardless of data.
- **Test.** Same boards, plus knowledge-breadth curve: ingest Wikidata/Wikipedia background knowledge in stages (0 → 10k → 100k → 1M facts), frozen code, measure comprehension on held-out passages. This tests Recht & Leslie's finding on JimsAI directly.
- **Constraints.** World knowledge is base-layer, provenance-stamped, licence-clean (CC-BY-SA / CC0); evaluation-only data (NaijaRC, CC-BY-NC) never ships.

### Stage 7 — Reasoning and abstraction (adolescence)

- **Research.** Children learn causal structure from interventions like scientists (Gopnik et al., 2004; the "blicket detector", Gopnik & Sobel, 2000). Abstract knowledge can be learned quickly from structured priors plus evidence — the "blessing of abstraction" (Tenenbaum, Kemp, Griffiths & Goodman, 2011). Analogy is structure mapping between domains (Gentner, 1983). Piaget's assimilation / accommodation: new evidence is fitted to schemas or forces them to change.
- **JimsAI has.** Graph traversal reasoner — sound (0 fabrications) but recall-limited; symbolic solver; projection engine (views over an append-only ledger); verifier-first synthesis (M8 code, M12 physics).
- **Gap.** No causal learning from interventions; analogy (M11 projection + verifier) is roadmap; abstraction from repeated episodes into rules is shallow.
- **Test.** Causal-structure learning tasks with ground truth (blicket-style, generated); analogy with structural-alignment acceptance; each with held-out structures never seen in training.
- **Constraints.** The verifier must gate every projection — novelty without verification is noise.

### Stage 8 — Research and projects (adulthood)

- **Research.** Curiosity and information seeking drive learning toward what is learnable next (Gottlieb, Oudeyer, Lopes & Baranes, 2013; Kidd & Hayden, 2015). Metacognition — knowing what you do not know — improves with age. Curriculum (easy before hard) helps humans; in machine learning its benefit is mixed (Bengio et al., 2009; reported limited gains in the BabyLM challenge, Warstadt et al., 2023).
- **JimsAI has.** Honest gaps with typed gap reports; `autonomous_training_agent.py` and the de-LLM training loop; the GROW policy (a gap becomes a coverage backlog item).
- **Gap.** JimsAI does not yet *choose* what to learn next by expected gain.
- **Test.** Active vs random data selection on the same learning curve (e.g. Stage 6 knowledge ingestion): curiosity-driven selection must reach a target score with less data. Kill: if not better than random, keep random (simpler).
- **Constraints.** Autonomous learning may only add evidence; promotion to shared base knowledge stays human-reviewed.

---

## 2. Hard constraints across all stages

| Constraint | Source |
|---|---|
| No hand-written vocabulary, rule tables, or per-language branches | project directive |
| Any language, incl. low-resource (Yoruba, Pidgin) — sourced or learned data only | project directive |
| Real-time learn + exact unlearn, with provenance; base / workspace / user layers | project directive |
| Fail-safe: gap, never fabricate (P2 must stay 100%) | project directive |
| Freeze code, grow by data; curves on unseen messy data | user directive 2026-10-08 |
| Production latency: median ≤ ~2 s (currently 1.5 s live) | product |
| Lambda: 250 MB unzipped package, 512 MB `/tmp`, 120 s timeout, ~15 s cold start | infrastructure |
| Large learned stores (M-DB ~23 MB / M tokens) need a database tier, not the package | infrastructure |
| Licences: CC0 / CC-BY-SA for shipped data; CC-BY-NC research data evaluation-only | legal |
| No perception or embodiment — meaning grounds in text + Wikidata only | physical limit |
| Count-based models hit data-sparsity ceilings; generalisation must come from learned structure (Stages 2–3) | measured + literature |
| Human-scale input is ~10–100M words by adolescence (Gilkerson et al., 2017; BabyLM); JimsAI already has 80M English tokens on disk | literature |

---

## 3. Measured results and negative results (do not re-try blindly)

- **M-DB fluency scales** (log-linear, 1M→16M) and learns new languages live; unlearning exact. *(Stage 1)*
- **Names vs ordinary words learned from casing** scales log-linearly on SQuAD (70.1→77.8% over 0→16M tokens). Must be *soft* anchors: folding them into common words or dropping them from entity keys each cost ~10 pts. *(Stage 1)*
- **Answer types learned from 75k QA pairs:** direct answers 12.8→29.9% (with proximity). Adding 50 Yoruba pairs: no change. Direct answers plateau at 31.6% from 1M tokens on. *(Stage 6)*
- **Learned similarity (PPMI+SVD, 1.6M–21M tokens): flat to slightly negative on SQuAD.** Default off. The blocker was the entity gate, not paraphrase. *(Stage 2)*
- **Content-word anchoring:** no effect, removed. *(Stage 6)*
- **Unicode NFC + accent folding** were the main Yoruba blockers (2.6→11.5%). *(Stage 0)*
- **BLiMP, count-only M-DB (2026-10-08):** 53.1% / 54.0% / 55.7% at 1M / 4M / 16M tokens (chance 50%; published 5-gram on ~3B words 61.2%). Pure counts at child-scale data barely know grammar. *(Stage 1)*
- **Assembly network v0 (shared word assemblies as rows, `experiments/dbmodel/assemblies.py`, k=512):** held-out perplexity −10.3% / −13.1% / −14.0% vs counts at 1M / 4M / 16M; on contexts never seen in training −20.4% / −29.3% / −35.2%. The gain GROWS with data and the per-4x slope steepens (x0.741/x0.723 vs x0.764/x0.731) — shared representation, the core LLM ingredient, works in inspectable row form. BLiMP unchanged (56.1→56.1 at 16M): 2-word assembly context cannot capture long-range structure. Next: longer assembly context; online local (Hebbian) learning of assemblies; hierarchy. *(Stages 1–3)*
- **Longer assembly context (4 previous assemblies) — negative:** perplexity slightly worse (500.4 vs 492.0 at 1M; 369.9 vs 364.4 at 4M), BLiMP unchanged. Grammar does not come from a longer linear window; it needs structure (Stage 3).
- **Assembly network v1 — LOCAL prediction-driven moves (`experiments/dbmodel/assemblies_local.py`, exchange algorithm, 4 passes):** perplexity vs counts −21% (1M) / −25% (4M), on never-seen contexts −30% / −42.5% — about DOUBLE the global v0 gain; BLiMP +2.0 at 1M (54.9). Per-4x slope x0.724 vs counts x0.764 and v0 x0.741. Moves converge (25k → 7k → 3.1k → 1.7k). Learned mixing weight 0.5 (system relies on assemblies for half of each prediction). Caveat: assemblies group words by sentence behaviour, not meaning ("cat" with "black, hair, skin, pink") — predictive drawers, not semantic ones; understanding questions will need a second, meaning-driven kind. *(Stages 1–2)*
- **v1 at 16M (three-point check, CORRECTS the slope claim):** perplexity 232.5 vs counts 306.5 (−24%; v0 −14%); never-seen contexts −48.5% (growing: −30 / −42.5 / −48.5%). But the OVERALL gain levels off (−21 / −25 / −24%): 4M→16M v1 x0.741 vs counts x0.731 — shared drawers give a constant-factor step, not a steeper scaling law overall (steeper only on unseen contexts). BLiMP 56.0 vs 56.1: the small 1M grammar gain did not hold. LLM-style steep curves come from depth; the untested JimsAI analogue is hierarchy (drawers of drawers) — now the decisive experiment. *(Stages 1–3)*
- **Hierarchy v2 (drawers of drawers, `experiments/dbmodel/assemblies_hier.py`, k1=512, k2=64, level-2 context 4 back):** a further −6% (1M) / −4% (4M) perplexity vs v1 and −10% / −9% on never-seen contexts (total vs counts at 4M: −28%, unseen −48%); learned weights words 0.5 / level-1 0.3 / level-2 0.2. But the extra gain SHRINKS with data, the slope is not steeper (x0.736 vs v1 x0.724), and BLiMP does not move (54.0 / 54.9). Verdict: count-based self-organised drawers, even layered, give constant gains and hit a ceiling — no LLM-like scaling, no grammar. A flat window over coarse units cannot represent structure (which earlier word is the subject). Remaining untested paths: meaning drawers (product: comprehension) and structural learning (Stage 3: ELE constructions with phrase structure) as the final general-intelligence check. *(Stages 1–3)*
- **Meaning drawers (`experiments/concept_model/learn_meaning_drawers.py` → `prototype/jimsai/meaning.py`, local exchange moves maximising I(drawer; passage), 1024 drawers over 123k passages) — NEGATIVE:** drawers are genuinely semantic (cat → cougar/puma/jaguar; oxygen → carbon/nitrogen), but SQuAD 77.8% → 77.8% and NaijaRC 11.5% → 11.5% (kill criterion: < +1 / < +2). Yoruba was under-tested: the passage-spread cut was computed across languages and removed Yoruba content words. Same conclusion as learned similarity: comprehension is not held back by word-meaning matching. `JIMS_MEANING` stays off.
- **Verdict on the drawer approach (all three bars negative):** steeper slope at scale ✗, hierarchy moves grammar ✗, meaning drawers improve comprehension ✗. It gives real, stable gains in predicting language (−28% perplexity, −48% on unseen combinations at 4M) but does not turn into understanding, grammar, or LLM-like scaling. Recommended: focus on the trustworthy memory-assistant product; structural learning (Stage 3) only as one bounded experiment with a kill criterion. *(Stages 1–6)*
- **MLM - JimsAI (Memory Large Model; `experiments/neural/memlm.py`, `live_train.py`) — POSITIVE at 4M (2026-10-10):** small attention core (2 layers, d=192, 7.5M dense params) + 65,536 memory rows (product-key memory, top-32 fire per word = 0.049%; only fired rows updated), learned LIVE on a laptop CPU (Intel HD 620, no GPU) in ONE pass, ~850 words/s, ~20 ms per query. Held-out perplexity on the SAME in-vocabulary tokens (30k vocab) as the count and v1 baselines: 1M 321.5 (counts 368.6, v1 302.3) → 4M **202.2** (counts 265.2, v1 212.3). Per-4x factor x0.63 vs counts x0.72 and v1 x0.70 — the steepest curve measured in this program, and it overtakes the drawers by 4M. BLiMP 53.1 / 51.3 / 54.0 / 57.4 / **58.8** at 0.25 / 0.5 / 1 / 2 / 4M — the first JimsAI mechanism whose grammar score keeps rising (counts reached 55.7 only at 16M; 5-gram reference 61.2). Memory rows ever used: 16.9% → 20.8% (large unused capacity). Reproducible: rerun gave identical numbers. Caveats: single seed; ~5% margin over v1 at 4M; fixed vocabulary. Kill check: the slope must hold at 16M (overnight CPU run) before any GPU spend. *(Stages 1–3)*
- **MLM - JimsAI at 16M — kill check PASSED (2026-10-11):** perplexity 157.8 (8M) / **128.5** (16M) vs v1 158.2 and counts 193.4 at 16M on the same tokens; per-4x factor 4M->16M x0.64 (v1 x0.75, counts x0.73) — the slope held (x0.63 over 1M->4M) while the drawers flattened; lead over v1 grew 5% -> 19%. BLiMP 61.2 (8M) / 60.7 (16M): reached the 5-gram reference (61.2 on ~3B words) at 8M words, then plateaued (2-layer word-level model; depth/subword are the candidate limits). Rows ever fired 27.0%. *(Stages 1–3)*
- **MLM - JimsAI learns Yoruba from small data — POSITIVE (2026-10-11):** same code, `--lang yo`, one pass over 3.9M words on CPU. Perplexity vs count / v1 on identical tokens: 250k 309.7 (252.7 / 231.7), 500k 211.6 (212.7 / 173.9), 1M 155.0 (180.8 / 140.7), 2M 118.3 (148.8 / 115.6), **3.9M 92.5 (125.7 / 97.0)**. Factor 1M->3.9M x0.60 vs v1 x0.69, counts x0.70; crosses the drawers between 2M and 3.9M, as in English. *(Stages 1–3; low-resource)*
- **MLM - JimsAI on Nigerian Pidgin from scratch (0.47M words) — NEGATIVE (2026-10-11):** 457.7 / 319.9 / 253.1 at 100k / 250k / 465k vs counts 272.3 / 215.2 / 175.0 and v1 255.0 / 188.9 / 144.8. Below ~0.5–1M words a from-scratch neural model loses to counts and drawers; crossovers (all three languages): counts at 0.5–1M, drawers at 2–4M words. Next: Pidgin as a separate row table on the English base (transfer). *(low-resource)*
- **Immediate use — the slow model alone cannot use what it was just told (2026-10-12):** on 400 real held-out sentences, hearing the sentence once before changes P(target word) by x1.0 (4M: 0.33% -> 0.33%; 16M: 0.90% -> 0.94%); in-context copying does not emerge at child-scale data. **Fast episodic memory (continuous cache, Grave et al. 2017; `experiments/neural/fast_memory.py`) — POSITIVE:** blending the model with a cache over its own recent hidden states raises told-once P(target) 0.9% -> **20.3%** (~22x); on natural child-directed conversation (BabyLM validation, original order) perplexity 3,122 -> 487 (θ=0.3, λ=0.3 chosen on that conversation text, never on the test; best setting at the grid edge). Fast memory = immediate use; slow rows = lasting skill (complementary learning systems). Caveat: this is reuse of recent patterns (toddler-like echo), not understanding. *(Stages 2, 5)*
- **MLM - JimsAI personal model (`experiments/neural/personal_test.py`) — POSITIVE (2026-10-10):** on the 4M live base, a separate personal row table (same addresses, starts at zero; core and base frozen) learned a new subject (music sentences from far later in the corpus, never studied) LIVE, one sentence per step on CPU. Subject perplexity 178.0 → 176.2 / 174.1 / 170.5 / **167.0** after 100 / 300 / 1000 / 3000 sentences (−6.2%, still falling); general perplexity 194.67 → 194.74 (no forgetting). Deleting the table: every log-probability **bit-for-bit equal** to the base (exact unlearning by construction). Contrast — ordinary fine-tuning of the whole network on the same 3000 sentences (same lr 2e-3, one sentence per step): general perplexity 194.7 → **414.5** (catastrophic forgetting) and subject 216.5 (worse than before), with nothing separate to delete. Caveat: the full-fine-tune contrast was not lr-tuned; a smaller lr would damage less, but the structural point (no isolation, no exact removal) holds. *(Stages 4–5)*
- **Personal rows do NOT learn single facts fast — measured limit (2026-10-10):** taught "my sister lives in toronto" (3 phrasings) repeatedly, P("toronto" | "my sister lives in") rank 2,822 → 2,278 after 50 repetitions at lr 5e-3; at lr 0.1, rank 19 after 50 repetitions (0.21%). Meanwhile an unrelated prediction drifted (P(album | "the band released their first") 6.0% → 10.6% at lr 0.1, 20 reps) because the same rows fire across many contexts. So the neural rows are slow, pattern-level learning (cortex-like); one-shot facts must stay in the evidence memory (hippocampus-like) — complementary learning systems (McClelland, McNaughton & O'Reilly 1995). Consequence: fact-level neural unlearning is not available from these rows as they are; the deletable unit today is the whole personal table. *(Stage 5)*
- **Exact unlearning of a planted secret (`experiments/neural/unlearn_test.py`) — POSITIVE on exactness (2026-10-10):** canary "the secret code is W1 W2 W3" (Carlini et al. 2019 exposure) inserted r times among 1,000 held-out user documents; personal rows learn live with per-row Adam; unlearning = reset the canary's connected component in the document-row graph and replay its remaining documents. In all four settings the result is **bit-for-bit identical** (personal table and every log-probability) to a model trained without the canary. Exposure (bits; base -> learned -> unlearned = never-saw): r=10, lr 0.02: 1.03 -> 1.26 -> 1.14; r=50, lr 0.02: 2.07 -> 2.55 -> 1.89; r=50, lr 0.1: 1.03 -> 2.08 -> 0.97; **r=200, lr 0.1: 2.01 -> >=11.97 (secret ranked first of 2,000 alternatives; estimator ceiling) -> 2.62**. Unlearning 22-68 s on CPU (base retraining: ~2 h for 4M words). Attribution via rows fired on the secret: precision 0.10 / 1.00 / 0.46 / 0.95. Limits: memorization is weak at normal settings (good for privacy, weak as a demo); because the user's documents share rows (757 rows used, component = all documents), unlearning replays the user's whole personal data — provenance-scoped replay saves nothing until row utilisation improves. *(Stage 5)*

---

## 4. Order of work

1. **Stage 1 grounding — BLiMP** on M-DB at 1M / 4M / 16M / 80M tokens against published n-gram and neural references. Cheap, standard, tells us where count statistics top out.
2. **Stage 6 — background-knowledge curve** (Recht & Leslie on JimsAI): Wikidata/Wikipedia knowledge in stages, frozen code, SQuAD + NaijaRC.
3. **Stage 4 — learned source trust** from corrections.
4. **Stage 5 — consolidation over time** (replay, strengthening on retrieval, decay).
5. **Stage 3 — construction discovery on real corpora** with self-supervised labels.
6. Stages 2, 7, 8 as the earlier stages' curves show where generalisation must come from.

## References

Atkinson & Shiffrin (1968). Human memory: a proposed system. · Bengio, Louradour, Collobert & Weston (2009). Curriculum learning. *ICML*. · Carey (2009). *The Origin of Concepts*. · Carey & Bartlett (1978). Acquiring a single new word. · Cepeda et al. (2006). Distributed practice in verbal recall tasks. *Psych. Bulletin*. · Ebbinghaus (1885). *Über das Gedächtnis*. · Gentner (1983). Structure-mapping. *Cognitive Science*. · Gilkerson et al. (2017). Mapping the early language environment using all-day recordings. *AJSLP*. · Gleitman (1990). The structural sources of verb meanings. *Language Acquisition*. · Goldberg (2006). *Constructions at Work*. · Gopnik & Sobel (2000). Detecting blickets. *Child Development*. · Gopnik et al. (2004). A theory of causal learning in children. *Psych. Review*. · Gottlieb, Oudeyer, Lopes & Baranes (2013). Information-seeking, curiosity, and attention. *TiCS*. · Gough & Tunmer (1986). Decoding, reading, and reading disability. · Harnad (1990). The symbol grounding problem. *Physica D*. · Kidd & Hayden (2015). The psychology and neuroscience of curiosity. *Neuron*. · Koenig & Harris (2005). Preschoolers mistrust ignorant and inaccurate speakers. *Child Development*. · Kumaran, Hassabis & McClelland (2016). What learning systems do intelligent agents need? *TiCS*. · Marcus et al. (1992). Overregularization in language acquisition. *Monographs SRCD*. · Markman & Wachtel (1988). Children's use of mutual exclusivity. · McClelland, McNaughton & O'Reilly (1995). Why there are complementary learning systems. *Psych. Review*. · Nagy, Herman & Anderson (1985). Learning words from context. *Reading Research Quarterly*. · Recht & Leslie (1988). Effect of prior knowledge on good and poor readers' memory of text. *J. Educ. Psych*. · Rescorla & Wagner (1972). A theory of Pavlovian conditioning. · Roediger & Karpicke (2006). Test-enhanced learning. *Psych. Science*. · Saffran, Aslin & Newport (1996). Statistical learning by 8-month-old infants. *Science*. · Smith & Yu (2008). Infants rapidly learn word-referent mappings via cross-situational statistics. *Cognition*. · Spelke & Kinzler (2007). Core knowledge. *Developmental Science*. · Sperber et al. (2010). Epistemic vigilance. *Mind & Language*. · Tenenbaum, Kemp, Griffiths & Goodman (2011). How to grow a mind. *Science*. · Tomasello (2003). *Constructing a Language*. · Warstadt et al. (2020). BLiMP. *TACL*. · Warstadt et al. (2023). Findings of the BabyLM Challenge. *CoNLL*. · Wellman, Cross & Watson (2001). Meta-analysis of theory-of-mind development. *Child Development*. · Wood, Bruner & Ross (1976). The role of tutoring in problem solving.
