# MLM - JimsAI: paper plan

**Working title:** *Learning live, forgetting exactly: a memory-row language model with per-user tables, exact unlearning, and child-scale data efficiency on commodity CPUs*

**Status:** 2026-10-10. Experiments E1, E2 and E3 are running. All numbers below are measured, unless they are marked *pending*.

---

## 1. The claim

A language model whose knowledge lives in a large table of memory rows (a small neural core, with only the top-k rows firing per word) can deliver three things:

1. **Live learning:** it learns in a single pass on a laptop CPU, with a data-efficiency curve steeper than count and cluster baselines.
2. **Isolated per-user learning:** each user gets a separate row table on the same addresses, with no damage to general knowledge.
3. **Exact unlearning:** removing a document's influence gives a model that is bit-for-bit identical to one that never saw it. The cost is proportional to the user's own data, never the base corpus.

These properties sit together with an evidence layer (the Verified Cognitive Object, VCO), which keeps generated answers limited to retrieved sources.

## 2. What is new, and what is not

| Not new (cited) | New (what this paper must show) |
|---|---|
| Product-key memory, only top-k rows firing: Lample et al. 2019; memory layers at scale: Berges et al. 2024 | Per-user row tables on the same addresses as the base memory, learned live on a CPU |
| Sparse memory finetuning against forgetting: Lin et al. 2025 | Exact unlearning by replaying the connected component of the document–row graph, verified bit for bit against retraining without the data |
| Removable adapters such as LoRA (Hu et al. 2021); exact unlearning by sharded retraining, SISA (Bourtoule et al. 2021) | Unlearning cost tied to the user's data only. Row provenance from documents to rows to generations |
| Canary exposure: Carlini et al. 2019. BabyLM: Warstadt et al. 2023 | Child-scale results from one pass on a CPU, next to the published BabyLM baselines |
| Complementary learning systems: McClelland, McNaughton & O'Reilly 1995 | A measured split: neural rows learn patterns slowly, and evidence memory holds facts instantly (§4) |

## 3. Experiments

### E1: Does the steep curve hold at 16M words? *(done: PASSED)*

- **Protocol:** one pass over the same English stream, comparing perplexity on identical in-vocabulary held-out tokens against the count store and the self-learned drawers (v1). The 16M drawer baseline is built during the run.
- **Measured so far:**

  | Words | MLM - JimsAI | Drawers (v1) | Counts | BLiMP |
  |---|---|---|---|---|
  | 1M | 321.5 | 302.3 | 368.6 | 54.0 |
  | 4M | **202.2** | 212.3 | 265.2 | 58.8 |
  | 8M | 157.8 | — | — | 61.2 |
  | 16M | **128.5** | 158.2 | 193.4 | 60.7 |

  Lower perplexity is better. Per 4× more data, MLM - JimsAI improves by ×0.63, against ×0.70 for the drawers and ×0.72 for counts.
- **Kill criterion:** the 4M→16M factor must stay below the drawers' factor, and MLM - JimsAI must stay ahead at 16M. Otherwise the scaling claim is dropped.
- **Result:** passed. From 4M to 16M, MLM - JimsAI improved by ×0.64, against ×0.75 for the drawers and ×0.73 for counts. Its lead over the drawers grew from 5% to 19%. The slope held at ×0.63–0.64 over both 4× intervals; the drawers' slope flattened.
- **BLiMP plateau:** 58.8 at 4M, 61.2 at 8M, 60.7 at 16M. Grammar reached the published 5-gram reference (61.2, trained on about 3B words) at 8M words, then levelled off. The likely limit is depth (2 layers) or the word-level vocabulary. This is recorded, not hidden.
- **Memory use:** rows ever fired went from 20.8% at 4M to 25.1% at 8M and 27.0% at 16M.

### E2: Exact unlearning with row provenance (headline) *(done: exact; scoping pending)*

- **Measured (2026-10-10):** in all four settings, the model after unlearning is **bit-for-bit identical** to a model that never saw the canary: both the personal table and every log-probability match.

  | Repeats, learning rate | Exposure (bits): base → learned → unlearned = never saw | Unlearning time | Attribution precision |
  |---|---|---|---|
  | 10, 0.02 | 1.03 → 1.26 → 1.14 | 36 s | 0.10 |
  | 50, 0.02 | 2.07 → 2.55 → 1.89 | 27 s | 1.00 |
  | 50, 0.1 | 1.03 → 2.08 → 0.97 | 68 s | 0.46 |
  | **200, 0.1** | 2.01 → **≥ 11.97** (estimator ceiling) → **2.62** | **22 s** | **0.95** |

- **Scoped replay does not work, for structural reasons (measured 2026-10-12, `row_spread.py`):** the component of a single document covers all 1,000 of a user's documents in every model tested:

  | Model | Rows touched | Rows per document | Component |
  |---|---|---|---|
  | 4M base | 802 | 174 | 1,000 docs |
  | 16M base | 1,658 | 195 | 1,000 docs |
  | Normalized queries + 4 heads | 416 | 120 | 1,000 docs |

  Common words fire the same rows in every document, which links all documents together. The 1M results for normalized queries + 4 heads: perplexity 329.9 against 321.5, BLiMP 55.0 against 54.0, rows ever used 21.1% against 18.1%. Row utilization does not fix the problem.
- **Next designs for deletion cost tied to the deleted item:**
  - (a) **Per-document rows:** each document trains its own small row delta against the base, and output adds the deltas. Deletion means dropping that document's rows: exact, O(1), no replay. The question to measure is quality when deltas are learned independently.
  - (b) **Shards** (Bourtoule et al. 2021): deletion replays only one shard, so cost is about N/S.
- **(a) Per-document rows, measured 2026-10-12 (`doc_rows_test.py`):** settings chosen on a dev split (lr 0.3, 3 steps, sum; best at the grid edge).
  - **Learning:** subject perplexity 182.1 → 179.7 (−1.3%), against 174.3 (−4.3%) for the shared sequential table on the same 1,000 sentences and test. General perplexity 193.2 → 192.4.
  - **Deletion:** removing the canary is **bit-for-bit identical to never seeing it**. It takes 1.1 s, recomputes only the 142 rows that document touched, and needs no training.
  - **Trade-off:** independently learned deltas learn about a third as much, and memorization of the canary is weak (1.03 → 1.37 bits). Higher learning rates and a hybrid (shards of documents) are next.



- **Protocol:**
  - The base is the live 4M model. A user's personal rows learn 1,000 held-out documents plus a canary ("the secret code is W1 W2 W3"), repeated r ∈ {10, 50} times.
  - The optimizer keeps per-row Adam state, so a row's trajectory depends only on the documents that fired it.
  - Unlearning: reset the rows in the canary's connected component of the document–row graph, then replay that component's remaining documents in order.
- **Metrics:**
  - Exposure in bits, for four models: base only, after learning, after unlearning, and a model that never saw the canary.
  - Bit-for-bit equality of the personal table and of all log-probabilities against the never-saw model.
  - Size of the component, and unlearning time against relearning everything.
  - Attribution precision: whether the rows that fire on the secret lead back to the canary documents.
- **Why replay can be exact:** the memory sits in the last block, so which rows fire never depends on personal values. Rows outside the component are untouched by construction.
- **Kill criteria:**
  - Exposure after learning must be measurably above the base. Otherwise there is nothing to unlearn, and the experiment needs more repeats or a higher learning rate.
  - Equality must be exact.

### E3: BabyLM strict-small, 10M words *(done)*

- **Result (one pass, CPU, block-shuffled, 12.0M tokens):**
  - BLiMP-filtered average **55.7** (all 57,812 pairs; 56.4 on pairs whose words are all in the vocabulary). Published multi-epoch GPU baselines: T5-base 58.8, OPT-125m 62.6, RoBERTa-base 69.5.
  - Supplement average **50.2**, against OPT 54.7, RoBERTa 47.5 and T5 43.9.
  - **Per category:** irregular forms 78.2 (beats OPT 67.5 and T5 77.6); anaphor agreement 66.0 (beats OPT 63.8); argument structure 64.9; filler-gap 62.5; determiner-noun 59.8; binding 57.8; control/raising 56.0; S-V agreement 52.7; quantifiers 51.5; island effects 43.8; ellipsis 38.9; NPI licensing 36.7.
  - **Supplement detail:** subject-aux inversion 76.7, turn taking 47.9, hypernym 48.6, QA congruence 39.1 (easy) and 38.8 (tricky).
  - **Weakest areas:** long-range structure (ellipsis, NPI, quantifiers). The depth test (E6) will test this.
  - Next-reply 21.8% and validation perplexity 153.3 at the end of the run.
- An earlier unshuffled run drifted with the current source (validation perplexity 262 → 332 from 5M to 10M words). It is kept as a finding on order effects in live learning.


- **Protocol:** the same model and learning rule, one pass over the BabyLM 2023 strict-small corpus. Scored with the official filtered BLiMP (12 categories, 57k pairs) and the supplement (5 tests), using full-sentence log-probability.
- **Published strict-small averages:** OPT-125m 62.6, RoBERTa-base 69.5, T5-base 58.8 on BLiMP-filtered (BabyLM 2023 README). These were trained with many epochs on GPUs.
- **Reported:** accuracy at 1M, 2.5M, 5M and 10M words, plus accuracy on pairs whose words are all in the vocabulary.
- **Honest framing:** the comparison is single-pass CPU training against multi-epoch GPU baselines. A second run with several passes is reported separately.
- **Kill criterion:** none. This puts the numbers in public context. The paper reports where the model stands.

### E4: Yoruba and Nigerian Pidgin from small data on a CPU *(Yoruba: PASSED; Pidgin from scratch: NEGATIVE)*

- **Yoruba, measured 2026-10-11:** one pass, no Yoruba-specific code, perplexity on identical held-out tokens.

  | Words | MLM - JimsAI | Drawers (v1) | Counts |
  |---|---|---|---|
  | 250k | 309.7 | 231.7 | 252.7 |
  | 500k | 211.6 | 173.9 | 212.7 |
  | 1M | 155.0 | 140.7 | 180.8 |
  | 2M | 118.3 | 115.6 | 148.8 |
  | 3.9M | **92.5** | 97.0 | 125.7 |

  From 1M to 3.9M words, MLM - JimsAI improved by ×0.60, against ×0.69 for the drawers and ×0.70 for counts. The kill criterion (beat counts at the full corpus) is met, and it also beats the drawers. The crossover pattern matches English: behind below about 1M words, then the steepest curve. Rows ever fired: 26.6%. (Learning-speed figures for this run are distorted by the laptop sleeping during it.)
- **Nigerian Pidgin from scratch, measured 2026-10-11 (negative):**

  | Words | MLM - JimsAI | Drawers (v1) | Counts |
  |---|---|---|---|
  | 100k | 457.7 | 255.0 | 272.3 |
  | 250k | 319.9 | 188.9 | 215.2 |
  | 465k (all) | 253.1 | 144.8 | 175.0 |

  With under 0.5M words, learning from nothing loses to both baselines. It closes the gap (×0.79 per doubling, against ×0.77 for the drawers and ×0.81 for counts) but runs out of data. Across all three languages, the crossover with counts falls between 0.5M and 1M words, and with the drawers between 2M and 4M words.
- **Pidgin through the English base, measured 2026-10-12 (`transfer_test.py`):** perplexity on identical English-vocabulary tokens (63.4% of Pidgin tokens are covered).

  | Approach | Pidgin | English (123.0 before) |
  |---|---|---|
  | English base, no Pidgin learning | 1,104.6 | — |
  | Counts / drawers on the same tokens | 100.7 / 85.0 | — |
  | Separate Pidgin row table (core frozen, 4.4 min, 2,091 rows) | 1,024.9 | 124.3 with the table; 123.0 **bit-for-bit** after deletion |
  | Whole network trained on Pidgin | **93.7** | **348.0** |

  - **Transfer works:** starting from English, 0.47M Pidgin words beat counts on the same tokens, where learning from scratch could not.
  - **Rows alone are too weak for a new language:** the frozen core cannot adapt, and training the whole core destroys English.
  - **Next:** a separate, deletable core adapter (low-rank, LoRA-style) plus the row table. Removing it should restore English exactly.


- **Protocol:** one pass over `yo.txt` (4.2M words) and `pcm.txt` (0.48M words), with no language-specific code. Perplexity is compared against count stores on identical tokens at 0.25, 0.5, 1, 2 and 4M words. A cloze test is built automatically from held-out text: choose the right word among frequency-matched distractors.
- **Variant:** learn Yoruba as a separate row table on top of the English base, then delete the table. This tests whether a new language can be added live and removed exactly.
- **Kill criterion:** MLM - JimsAI must beat counts on held-out perplexity at the full Yoruba corpus.

### E6: The kid test (learning live, gradually, the way a child does)

**Claim to test:** fluency, conversation and simple reasoning grow live and gradually, from child-scale data with no internet-scale corpus, and what is learned can be used immediately.

1. **Immediate use.**
   - **Measured:** the slow model alone gains ×1.0 from hearing something once. With the fast episodic memory, P(target) rises from 0.9% to **20.3%**.
   - **Next:** consolidation. Patterns used repeatedly are written into the personal rows ("sleep"). Then measure how long a told fact stays usable, both with and without consolidation.
2. **Conversation, learned from how it is spoken to.**
   - Live training on conversational data, starting with the BabyLM corpus's child-directed speech, dialogues and subtitles.
   - At each checkpoint, measure: (a) next-reply selection, where the model picks the true reply from 10 candidates drawn from unseen dialogues; (b) the BabyLM turn-taking and QA-congruence tests; (c) sample replies, shown as the model learns.
3. **Taught by correction.**
   - The model replies, and a teacher's correction is learned live, in the fast memory and the personal rows.
   - Measure: improvement on new, similar exchanges, both immediately and after consolidation.
4. **Simple reasoning.**
   - Tracking entities across short unseen stories ("who has what, where someone went"), built from held-out text rather than templates.
   - Accuracy is measured as learning proceeds.

**Kill criterion:** each skill must rise with words studied, with no plateau, from 1M to 10M words. A skill that stays flat is reported as not emerging at child scale.

**Measured so far (2026-10-12):**

- **Understanding: LAMBADA** (5,153 novel passages; target word in vocabulary in 82.3% of passages).

  | Model | Model alone | With fast memory |
  |---|---|---|
  | 4M words | 0.0% | 11.2% |
  | 16M words | 0.02% | 8.3% |

  Passage-level understanding has not emerged. The fast memory's gain comes from reusing earlier words in the passage, and it does not grow from 4M to 16M. This is **not yet passing**. For scale, GPT-2 small scores about 46% on a differently processed version of the test.
- **World knowledge and reasoning: EWoK-core-1.0** (4,374 items, 11 domains).

  | Model | Per-comparison accuracy | Both comparisons right |
  |---|---|---|
  | Untrained | 49.2% | 5.6% |
  | 4M words | 49.8% | 4.0% |
  | 16M words | 49.7% | 3.9% |

  All domains fall between 46% and 53%: chance, with no growth. The low "both right" rate shows a context-level bias: one context raises every target. **Negative.**
- **Consolidation, corrected run:**
  - Told once: top-10 recall 66.5% (5.5% if never told).
  - After a day of 1,000 other sentences without sleep: 5.0%. The fact is forgotten from the capacity-limited store.
  - Sleep (replaying only the day's facts into the personal rows; general perplexity 121 before):

    | Replays, learning rate | Top-10 recall | After the next day | General perplexity |
    |---|---|---|---|
    | 5, 0.02 | 6.0% | 5.0% | 120.0 |
    | 20, 0.02 | 6.0% | 5.0% | 124.9 |
    | 20, 0.1 | 7.0% | 6.5% | 146.0 |
    | 50, 0.1 | **9.5%** | **9.0%** | **165.6** |

    Facts consolidated by strong sleep survive the next day, but replaying only new material damages general knowledge by 37%. This is catastrophic interference.
  - **Interleaved sleep** (one ordinary, already-studied sentence per fact; McClelland et al. 1995):

    | Replays | Top-10 recall | After the next day | General perplexity |
    |---|---|---|---|
    | 20 | 6.5% | 6.0% | 137.6 |
    | 50 | 7.5% | 6.5% | 147.2 |

    Interleaving cuts the damage by about 40% (+26 against +45 perplexity at 50 replays), but retention also drops. The personal rows are shared across all contexts, so writing specific facts into them always interferes.
  - **Design conclusion:** specific facts belong in a persistent episodic store: the fast memory, kept per user rather than capacity-limited. It gives immediate use and exact deletion by row. The neural rows are for gradual skills and patterns, which is the complementary-learning-systems split, with JimsAI's evidence memory as the long-term fact store.
- **Conversation is growing (BabyLM block-shuffled run, in progress):**

  | Words | Next-reply selection (chance 10%) | Validation perplexity |
  |---|---|---|
  | 1M | 12.2% | 288.2 |
  | 2.5M | 15.2% | 228.1 |
  | 5M | **21.0%** | 183.3 |
  | 10M | 20.8% | 166.2 |

  This is the first kid-test skill that rises with words studied, but it **levels off from 5M to 10M** (21.0% → 20.8%) while perplexity and BLiMP keep improving. The block shuffle also removed the drift seen earlier (perplexity 183 at 5M, against 262 unshuffled).
- **Needle test: how far a told fact reaches** (permanent episodic store blending all entries; `needle_test.py`).

  | Condition | Top-10 recall | Store entries |
  |---|---|---|
  | Never told | 5.5% | — |
  | Told once | 66.5% | — |
  | After 1,000 other sentences (~25k words) | 19.0% | 30k |
  | After 5,000 (~110k words) | 8.5% | 138k |
  | After 20,000 (~500k words) | 6.0% | 543k |

  Nothing is deleted. Recall fades because blending every entry lets many weak matches crowd out the right one.
- **Nearest-32 lookup** (kNN-LM, Khandelwal et al. 2020; k taken from the literature and not tuned here; θ and λ unchanged):

  | Condition | Top-10 recall | Top-1 |
  |---|---|---|
  | Told once | **99.0%** | 30.5% |
  | After ~25k words | **93.5%** | 14.0% |
  | After ~110k words | **78.5%** | 6.0% |
  | After ~500k words (543k entries) | **59.0%** | 3.0% |

  Memory reach goes from about 25k words to more than 500k words, against a model window of 64 tokens. **Caveat:** the probes are exact prefixes of the told sentences, so this measures recall, not understanding of paraphrased questions.
- **Lasting memory with understanding** (`paragraph_recall.py`: 60 SQuAD v2 paragraphs told once, then a reworded real question; 10 candidate answers; chance 10%; 16M model, nearest-32 store):
  - **First version, confounded:** distractors came from untold paragraphs. Told 48.3%, after ~110k words 43.3%, never told 13.3%. The model picked answers by recognizing recently heard words.
  - **Fair version:** distractors are the other told paragraphs' answers. Never told 16.7%, told 11.7%, after ~25k words 10.0%, after ~110k words 13.3%. All at chance.
  - Exact recall persists (needle test), but answering a reworded question from memory needs understanding, which has not emerged. This is the same gap as LAMBADA and EWoK.
  - **The 5-pass 6-layer model** (breakthrough recipe): never told **30.0%** (three times chance; z ≈ 5 with 60 items); told 18.3% at every distance.
    - Question comprehension has started: from the question alone the model picks the right kind of answer (dates for "when", people for "who").
    - The episodic store hurts here, because every candidate was heard. Blending in memory pulls toward any heard word.
    - **Open:** linking a question to the right stored paragraph, rather than blending all memories.
- **Remember AND understand: CLL links, MLM reads** (`paragraph_linked.py`, 60 SQuAD paragraphs, reworded questions, 10 candidates, chance 10%).
  - The CLL concept index links the question to its paragraph **80.0%** of the time among the told paragraphs, and **78.3%** with 5,000 unrelated sentences added. Raw hidden-state memory was at chance.

  | Condition | 6 layers (5 passes) | 10 layers (grown, `grow_a`) |
  |---|---|---|
  | Question only | 31.7% | 30.0% |
  | True paragraph read in context | 30.0% | **40.0%** |
  | CLL-linked among told | 28.3% | **38.3%** |
  | CLL-linked among told + 5,000 sentences | 28.3% | **36.7%** |
  | Random told paragraph (control) | 16.7% | 18.3% |

  - The 10-layer model uses what it reads: the right paragraph helps, a wrong one hurts. CLL retrieval delivers nearly all of the oracle gain.
  - Reading comprehension appears with the larger model.
  - **Confirmed with 300 paragraphs** (SE ≈ 2.5 points). CLL links correctly 74.3% among told, 72.7% with 5,000 sentences added.

    | Condition | Grown 10 layers (`grow_a`) | Rebuilt 10 layers (`grow_c`) | 6 layers (5 passes) |
    |---|---|---|---|
    | Question only | 25.7% | 23.3% | 23.7% |
    | True paragraph | **39.0%** | 36.3% | 31.7% |
    | CLL-linked among told | **35.0%** | 34.7% | 29.0% |
    | CLL-linked + 5,000 sentences | **34.7%** | 34.0% | 29.0% |
    | Random paragraph | 17.7% | 15.3% | 18.3% |

    - Reading the right text adds 8–13 points and a wrong text removes 6–8: the models use what they read.
    - CLL retrieval plus MLM reading lifts accuracy from about 25% to about 35% and holds with thousands of distractors.
    - Ten layers read better than six. The grown model reads slightly better than the rebuilt one (39.0% against 36.3%).
  - **After 100M new words, and after school** (Kaggle T4, second account, 78 s; n = 300; CLL linking unchanged at 74.3% / 72.7%):

    | Condition | Grown on 10M (`grow_a`) | Grown on 100M (`new_grow`) | + school (`school2`) |
    |---|---|---|---|
    | Question only | 25.7% | 28.3% | **34.7%** |
    | True paragraph | 39.0% | **59.0%** | **61.0%** |
    | CLL-linked among told | 35.0% | **52.0%** | **52.7%** |
    | CLL-linked + 5,000 sentences | 34.7% | **51.3%** | **53.0%** |
    | Random paragraph | 17.7% | 22.3% | 25.3% |

    - **Reading comprehension rises from 39% to 59% with new experience,** for the same lifetime brain. The complete remember-and-understand loop now answers more than half of the reworded questions (chance 10%).
    - School adds question understanding (28.3% → 34.7% from the question alone).
  - **Real-world check: Natural Questions** (300 real Google search queries via MRQA; long documents stored as ~200-word chunks that CLL must find; Kaggle T4, second account).

    | Condition | `school2` | `new_grow` |
    |---|---|---|
    | Question only | 30.3% | 30.0% |
    | True paragraph | **58.3%** | 57.7% |
    | CLL-linked among told | 45.0% | 42.7% |
    | CLL-linked + 5,000 sentences | 43.7% | 41.0% |
    | Random paragraph | 23.7% | 23.0% |

    - CLL links correctly **58.3%** (SQuAD: 74.3%) and 56.0% with 5,000 sentences added.
    - **Reading holds on real queries** (58% against 61% on SQuAD). **Finding the memory is the weak link:** real queries share fewer words with the answer text.
    - **Re-ranking CLL's top 5 by query likelihood** (`school2`):
      - The right memory is in CLL's top 5 **71.3%** of the time, against 58.3% top-1.
      - The brain's choice is right **54.3%** of the time (worse than CLL top-1), and 44.7% with 5,000 sentences added.
      - Answers move slightly: 45.0 → **48.0%**, and 43.7 → 44.7%.
      - "Which memory makes the question most predictable" is a weak chooser for this brain.
      - **Choosing among the top 5 by answer-pointer confidence** (`school2` pointer, 100 questions) — **negative:**
        - Picked the right memory: NQ 28% (CLL top-1 about 58%); TriviaQA 25%; SQuAD 42%.
        - Answer F1 drops (NQ 19.8 → 11.2).
        - Pointer confidence is not comparable across chunks: some answer-like span scores high in almost any chunk.
      - **Verdict:** brain re-ranking failed twice (query likelihood, answer confidence), so CLL top-1 stays the memory finder.
      - **Learned relevance judge** (`relevance_judge.py`, `school2`, top 2 layers, listwise over the true paragraph + 2 same-article look-alikes + 1 random; 40k SQuAD-train questions, 1 pass; T4 27 min).
        - Loss 1.37 → 0.89 (chance 1.39), still falling.
        - Picked right, against CLL top-1 and the CLL top-5 ceiling:

          | Set | Judge | CLL top-1 | Top-5 ceiling |
          |---|---|---|---|
          | NQ | 38% | **66%** | 81% |
          | TriviaQA-web | 33% | **59%** | 87% |
          | SQuAD | 62% | **83%** | 90% |

        - **CLL's concept matching remains the stronger finder.**
        - **Full training** (86k questions × 2 passes, loss 0.62; T4 109 min) **plus fusion** (CLL score + w × judge score, w chosen on 100 separate calibration questions per set). Picked right:

          | Set | Judge | Fusion | Calibrated w | CLL top-1 |
          |---|---|---|---|---|
          | NQ | 46% | 66% | **0** | **66%** |
          | TriviaQA-web | 33% | 59% | **0** | **59%** |
          | SQuAD | 64% | 80% | 1 | **83%** |

        - **Calibration gives the judge zero weight on real queries.** A judge trained on SQuAD's annotator-written questions does not transfer to real search queries.
        - **CLL concept matching stays the best memory finder.**
        - **Next:** train the judge on real NQ-train queries (separate from the test), or improve CLL's handling of real query phrasing, learned from data.
- **Console** (`jimsai_console.py`): tell / ask / memories / forget, on a laptop CPU (~1 s per answer). It uses the CLL memory finder, the schooled 10-layer brain plus its pointer, and a refusal threshold.
  - **Test drive, 6 questions in the user's style:**
    - right: "which country has most of the amazon" → brazil; "wen did tesla move to america" → 1884;
    - wrong:
      - "capital of nigeria now" → lagos (the memory says Abuja since 1991);
      - "where does grace work" → ibadan (where she lives);
      - "who invented the telephone" (not in memory) and a question about a forgotten memory were both answered from unrelated memories instead of refused.
    - Forgetting itself worked.
  - **Refusal calibration** (`calibrate_refusal.py`, 300 held-out SQuAD + NQ questions, each with its true memory and an unrelated one, balanced accuracy): threshold −2.72; balanced accuracy only **0.635**.
    - It answers 76.7% with the true memory but refuses just 50.3% with an unrelated memory.
    - Pointer confidence alone cannot tell a fitting memory from an unfitting one.
  - **Learned refusal** (`learned_refusal.py`): 300 held-out questions; each asked of a store that holds its answer, and of the same store with the answer removed (600 cases). Logistic model over CLL coverage, CLL lead and pointer confidence, trained on half and tested on the other half.
    - Balanced accuracy: pointer confidence alone **0.567**; CLL coverage alone **0.797**; three signals **0.814**. It answers 82.7% when it should and refuses 80.0% when it should.
    - **CLL's measure of how much of the question's meaning a memory covers is the key "do I know this?" signal.**
    - Console test drive rerun: brazil ✓, 1884 ✓, the telephone question (not in memory) → "I don't know" ✓, the forgotten memory → "I don't know" ✓, "where does grace work" → "I don't know" (over-cautious), "capital of nigeria now" → lagos ✗ (reasoning). It no longer gives confident wrong answers from unrelated memories.
  - **Hearing tell / ask / do** (`intent_head.py`): the console needed command words; now a 3-way head on the frozen brain learns it from data: BabyLM conversation lines ('?' vs '.', the mark removed from 70% of them), SQuAD questions vs sentences, and MASSIVE (Amazon, real assistant requests; its dataset labels mapped to tell/ask/do). Held out: real Google queries vs web sentences **91.6%**; MASSIVE test **88.5%** (do 93.1%, ask 85.8%, tell "i like jazz" 47.5%: few examples); bare conversation lines 80.9%. A two-way version scored 94.9% / 84.5% but stored "tell me my age" as a fact. 15/15 messy console lines heard right.
    - Bug found on the way: the head must run on the brain it was trained on (the pointer-tuned brain scored every line as a statement).
    - Answering personal memories is now the weak link (about 4/10 right). Diagnosis: CLL drops or mis-senses unknown names ("tolu" gets a concept in the question but none in the memory), has no is-a step ("food" does not reach "jollof rice"), and lets a shared common concept ("work") pick the wrong memory. The answers are copied fragments, not replies.
  - **Judge trained on real queries** (86k Natural Questions TRAIN queries, word-overlap hard negatives, 2 epochs, T4 on Kaggle account 2): NQ judge alone 63% vs CLL 66%; CLL+judge fused **70%** (calibrated weight 1.0; +4 points at n=100, inside noise). TriviaQA-web: judge 26% (near the 20% chance of 5), fusion weight 0, stays 59%. SQuAD: judge 50%, fused 81% vs CLL 83%. **Training on real queries helps only on the same kind of queries; it does not carry over to messy web pages. CLL stays the memory finder.**
  - **Wide brain grown on Wikipedia mixed 50/50 with everyday text** (`wide_wikimix`: wide_school grown +4 layers, 190M more words, lifetime 498M words, keep-best off, 5 T4-hours): mixing prevented the damage of Wikipedia-only growth (everyday perplexity 47.2 → 47.7, BLiMP 75.9 → 76.1) but added nothing measurable: EWoK 51.5 → 52.2% (chance 50), next reply 51.8 → 50.0%, LAMBADA with fast memory 13.0 → 8.2%. **Negative: at this size, reading more encyclopedia text does not produce world-knowledge reasoning.** GPU goes to the memory/answering path instead.
  - **Word-vote memory finder** (`memory_index.py`): one vote per question word, matched through its CLL meanings or the word itself; weight = rarity in 1M lines of everyday text (learned) × rarity in the store. Fixes words missing from the lexicon ("nurse", short names), per-sense over-voting ("work" = 4 votes) and query-only typo repair.
    - **LoCoMo** (`locomo_recall.py`; long multi-session personal conversations, 1,536 questions, every turn a memory): right turn first **21.3% → 36.8%**, in top 5 **37.0% → 57.6%**. Every kind of question rises: single-hop 21.0 → 39.1, temporal 32.4 → 46.1, multi-hop 13.5 → 25.2, inference 8.7 → 19.6.
    - Real-world sets, top-1: SQuAD 83 → 91 (n=100); **Natural Questions 58.7 → 75.0 (n=300)**; TriviaQA-web 56.3 → 54.7 (n=300; a tie within noise).
  - **"I don't know" across memory-store sizes:** a decision fit only on 300-memory stores refused "how old am i" with 1 memory stored. Trained on stores of 1, 3, 10 and 300 memories, answer present or removed (2,400 cases, half held out): balanced accuracy **0.921**. By size: 1 → 0.957, 3 → 0.943, 10 → 0.932, 300 → 0.850. It answers 90.0% when it should and refuses 94.1% when it should. The lead is now measured against the whole question's weight (a matched "is" no longer counts as a 100% lead).
    - Console rerun (16 messy lines): hears 16/16 right; no wrong memory picked. Right: 23 years old, aji, rice, "I don't know" for france/telephone. Wrong spans from the right memory: "what does tolu do" → "uch ibadan", "remind me what my sister does" → "tolu" (pointer trained on Wikipedia). Too cautious: "tell me my age", "whats my job", "where does my sister work". These need meaning links (age ~ years old, job ~ engineer, work ~ nurse) and a pointer schooled on conversational questions.
  - **Answer pointer schooled on conversation** (`conv_pointer.py`; SQuAD 60k + CoQA 69k, tune 2, T4). F1 with the right memory given, before → after, same held-out questions:
    - school2: SQuAD 36.5 → 30.2, NQ 35.8 → 36.7, CoQA 30.0 → 33.8, **LoCoMo 51.1 → 47.9** (negative: worse on personal memory).
    - wide_school (12L × 384): SQuAD 36.2 → 34.4, NQ 38.6 → 35.9, CoQA 24.8 → 29.0, **LoCoMo 54.3 → 56.4** (exact 32.3 → 36.4%). Best mean (38.9) and best on personal memory, so it is picked for the server by `mlm/pick.py`.
    - The wider brain benefits from conversational schooling; the narrow one loses Wikipedia skill without gaining personal-memory skill.
  - **The brain learns to find memories** (`dense_finder.py`; school2 encoder, 254k real question→memory pairs from SQuAD, CoQA and NQ train, one 5-minute pass). Tested on LoCoMo conversations 2–9 (1,305 questions; fusion weight set on conversations 0–1), first pick right:
    - rule 36.5%, learned alone 19.7%, **rule + learned 39.8%** (top 5: 57.5 / 37.0 / **60.9**).
    - NQ 75.0 / 55.0 / **78.0**; TriviaQA-web 54.7 / 33.0 / 55.3.
    - The brain alone does not beat the rule, but it adds what the rule misses. Picked as the server's finder.
  - **Splitting several requests** (`multi_intent.py`; token-level boundary head on the frozen brain, trained on merged real conversation lines and stitched MASSIVE requests): MixSNIPS requests counted right 43.1% (always-one baseline 20.5%), every part heard right 19.2%; MixATIS 41.1% (17.3%). Conversation boundary precision 25.8%, recall 42.4%; it chops ordinary messages ("my sister | tolu is a nurse"). **Negative: not switched on.** The pick rule now also needs at least 80% boundary precision, so it cannot break single messages.
  - **Withdrawn: a word-link table** (question word → answer-sentence word PMI from SQuAD + CoQA). It was a counting table beside the brain, not learning inside it. Counted once per document, almost nothing survived (age → bronze, food → cuisine). Deleted, never used.
  - **End to end on long personal conversations** (`mlm/e2e_eval.py`; LoCoMo conversations 2–9, every turn a memory, find → read → decide). Answerable questions (1,224): right / wrong / refused. Questions whose fact is not in the conversation (375): refused / made up.
    - Current pair (school2 pointer + word vote): **5.6 / 30.6 / 63.8; made up 34.1%.**
    - New pair (wide conversational pointer + rule+learned finder): 10.1 / 56.6 / 33.3; made up 63.7%.
    - **Negative: the earlier "0% made up" (real Google queries) does not hold on personal conversations.** The "I don't know" model learned on Wikipedia/search data does not transfer to chat memories, where wrong memories look plausible. The server keeps the current pair (fewer wrong answers). Next: learn the decision on conversations (`mlm/conv_refusal.py`).
  - **Faster reading** (`babylm_train.py --fast`, now the default on GPU). Changes: the same batches with text prepared once, fp16 mixed precision with loss scaling, fused optimizer, fast attention kernels computed with the same weights (identical outputs, checked).
    - Training-step throughput only (`learn_words_per_s`; excludes text preparation, which the original loop does inside the loop but outside this timer, and checkpoint evaluation): small brain (10L × 192) 45,178 → 106,541 words/s (2.4×); wide brain (12L × 384) 13,651 → 53,230 (3.9×).
    - **End to end, total time for the same words, honestly compared:** small 20M words 8.8 → 5.6 min (**1.6×**); wide 10M words 14.3 → 6.5 min (**2.2×**). The wide fast run's 6.5 min = 3.1 min of training + one-time text preparation + 2 checkpoint evaluations (~1.1 min each).
    - Quality at equal words, two seeds per arm (small brain, 20M words): perplexity 121.7 vs 122.2, next reply 30.1 vs 29.8, BLiMP 61.8 vs 61.5. Seed-to-seed spread is 6.1 perplexity, so there is no quality drop. EWoK and LAMBADA are equal.
    - Corrected weekly estimate: Kaggle gives 30 GPU-hours per account per week (not 168). Upper bound at training-step speed: about 5.7B words/week per account; this short test's end-to-end rate gives about 2.8B. **The real long-run rate must be measured (GPU utilisation, data loading, evaluation cadence, session limits) before it is used for any schedule.** An earlier "4.6B/week on one T4" was wrong.
  - **Faster live learning** (`mlm/brain.py`): the memory block is last, so everything before its rows is computed once (`memlm.before_memory`). Same rows, deltas equal within 1e-6, **about 2.3× faster** per memory on CPU. Exact forgetting is unaffected (it uses the stored deltas).
  - **CLL out of the finder** (`finder_ablation.py`): words-only vs with the CLL concept layer, same held-out questions. LoCoMo first pick 36.8 vs 36.5 (rule + learned 39.9 vs 39.8), top 5 58.7 vs 57.8, TriviaQA-web 56.0 vs 54.7, NQ 73.3 vs 75.0 (within noise). End to end with each finder's own "I don't know": words-only is equal or better, and the whole path runs 2.5–4× faster. **All CLL hand rules (anagram typo repair, name guesses from length and capitals, sentence-start rules, word lists) leave the answer path;** the server finder is words-only.
  - **"I don't know" across regimes** (LoCoMo conversations 2–9, made-up rate when the fact is absent):
    - Trained on Wikipedia/search stores of all sizes: full conversations 64.5%; stores of 1 / 3 / 10 / 30 memories 0.6 / 3.8 / 4.1 / 10.6%.
    - Trained on full conversations only: full 26.7% (right 5.6, wrong 19.0), but it answered "who is the president of france" from a single unrelated memory.
    - Trained on conversations of all sizes: full 36.5% (right 8.1, wrong 31.3); small 7.4 / 8.6 / 8.4 / 11.4%.
    - **A three-signal logistic decision cannot serve both a 3-memory brain and a 500-memory one.** The pick rule must score full and small stores together (a new person's brain starts small). The server keeps the configuration proven at every size until the learned verifier (`verify_head.py`) reports.
  - **The brain judges its own answer** (`verify_head.py`, Kaggle T4). school2 (top 2 layers adapt) reads "question : … memory : … answer : …" and predicts whether the answer is right; no hand-chosen signals.
    - Trained on 98,099 real pipeline answers (14,357 right): SQuAD and CoQA train questions at stores of 1/3/10/30 memories, answer present or removed, plus LoCoMo conversations 0–1.
    - LoCoMo conversations 2–9, full conversations, right / wrong / made up:
      - three signals on the same cases: 7.5 / 29.4 / 38.9;
      - **learned verifier: 3.6 / 12.9 / 18.4.**
    - Small stores (score = right − wrong − made up), three signals vs verifier: 3 memories −13.2 vs −7.3; 10 memories −14.5 vs −11.3; 30 memories −19.7 vs −13.4. One memory: 0.0 vs −6.1 (the verifier makes up 6.1% there).
    - Mean over full + small: −21.6 vs **−13.2**. Picked for the server.
    - Caveat: part of the gain is caution (it refuses 83% of answerable questions; right falls from 5.6% to 3.6%). The ceiling is upstream: when it answers, it is right too rarely, which is a finding/reading-quality limit for scale to address.
- **Depth test: 6 layers against 2, BabyLM, one pass, CPU** (2026-10-12).

  | Model | Perplexity | Next reply | BLiMP (full) | Supplement | LAMBADA, alone / fast memory | EWoK |
  |---|---|---|---|---|---|---|
  | 6 layers, 5M words | 204.9 | 19.4% | 52.3 | 51.6 | 0% / 7.0% | 49.6% |
  | 2 layers, 5M words | 183.3 | 21.0% | — | — | — | — |
  | 2 layers, 12M words | 153.3 | 21.8% | 55.7 | 50.2 | 0% / 6.7% | 48.1% |

  The 6-layer model improves faster (×0.70 against ×0.79 per checkpoint) but has not caught up after one pass. Understanding (LAMBADA) and reasoning (EWoK) do not move. **Depth with one pass is negative.** Depth with several passes is the next test (GPU).
- **BREAKTHROUGH: depth + window + repetition** (Kaggle free CPU, 2026-10-13). BabyLM strict-small (12M tokens) heard 5 times (~60M words, roughly a 5–6-year-old's exposure). Same code; full official evaluation at the end.

  **6 layers, 256-token window, ALiBi, 5 passes:**

  | After pass | Perplexity | Next reply (chance 10%) | BLiMP (sample) |
  |---|---|---|---|
  | 1 | 158.7 | 26.0% | 56.8 |
  | 2 | 111.7 | 32.6% | 61.0 |
  | 3 | 96.2 | 37.4% | 62.2 |
  | 4 | 89.1 | 42.0% | 66.0 |
  | 5 | **85.4** | **42.2%** | **68.5** (full 57,812 pairs) |

  - Supplement 54.1. LAMBADA: 0.02% alone, **13.97% with fast memory** (2-layer one-pass model: 6.7%). EWoK 50.3% (chance).
  - **BLiMP per category:** anaphor 87.4, quantifiers **81.9**, determiner-noun 80.4, irregular 91.6, argument structure 68.9, filler-gap 65.6, binding 64.5, S-V agreement 63.7, control/raising 60.4, NPI **57.4**, ellipsis **56.5**, islands 44.1.
  - **Control: 2 layers, 64-token window, 5 passes:** perplexity 129.3; next reply 20.0 → 24.6 → 24.2 → 24.2 → 23.6% (plateau); BLiMP 59.4; supplement 53.4; LAMBADA with fast memory 0.72%; EWoK 48.3%.
  - **Reading:**
    - The conversation plateau breaks only with depth and window, and the gain grows with every pass.
    - BabyLM grammar 68.5 beats the published multi-epoch GPU baselines T5-base (58.8) and OPT-125m (62.6), and nearly matches RoBERTa-base (69.5). The long-range categories (quantifiers, NPI, ellipsis) gain the most.
    - World knowledge and reasoning (EWoK) remain at chance.
  - **Window ablation** (6 layers, **64-token** learned-position window, 5 passes, Kaggle CPU):
    - Results: perplexity **80.9** (256-token run: 85.4); next reply **35.4%** (256: 42.2%); BLiMP 67.5 (256: 68.5); supplement **58.5** (256: 54.1); LAMBADA with fast memory 12.0% (256: 14.0%); EWoK 50.4%.
    - **Depth drives most of the gain.** At the same 64-token window, going from 2 to 6 layers moves next reply 23.6 → 35.4% and BLiMP 59.4 → 67.5.
    - **The long window adds conversation** (+6.8 points) and some passage understanding.
    - The short window has better perplexity on validation lines (mostly short utterances) and takes 4× more update steps per pass (4k against 16k tokens per batch).
- **20 passes over the same 10M words: repetition helps up to ~8 passes, then the model memorizes** (Kaggle T4, 68 min).

  | Passes | Perplexity | Next reply | BLiMP |
  |---|---|---|---|
  | 2 | 111.8 | 34.2% | 61.5 |
  | 4 | 89.6 | 41.6% | 65.3 |
  | **8** | **82.3** | **43.2%** | **68.3** |
  | 12 | 83.8 | 42.0% | 65.6 |
  | 16 | 86.4 | 39.8% | 65.5 |
  | 20 | 89.3 | 38.6% | 67.3 (full) |

  - At 20 passes: supplement **57.9** (beats every published baseline; OPT 54.7); LAMBADA with fast memory 10.95% (14.0% at 5 passes); EWoK 49.9%.
  - The ceiling is the data, as arm A also showed. A child does not reread one corpus 20 times.
  - **9 passes** (Kaggle CPU, independent run): next reply 34.4 / 43.6 / 45.6 / **45.8%** at 2 / 4 / 6 / 8 passes, then 44.4% at 9. BLiMP 67.9; supplement 56.3; LAMBADA with fast memory 13.6%; EWoK 49.6%. The peak at about 8 passes is confirmed.
  - **Fixes added** (general, no rules): keep the best held-out checkpoint (`--keep-best`, default on); residual dropout (`--dropout`); weight decay (`--wd`); and new experience from the BabyLM 100M track.
- **Grow to 16 layers and read the 100M corpus again** (dropout 0.1, keep-best; T4, 79 min; lifetime 297M words at the best checkpoint).
  - From 63.7 / 51.8% to the best **59.9 / 54.8%** at +100M; BLiMP 72.9 (full); supplement 57.9.
  - LAMBADA 0.45% alone, 12.5% with fast memory. **EWoK 50.1%: unchanged.**
- **Is EWoK's chance score a vocabulary artifact? No.** Only 2.5% of EWoK tokens are unknown to the model; the words that differ between the contexts are all unknown in only 0.7% of items (4.7% for the targets).
  - EWoK stays at chance from 2 to 16 layers and from 10M to 300M words, while every other measure improves: **world-knowledge inference does not emerge from child-scale text in this model.**
  - **Next:** test JimsAI's own reasoning layer (concepts and relations learned from text, inference over them, MLM voicing the result), evaluated on EWoK and never trained on it.
- **School stage, round 1** (QA examples mixed 1:1 **by line**, lr 2e-3) — **negative, with a lesson:**
  - General skill degraded (perplexity 63.7 → 100.8; next reply 51.8 → 34.0%), because a QA line is a paragraph (~150 words) and the mix was about 95% QA text.
  - Keep-best then delivered the untouched model, since it selects on general perplexity.
  - **Round 2** (QA at 30% of the *text*, lr 5e-4, no keep-best; T4, 20 min).
    - General skill is kept: perplexity 63.7 → **58.4**, BLiMP 72.0, next reply 51.8 → 48.2%, supplement 56.9, EWoK 51.3%.
    - **Written answers** (100 questions; Kaggle T4, second account, 89 s): grounded EM / F1 **3 / 16.8%** clean and **4 / 18.4%** messy (before school: 0 / 11%), with 0% made-up words.
    - Free writing now answers **"unknown"** to every question: about a third of the school examples were unanswerable, so it over-learned refusal. The "made up" share is just that word. It is a safe failure (refusing rather than inventing) but useless as answering.
    - **Evidence-limited word-by-word writing** (only words from the linked paragraph, plus the full stop and "unknown"): refuses **95–97%** ("unknown" is the most frequent answer in the school data; a shortcut).
      - With refusal disabled: EM / F1 **3 / 8.9%** clean, 3 / 9.0% messy, 0% made up.
      - It writes the right *type* ("2012" for a year question, "two - thirds" for "how many") but rarely the right span.
    - **Reading:** it understands what is asked and recognizes the answer (61% picking from 10) but cannot yet point to the exact words.
    - **Next:** an answer-pointer head (start/end over the paragraph, trained on SQuAD *train*; pointer networks) and school round 3 with unanswerables at about 10% and a refusal threshold calibrated on held-out questions.
    - **Answer pointer** (`answer_pointer.py`, on `school2`, 129k SQuAD-train examples, 1 epoch; Kaggle T4, second account).
      - **Brain frozen:** training loss stays flat (~6.6); EM / F1 4 / 6.5% (CLL-linked). A frozen left-to-right brain does not expose the answer position to a linear pointer.
      - **Top 2 layers adapting:**
        - with the true paragraph, EM / F1 **27 / 37.4%** clean and **27 / 37.2%** messy;
        - CLL-linked memory, EM / F1 **20 / 25.8%** clean (27% refused, threshold calibrated on 300 other questions) and **17 / 24.8%** messy (3% refused);
        - **0% made-up words** (the pointer can only mark words in the memory).
      - Example: "1755" written exactly. **Writing answers now works at a basic level.**
      - **Real-world sets** (same pointer recipe on `school2`, trained on SQuAD-train; 100 questions each; Kaggle T4, second account). EM / F1:
        - **Natural Questions** (real queries): right memory **20 / 36.0**; CLL-linked **10 / 21.6** (with added noise: 21 / 34.8 and 8 / 17.8).
        - **TriviaQA-web** (messy web pages, chunked): right chunk **29 / 39.5**; CLL-linked **27 / 36.6** (with added noise: 28 / 34.1 and 23 / 28.3).
        - 0% made up.
      - Writing holds on real-world text. When CLL links the wrong memory, the pointer answers from it ("max planck, albert einstein" for a TV-cast question): nothing invented, but wrong.
      - The refusal threshold was calibrated only on answerable questions (MRQA has no unanswerables), so it never refuses. **Next:** calibrate with mismatched (question, unrelated chunk) pairs as no-answer cases.
      - **The same pointer on the WIDE brain (not schooled)**, right memory EM / F1: SQuAD 28 / 38.2, NQ 19 / 31.3, TriviaQA-web 21 / 32.4. CLL-linked: SQuAD 22 / 29.1 (25% refused), NQ 11 / 19.7, TriviaQA-web 21 / 28.6.
        - It is no better than the schooled 10-layer brain (NQ 36.0, TriviaQA 39.5 F1): **school matters for writing answers.**
        - **Wide brain school** (round-2 recipe, 71M words, lr 5e-4; T4, 87 min):
          - Perplexity 51.3 → **47.2**; BLiMP 74.7 → **75.9** (above OPT 75.3 and RoBERTa 75.1 on the strict track); supplement 60.6.
          - Next reply 54.8 → 51.8%; EWoK 51.5%.
          - **Pointer on the schooled wide brain**, right memory EM / F1:
            - **NQ (real queries) 30 / 44.0** (best yet; schooled 10-layer 20 / 36.0, unschooled wide 19 / 31.3);
            - TriviaQA-web 27 / 35.8;
            - SQuAD 24 / 34.4.
          - **School plus width gives the best writing on real search queries.**
          - The mismatched-pair calibration over-corrected: three times more no-answer cases than answer cases made "refuse everything" optimal (SQuAD 100% refused; NQ 32%; TriviaQA 42%). **Fixed:** the threshold is now chosen by balanced accuracy, and F1-when-it-answers is reported.
          - **End-to-end second brain, schooled wide brain** (CLL top-1 memory → pointer writes → refuse below the balanced-accuracy threshold), 100 questions each:

            | Set | Answers | F1 when it answers | Made up |
            |---|---|---|---|
            | NQ (real queries) | 68% | **30.8%** | 0% |
            | TriviaQA-web | 58% | **35.0%** | 0% |
            | SQuAD | 72% | 28.5% | 0% |

            - With noise added: NQ 67% answered, F1 22.5%; TriviaQA 77%, 30.9%; SQuAD 90%, 28.3%.
            - Without refusal, end-to-end F1 on real queries was about 22%: **calibrated refusal raises the quality of what it says.**
            - The remaining gap to the right-memory ceiling (44% F1 on NQ) is memory finding.
- **Wide brain** (384 wide, 12 layers, dropout 0.1, 2 passes over BabyLM 100M; T4, 315 min; from scratch, same vocabulary).

  | Words | Perplexity | Next reply | BLiMP |
  |---|---|---|---|
  | 30M | 95.3 | 35.2% | 64.5 |
  | 60M | 69.7 | 49.6% | 70.2 |
  | 120M | 57.9 | 49.6% | 72.4 |
  | 180M | 53.6 | 53.4% | 74.0 |
  | 237M | **51.3** | **54.8%** | **75.0** (full) |

  - Supplement **61.5**; LAMBADA 0.76% alone, 12.4% with fast memory.
  - **EWoK 52.5%** (pair 18.7%): the first movement above chance, about 3 SE over 8,748 comparisons. Width, not depth, touches world-knowledge reasoning.
  - BLiMP now matches the strict (100M) track baselines OPT-125m 75.3 and RoBERTa-base 75.1.
  - The model file is kept on Kaggle (the local disk was full).
- **Wide brain grown to 16 layers, then reading ONLY Wikipedia (80M words)** — **negative, with the same lesson as school round 1:**
  - Perplexity on the BabyLM validation text 51.3 → 102.1; next reply 54.8 → 40.6%; BLiMP held at about 75 (74.2–76.1).
  - A single new kind of text pulls the brain away from everyday language.
  - Keep-best then returned the starting model, so this run's LAMBADA / EWoK numbers are the parent's; the effect of Wikipedia on reasoning is unknown.
  - **Fix:** `--mix` interleaves corpora by share of text (Wikipedia 50% + BabyLM 50%), keep-best off for new-domain stages, judged on EWoK and the real-world tests.
- **Real-world test: messy questions, WRITTEN answers** (`written_answers.py`, 100 SQuAD questions, `new_grow` brain).
  - **Linking:** CLL links correctly 83% (clean) and 71% (messy: lowercase, a typo, a filler opener).
  - **Grounded answer** (best 1–5-word paragraph span by PMI): EM 0% / F1 11.0% clean; EM 1% / F1 11.3% messy; **0% made-up words**.
  - **Free generation:** F1 0.1% clean (it mostly writes nothing); F1 3.2% messy with **32.6% made-up words**.
  - **Negative.** The model recognizes answers (35–39% picking from 10) but cannot produce them: it has never been taught the question → answer pattern (BabyLM is stories, dialogue and encyclopedia text).
  - Grounding removes fabrication completely, while ungrounded writing fabricates about a third of its words on messy input. Typos cost the concept layer 12 points of linking.
  - **Next:** a "school" stage (continue the brain's life on SQuAD *train* question-answer examples, different paragraphs from the test), then rerun this test; and typo-tolerant concept lookup.
- **Row utilization, closed:** normalized queries alone at 1M give perplexity 330.8 against 321.5, BLiMP 53.7, and rows ever used 18.1%. There is no gain.
- **Reading so far:** immediate use and forgetting behave as the kid analogy predicts. Understanding and world knowledge do not emerge at 16M words of Wikipedia-style text with this 2-layer, 64-token model. Candidate reasons, each to be tested and none assumed:
  - depth (2 layers);
  - the context window (64 tokens);
  - the data (no grounded, child-directed interaction);
  - scale (16M words is below a child's ~50M by age five).


### E7: The second brain: lifetime learning, one brain across devices

**Goal (the user's vision):** one personal AI whose intelligence accumulates over its lifetime instead of being thrown away and rebuilt. It never forgets who you are, has no context limit, is cheap to run, and is the same brain on the laptop, phone and car.

1. **Growing without restarting** (`memlm.grow`, `babylm_train --init-from --grow`): new layers start with zero output projections, so they add exactly 0.
   - **Verified:** a 6-layer model grown to 10 layers gives bit-identical predictions (max difference 0.0), and the new layers receive gradient.
   - **(A) Grow and continue, measured 2026-10-13** (T4, 28.5 min): the 5-pass 6-layer model grown to 10 layers, then 5 more passes over the same 10M-word corpus.

     | Lifetime words | Perplexity | Next reply | BLiMP |
     |---|---|---|---|
     | 60M (grown, before study) | **85.4** | **42.2%** | 67.7 (sample) |
     | +12M | 82.2 | 44.8% | 69.5 |
     | +24M | 81.0 | **45.2%** | 68.8 |
     | +36M | 80.5 | 44.0% | 67.8 |
     | +48M | **80.2** | 41.6% | 68.5 |
     | +60M | 81.0 | 40.4% | **68.9** (full) |

     - The grown model starts exactly at its parent's level (85.4 and 42.2%): nothing is lost. It then improves. At the end: supplement 54.4, LAMBADA 0.14% alone and 13.5% with fast memory, EWoK 50.8%.
     - After about 8 passes over the same 10M words it saturates and slips slightly. A larger brain needs new experience, which is the 100M-word track.
   - **(B) Continue without growth (6 layers, +5 passes):** best perplexity 80.7, next reply peak 43.8%, final 81.6 / 41.4%, BLiMP 68.2, supplement 54.2, EWoK 50.8%.
   - **(C) Rebuild: a fresh 10-layer model, 10 passes, same 120M lifetime:** best perplexity **77.5**, next reply **47.8%** (96M), final 78.4 / 47.2%, BLiMP 68.2, supplement 58.2, LAMBADA with fast memory 13.4%, EWoK 49.9%.
   - **Verdict on the same reread corpus:** growth keeps knowledge and beats no growth (A > B). But rebuilding (C) reached a better point at about 1.3× compute. A grew after the corpus was already saturated, and zero-initialized layers wake slowly.
   - **Next fair test:** grow onto NEW data (100M track) against rebuilding on the same new data; also try copy-initialized growth (progressive stacking).
   - **Grow onto NEW experience** (2026-10-13, T4, 54 min): the 5-pass 6-layer brain grown to 10 layers, then **one pass over the BabyLM 100M corpus** (118M tokens of new text; same vocabulary, validation and tests).

     | Lifetime words | Perplexity | Next reply | BLiMP |
     |---|---|---|---|
     | 60M (grown, before) | 85.4 | 42.2% | 67.7 |
     | +20M | 75.4 | 47.4% | 68.3 |
     | +40M | 72.0 | 47.8% | 69.7 |
     | +60M | 67.6 | 48.8% | 71.0 |
     | +80M | 66.3 | 50.8% | 71.2 |
     | +118M | **63.7** | **51.8%** | **71.5** (full) |

     - Continuous improvement with no plateau, unlike rereading the 10M corpus.
     - Supplement 57.2; LAMBADA 0.41% alone, 13.5% with fast memory; EWoK 50.7% (pair accuracy 15.4%).
     - **Fair comparison is now the BabyLM 2023 strict (100M) track**, multi-epoch GPU baselines (averages computed from the official README tables):
       - BLiMP: OPT-125m 75.3, RoBERTa-base 75.1, T5-base 56.0;
       - supplement: OPT 67.8, RoBERTa 42.4, T5 48.0.
       - MLM - JimsAI beats T5 on both and RoBERTa on the supplement, and trails OPT and RoBERTa by about 4 points on BLiMP after a single pass over the new data.
     - **Rebuild arm** (a fresh 10-layer model, same vocabulary, one pass over the same 118M new tokens, T4 54 min), perplexity / next reply:

       | New words | Grown | Rebuilt |
       |---|---|---|
       | +20M | **75.4 / 47.4%** | 110.1 / 34.0% |
       | +40M | **72.0 / 47.8%** | 86.0 / 41.2% |
       | +60M | **67.6 / 48.8%** | 72.5 / 46.6% |
       | +80M | **66.3 / 50.8%** | 68.4 / 49.4% |
       | +118M | 63.7 / **51.8%** | 63.7 / 48.2% |

       - Final: BLiMP 71.5 (grown) against **72.4** (rebuilt); supplement 57.2 against **59.9**; LAMBADA with fast memory 13.5% against 14.4%; EWoK 50.7% against 50.5% (pair 15.4% against 16.6%).
     - **Verdict:**
       - The grown brain is ahead at every checkpoint, by a wide margin early on, and is never behind: prior learning becomes an immediate head start.
       - With equal compute on the new data the two converge: equal perplexity, grown better on conversation, rebuilt slightly better on BLiMP and the supplement.
       - Accumulating avoids ever restarting, but the lead shrinks over a long stretch of new data.
       - **Next:** copy-initialized growth, and smaller, more frequent growth steps.
   - **Experiment arms:**
     - (A) grow the 5-pass model to 10 layers, then 5 more passes;
     - (B) continue the same model without growth for 5 passes;
     - (C) a fresh 10-layer model trained for 10 passes, the same lifetime as A.
2. **One brain across devices** (`second_brain.py`, measured 2026-10-13): each device runs the same base model; the person's memory is rows in one shared store (SQLite standing in for the production database).

   | Check | Result |
   |---|---|
   | Learned on the laptop, recalled on the phone | 100% top-10 on both, identical predictions (never told: 4%) |
   | Learned in the car, recalled on the laptop | 100% |
   | Forgotten from the phone (10 facts, 183 rows) | Every device bit-for-bit equal to a brain that never heard them; forgotten facts 0%, others 97.5% |
   | Storage | ~14 KB per fact (fp32, 192-d) |
   | Recall latency | ~196 ms per query on the laptop CPU, shared with another job |

   **Caveat:** like the needle test, this measures recall of the told sentences, not paraphrased questions.

### E5: Evidence-limited answers written by MLM - JimsAI *(after E1–E4)*

- **Protocol:** on the SQuAD v2 board (30 paragraphs, seed 7) and the NaijaRC board, the VCO supplies the evidence sentences. MLM - JimsAI writes the answer under constrained decoding: content tokens must come from the evidence, and function words from the model.
- **Metrics:**
  - Fabrication rate: answer content not found in the evidence. It is 0 by construction, and is still measured.
  - Exact-answer accuracy, against the current deterministic focused answer (31.6%).
  - Fluency, judged blind.
- **Kill criterion:** accuracy must at least match 31.6%, with zero fabrication.

## 4. Negative and limiting results that go in the paper

- **Personal rows do not learn one-shot facts.** Taught "my sister lives in toronto" 50 times, "toronto" rose from rank 2,822 to rank 19 at lr 0.1 (rank 2,278 at lr 5e-3).
- **Active personal rows interfere with unrelated predictions.** P(album | "the band released their first") moved from 6.0% to 10.6%. The same rows fire across many contexts.
- **Low row utilization.** 20.8% of base rows ever fired in 4M words, and one user's 1,000 sentences wrote only 748 rows. Fixing this (query normalization and multi-head memory, as in Lample et al. 2019) is a candidate improvement, tested as a separate ablation.
- **Count and drawer models,** measured earlier in this program, plateau with no grammar gain. See `developmental_learning_program.md` §3.

## 5. Reproducibility

- **Code:** `experiments/neural/` (`memlm.py`, `live_train.py`, `personal_test.py`, `unlearn_test.py`, `babylm_train.py`, `demo.py`).
- **Hardware:** a laptop CPU (4 logical cores, Intel HD 620 graphics, which is not used), torch 2.12 CPU. Each run is deterministic given its seed. The 4M rerun reproduced every number exactly.
- **Data:** the English corpus from `experiments/dbmodel/fetch_corpus.py`, and the BabyLM 2023 strict-small mirror (`nilq/babylm-10M`). Neither is committed.

## 6. Order and decision points

1. E1 at 16M. This decides the scaling claim.
2. E2 exact unlearning. This decides the headline.
3. E3 BabyLM, for public context.
4. E4 Yoruba and Pidgin.
5. Optional ablation: row utilization. Then decide on GPU scale-up to BabyLM strict (100M words), which needs the user's approval for any spend.
6. E5 evidence-limited answers, and the write-up.


## Phase 0–1: MLM on a pretrained language core (2026-10-15)

Direction chosen by the owner: start the language core from an open pretrained model (SmolLM2-360M-Instruct, Apache-2.0) and add JimsAI's parts. Everything below is LongMemEval TEST half (260 questions, first-person personal memory, ~714 memories per history) unless stated; "small" = stores of 3 / 10 / 30 memories.

| Version | Full history: right / wrong / made up | Small stores: right / made up | GSM8K (200) |
|---|---|---|---|
| From-scratch MLM (server until 15 Oct) | 9.3 / 27.9 / 15.4 | 12.6–16.6 / 1.5–8.8 | — |
| Phase 0: SmolLM2 reads JimsAI-found memories (prompt only) | 26.3 / 55.1 / 84.6 | 23–27 / 64–82 | 8.5 (plain) / 1.5 (JimsAI instruction) |
| Phase 1: grounded fine-tune (answer + cite or "I don't know") | 30.4 / 22.3 / 23.1 | 37–46 / 0.4–2.7 | refused "2 + 7" |
| **Phase 1b: grounded + everyday instruction data (shipped)** | **21.5 / 14.6 / 30.8** | **27–35 / 0.4–4.2** | **15.0** |
| Phase 1c: frozen base + LoRA adapters (fp32) | trained cleanly (0 bad batches); evaluation cut off by the GPU quota; its own sanity probe misread "2 + 7" | — | — |

- Made-up on full histories is measured on only 13 never-told questions; treat with caution.
- Phase 1 forgot everyday ability (catastrophic forgetting from a full fine-tune on memory-only data). Phase 1b fixed it by mixing the base model family's own instruction data (smoltalk) and doubled GSM8K over the raw model.
- Citations: Phase 1b cites a memory holding the answer 96–97% of the time in small stores. A direct Yes/No self-check of citations failed (it backed a name memory for "2 + 7 = 9"); the counterfactual test (keep a citation only if the memory makes the answer more likely than no memory) removed the false citation in the product check and cut false citations on LongMemEval (full 24.7 → 21.3%, 30-memory stores 3.8 → 2.9%) but also dropped some true ones (30-memory stores 96.2 → 89.5%).
- Hearing v2 (LongMemEval long first-person messages, 128-word window): told-vs-asked 94.6% held out; the owner's long self-description 47% → 77% "tell"; old tests unchanged within noise.
- Product checks (owner's real cases + server checks) passed on Kaggle through the real core: 13/13 and 18/18. Shipped to the owner's localhost on 15 Oct.
- Known limits: perspective ("I am 23" instead of "You are 23"), long-history accuracy, dropped true citations, CPU speed on a busy laptop.


## Scaling and no-loss proof: JimsAI-1.7B (2026-10-16)

SmolLM2-1.7B-Instruct, base frozen (half precision), LoRA rank 32 (36.2M trainable), trained on Kaggle T4 (account 3) with grounded memory examples (cite every memory holding the answer, two-question messages), smoltalk everyday data, and open reasoning/conversation data (GSM8K train with worked steps, ARC and CommonsenseQA train, OpenAssistant oasst2). 26,891 examples, 0 non-finite batches.

| | Raw 360M | JimsAI-360M (shipped) | Raw 1.7B | **JimsAI-1.7B** |
|---|---|---|---|---|
| GSM8K (200, plain) | 8.5 | 14.0 | 38.0 | **45.5** |
| GSM8K (JimsAI instruction) | 1.5 | 15.0 | 19.0 | **52.0** |
| ARC-Challenge (300; chance 25) | 29.0 | 27.7 | 52.3 | **61.3** |
| LongMemEval full: right / wrong / made up | 26.3 / 55.1 / 84.6 | 21.5 / 14.6 / 30.8 | 28.3 / 65.2 / 100 | **38.5** / 29.1 / 23.1 |
| Small stores: right / made up | ~25 / 64–82 | 27–35 / 0.4–4.2 | 31–35 / 85–90 | **45–52 / 1.2–3.1** |

- **No loss:** JimsAI-1.7B is at or above its untouched base on both maths and reasoning. Caveat: GSM8K and ARC *train* questions were in the mix, so part of the gain is in-distribution; the test questions were never seen.
- **Scaling:** at the same training recipe, 1.7B beats 360M on every axis (maths 3.5×, reasoning 2.2×, personal-memory answers right 38.5% vs 21.5%).
- **Grounding kept in small stores** (made up 1.2–3.1%); a raw model of the same size makes up 85–100%.
- Weaknesses: more confident wrong answers (29–34%), more citations of memories that do not hold the answer (34.7% on full histories).
- Also measured this round: the point-of-view rewrite made answers say "you" but added details (wrong up); the 360M multi-memory round tied on the benchmark and failed the product checks (5 of 15).
