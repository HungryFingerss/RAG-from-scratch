# RAG by experiment: Indian driving licence rules

A learning project: build every common kind of retrieval one at a time, and measure each one on the same set of
golden questions, so every decision rests on numbers instead of on what a tutorial says.

The domain is Indian driving licence rules: two long legal texts (the Motor Vehicles Act and the Central Motor
Vehicles Rules) plus plain-English FAQ pages from four state transport departments. Real users ask in everyday words;
the law answers in legal words. That gap drives most of what this project found.

## The data

| document | type | source |
|---|---|---|
| Central Motor Vehicles Rules 1989, Chapter II (licensing) | law | https://cgtransport.gov.in/Notification/CMVR_1989.pdf |
| Motor Vehicles Act 1988, Chapter II (licensing) | law | https://d1jmc0u14z2tmp.cloudfront.net/uploads/media/Mvact1988-20200726065650.pdf |
| Chhattisgarh Transport FAQ | FAQ | https://cgtransport.gov.in/faq_user.aspx |
| Delhi Transport Department: driving licence | FAQ | https://transport.delhi.gov.in/transport/driving-license |
| Puducherry Transport: help | FAQ | https://transport.py.gov.in/Help |
| Tamil Nadu State Transport: learner's licence FAQ | FAQ | https://tnsta.gov.in/Indexes/faq_learning |

Downloaded on 2026-11-03 (`data/raw/source.md`). The two PDFs were converted to text and cut down to the licensing chapters
(`data/processed/`): about 160,000 characters in total, roughly 34,000 tokens.

## How it's measured

**The golden set** (`eval/test_questions.csv`): 37 questions, each with a golden answer and the exact passage that proves it
(checked word for word by code).

| type | count | what it tests |
|---|---|---|
| exact | 9 | form numbers, fees, days, using the documents' own words |
| paraphrase | 17 | the same kind of facts, asked in everyday words |
| multi | 6 | needs two passages, sometimes from two documents |
| none | 5 | the answer is not in the documents; the right response is "I don't know" |

**Four layers**, checked separately, so a failure can be traced to the step that caused it:

| layer | question | how |
|---|---|---|
| retrieval | did the passage that holds the answer reach the model? | code: the retrieved chunks must cover the whole evidence passage |
| citation | does every fact carry a valid [n], and does the answer cite the evidence chunk? | code |
| groundedness | does each cited chunk say exactly what its sentence claims? | LLM judge |
| correctness | does the answer match the golden answer? | LLM judge (correct / partial / wrong / refused) |

- answer model: `openai/gpt-oss-120b` on Groq (free tier: 8,000 tokens per minute), temperature 0
- judges: Claude Sonnet through Claude Code headless (`claude -p`), a different model family from the answer model
- the correctness judge was checked against my own labels on 15 answers: 47% blind agreement, mostly because I didn't follow my own
  rubric; the rubric was then made explicit (`judge_v2`). Re-grading identical answers flips about 3% of verdicts
- every change to a golden answer is logged in `eval/golden_changes.md`, and all runs are re-graded after it

**Ship bar** (written down before the later runs): at least 25 of 32 correct, at most 1 wrong, all 5 out-of-scope questions refused.
A wrong licence rule costs far more than an honest "I don't know", so the bar is strictest on wrong answers.

## Results

Each step changed one thing. Numbers are out of the 32 answerable questions, plus the 5 out-of-scope ones.

| step | what changed | evidence in the prompt | correct | partial | wrong | "I don't know" | out-of-scope refused |
|---|---|---|---|---|---|---|---|
| 1a closed book | no documents | - | 9 | 1 | 21 | 1 | 3 / 5 |
| 2 BM25 | keyword search, 1,500-char chunks, top 5 | 10 | 11 | 3 | 1 | 17 | 5 / 5 |
| 3 dense | meaning search (bge-small embeddings) | 19 | 22 | 2 | 5 | 3 | 5 / 5 |
| 4b + citations | "cite [n] after every fact" | 19 | 23 | 2 | 3 | 4 | 5 / 5 |
| 5 + section chunks | one law section / one FAQ answer per chunk, 7,500-char budget | 23 | 25 | 2 | 1 | 4 | 4 / 5 |
| 7a + contextual retrieval | a model writes 1-2 sentences of context per chunk, for search only | 24 | 26 | 2 | 1 | 3 | 5 / 5 |
| **7b + reranking** | dense top 40, re-ordered by a cross-encoder | **27** | **27** | 1 | **1** | 3 | **5 / 5** |

Not in the table:
- **1b** (all documents in one prompt): rejected, 33,850 tokens against an 8,000-token-per-minute limit.
- **1c** (only the four FAQ files in the prompt, 15 questions): 10 / 10 correct. With the right text in the prompt, the model is excellent.
- **4a hybrid** (BM25 + dense with reciprocal rank fusion): evidence in the top 5 for 16, worse than dense alone (19); not run with answers.
- **6 vector database**: decided against after studying how they work; see `EXPERIMENTS.md`.

**How far to trust these numbers.** Every choice was made by looking at these same 32 questions, so the final result
**passed the ship bar on the development questions and was not validated on fresh ones**. Retrieval numbers are exact
(the same every run); answer numbers move by about 1-2 questions between runs. The groundedness judge was never checked
against human labels.

## The final pipeline (7b)

```
question
  -> dense search over 143 section chunks (each embedded with its context)       < 1 ms
  -> top 40 -> reranker (bge-reranker-base) reads question + chunk together       ~4.9 s on CPU
  -> fill a 7,500-character budget with the best chunks (original text only)
  -> gpt-oss-120b: answer only from the documents, cite [n], else "I don't know"  ~1.5 s
```

## What I learned (decision rules)

1. **Measure the baseline first.** Closed book was confidently wrong on 21 of 32, including an invented legal section number.
2. **If all your documents fit in the prompt cheaply, just send them.** RAG is for when they don't (see "When to use RAG").
3. **Safety and accuracy are different numbers.** BM25 barely raised correct answers (9 → 11) but cut wrong answers from 21 to 1:
   when search fails badly, the model says "I don't know".
4. **A near miss is more dangerous than a far miss.** Meaning search doubled correct answers but raised wrong ones (1 → 5):
   text on the right topic without the right sentence looks like enough to answer from.
5. **Keyword search matches style, not answers.** The FAQs are written in the user's words, so BM25 kept picking them over the law
   (18% of results from the law, which is 88% of the text).
6. **Fusion assumes the searches are comparable.** With reciprocal rank fusion, a chunk only one search liked can never beat one both
   searches liked; a weak, biased BM25 dragged dense search down.
7. **Compare at an equal budget.** "Top 5" of big chunks is far more text than "top 5" of small ones.
8. **Check every model's input limit.** bge-small reads 512 tokens and silently ignores the rest: 24 of 76 large chunks were partly
   invisible to search, with no error.
9. **Cut documents where they already split.** Whole law sections beat every fixed size.
10. **Cheap and rough first, careful on the shortlist.** A reranker reads question and chunk together; it fixed the near misses but costs
    ~5 s per question on a CPU.
11. **A citation shows where to look, not that the sentence is true.** "₹50 per year [4]": chunk 4 does say ₹50, but it's the national fee
    table, and the question was about Chhattisgarh.
12. **Don't tune on your test questions,** and decide selection rules before seeing the numbers.
13. **Some failures are data problems.** An FAQ that contradicts the Act (q18) stayed wrong through every retrieval method.

## When to use RAG

RAG isn't automatically the right answer. A worked example with this project's own numbers, priced at Claude Fable 5.2's list rates
($8 per million input tokens, $40 per million output, $0.20 per million cached input; Anthropic pricing page, November 2026),
for 1,000 questions a day:

| approach | input per question | cost per question | per day |
|---|---|---|---|
| send all documents every time | ~34,000 tokens | ~$0.28 | ~$280 |
| RAG (this pipeline) | ~1,800 tokens | ~$0.025 | ~$25 |
| send all documents, with prompt caching | ~34,000 cached tokens | ~$0.017 | ~$17 + cache refreshes |

(Output ~270 tokens per answer in every row. Token counts are from Groq's tokenizer; other tokenizers differ.)

At this size, prompt caching makes "send everything" about as cheap as RAG, so cost alone doesn't decide it. The questions that do:

1. **Does it fit?** If the documents exceed the context window, or the rate limit (as here), you need retrieval.
2. **Does it change often?** Every change invalidates the cache, so frequent updates favour RAG.
3. **Does each user need a different slice?** Per-state or per-user filtering and permissions fit retrieval naturally.
4. **Is the extra text helping or distracting?** More text isn't automatically worse (the four FAQ files gave 10 / 10), but irrelevant text
   gives the model wrong passages to pick from.
5. **Can you trace each answer to its source?** RAG hands you the exact chunks behind every answer, which is what the citation and
   groundedness checks are built on.

## Still open

- q18: an FAQ contradicts the Act (30 days of grace after expiry). Needs a data fix, e.g. law beats FAQ when they conflict.
- q19: evidence at rank 54, outside the reranker's shortlist. q06: evidence past bge-small's 512 tokens.
- repealed text kept in the Act's footnotes ("prior to its substitution, read as under...") looks exactly like current law.
- heading-only chunks can make a question look like one more FAQ item.
- the groundedness guard (refuse when an answer isn't supported by its citations): needs the judge calibrated first.
- the reranker costs ~4.9 s per question on a CPU (try a shorter shortlist or a smaller reranker).
- a held-out test set, written by someone who hasn't seen any results.

## Repository layout

| path | what |
|---|---|
| `data/raw`, `data/processed` | the source documents and the extracted licensing chapters |
| `eval/` | golden questions, change log, human labels for judge calibration |
| `prompts/` | answer, context, judge and groundedness prompts, versioned (`_v1`, `_v2`) |
| `src/chunker.py`, `embed_index.py`, `contextualize.py` | build the indexes in `index/` (not committed: rebuilt from the scripts) |
| `src/bm25.py`, `dense.py`, `hybrid.py`, `rerank.py` | the search methods, all with the same `search(index, query, k)` shape |
| `src/runner.py`, `run_exp*.py` | one run per experiment: traces to `runs/<timestamp>_<exp>/` |
| `src/retrieval_eval.py`, `chunk_eval.py`, `rerank_eval.py` | retrieval checks: no model calls, seconds to run |
| `src/checks.py`, `judge.py`, `evaluate.py`, `calibrate.py` | correctness grading and judge calibration |
| `src/citations.py`, `grounded.py`, `claude_cli.py` | citation checks, groundedness judge, the shared `claude -p` call |
| `EXPERIMENTS.md` | every experiment: hypothesis, setup, results, decision |

## Running it

Needs Python 3, a Groq API key in `.env` (`GROQ_API_KEY=...`), and Claude Code installed (used as the judge and the context writer).

```
python -m venv venv
venv\Scripts\activate
pip install numpy pyyaml requests python-dotenv rank_bm25 sentence-transformers

python src/chunker.py sections          # section chunks -> index/sections
python src/contextualize.py             # contexts -> index/sections_ctx (143 Haiku calls)
python src/embed_index.py index/sections_ctx
python src/rerank_eval.py               # retrieval check, no answer calls
python src/run_exp7b.py                 # answers -> runs/<timestamp>_exp7b
python src/evaluate.py runs/<run>       # correctness
python src/citations.py runs/<run>      # citation checks
python src/grounded.py runs/<run>       # groundedness
```

Settings live in `config.yaml`. The project runs on the command line from the project folder.
