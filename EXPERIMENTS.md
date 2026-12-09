# Experiments: names and what each one does

Goal: understand every kind of retrieval by building it and measuring it on the same golden questions.

The **name** (exp1a, exp1c, exp2 ...) is used everywhere:
the run folder ends with it (`runs/2026-12-02_15-16-28_exp1a`), and the write-up uses it.

## Overview

| Name | Short name | What goes into the prompt | Questions | Status |
|---|---|---|---|---|
| **exp1a** | closed book | only the question, no documents | all 37 | ✅ done: 9/32 correct, exact 0/9 |
| **exp1b** | whole book, all files | all 6 documents (~40,000 tokens) + question | 1 question only | ✅ done: 413 too large (33,850 tokens vs 8,000 limit) |
| **exp1c** | whole book, FAQ files | the 4 small FAQ documents (~4,600 tokens) + question | 15 (q23–q32 + 5 none) | ✅ done: 10/10 correct, none refused 5/5 |
| **exp1d** | documents or instruction? | the 4 FAQ files + question, but 1A's instruction ("if not sure...") | 5 (none only) | ✅ done: refused 4/5 (answered drones) |
| **exp2** | BM25 (keyword search) | a few chunks found by matching words + question | all 37 | ✅ done: 11/32 correct, 3 partial, only 1 wrong, refused 17; none 5/5. hit@5 10/32 |
| **exp3** | embeddings (meaning search) | a few chunks found by meaning + question | all 37 | ✅ done: 22/32 correct, 2 partial, but 5 wrong, refused 3; none 5/5. hit@5 19/32 |
| **exp4** | hybrid | chunks from BM25 and embeddings, merged + question | all 37 | ❌ 4a retrieval only: hit@5 16/32 < dense 19 (gained q29, q31, lost 5); not run with answers. ✅ 4b dense + citations: 23/32 correct, 3 wrong, refused 4; none 5/5. 70/70 valid citations, 17/28 grounded (judge unchecked) |
| **exp5** | chunking and top-k | same search, different chunk sizes / overlap / number of chunks | all 37 | ✅ done: dense at an equal 7,500-char budget: sections 23/32 > c500 22 > c1000 21 > c1500 19 > c2500 11 (512-token limit). Answers on sections: 25/32 correct, 2 partial, 1 wrong, refused 4; none 4/5 (q37 non-answer). Ship bar missed on q37 |
| **exp6** | file vs vector database | (a decision, not an answer test) | n/a | ✅ decided: **no vector database** for this project. 143–370 chunks, exact search < 1 ms, no vector skipped. See "Experiment 6" below |
| **exp7** | contextual retrieval + reranking | better chunks: context added, results reordered | all 37 | ✅ 7a contextual retrieval (Haiku, whole document + file name, search only): hit @ 7,500 23 → 24 (+q23, q30, −q10), chunks over 512 tokens 6 → 24. Answers: 26/32 correct, 2 partial, 1 wrong, refused 3; none 5/5. **First run to pass the ship bar** (narrowly: +1 correct, one none flip). ⬜ 7b reranking |
| **exp8** | the answer step | best retrieval + a stricter answer prompt (citations, "I don't know") | all 37 | ⬜ |

## Experiment 1: no RAG. "Do we even need search?"

Three runs, from "no documents" to "all documents":

- **exp1a: closed book.**
  Only the question, no documents. Tests what the model knows from memory.
  Prompt: `answer_closed_v1`. Result: it knows the general rules but invents the specific numbers.

- **exp1b: whole book, all 6 files.**
  Put every document in the prompt (~40,000 tokens). Tests: *can we even send it?*
  Our limit is 8,000 tokens per minute, so this is **one call only**. The error that comes back is the result.
  Prompt: `answer_book_v1`.

- **exp1c: whole book, only the 4 FAQ files.**
  Small enough to send (~4,600 tokens). Tests: *if the model gets the right text, how good does it get?*
  Only the questions those 4 files can answer (q23–q32) + the 5 "none" questions.
  Prompt: `answer_book_v1`. Compare with exp1a **on the same 15 questions**.

- **exp1d: documents or instruction?**
  1A -> 1C changed two things (documents + instruction). 1D keeps the 1C documents but uses 1A's instruction,
  so only the instruction differs from 1C. Only the 5 none questions. Prompt: `answer_book_unsure_v1`.

If exp1b fails and exp1c works well, it shows **why RAG exists**: the right text helps a lot,
but all the text doesn't fit, so we need to **search** for the right part.

## Experiments 2 to 8: RAG. "How do we find the right part?"

- **exp2: BM25 (keyword search).** Split the documents into chunks. For each question, find the chunks that share the most words with it. *When do exact words win?*
- **exp3: embeddings (meaning search).** Turn every chunk into numbers that capture its meaning, saved in a plain file. Find chunks that *mean* the same as the question, even with different words. *When does meaning win?*
- **exp4: hybrid.** Run both searches and merge the two rankings into one. *Is combining them worth it?*
- **exp5: chunking and top-k.** Change chunk size, overlap and how many chunks are sent. *Why do answers go missing?*
- **exp6: file vs vector database.** Planned as a speed test; done as a decision after studying how vector databases work (Pinecone, "What is a Vector Database"). *When does a plain file stop being enough?*
- **exp7: contextual retrieval + reranking.** Add context to each chunk, and reorder the results with a second model. *Do the advanced tricks really help?*
- **exp8: the answer step.** Answer only from the retrieved text, with citations and an honest "I don't know". *How do we stop invented answers?*

## Experiment 6: file vs vector database. Decided, not built.

Source: Pinecone, "What is a Vector Database?" (https://www.pinecone.io/learn/vector-database/), studied section by section.

### What a vector database is
- A normal database answers "which rows match exactly?". A vector database answers "which items are closest in meaning?",
  and it **always returns the closest ones, relevant or not** (why the drone question always got 5 chunks).
- **Vector index** (e.g. FAISS) = only the fast search. **Vector database** = the search plus storing, updating,
  metadata filtering, scaling, backups and access control around it.
- Our `embeddings.npy` + `chunks.jsonl` + `embeddings_meta.json` check is a tiny vector index; the meta check exists
  because nothing else keeps vectors and data in sync.

### How it gets fast, and what that costs
- **ANN (approximate nearest neighbour)**: check only a small part of the vectors. Faster, but it can miss the true best match.
  Measured as **ANN recall**: of exact search's top k, how many ANN also returned.
- Algorithms: random projection (fewer numbers), product quantization (numbers stored as codes; memory),
  LSH (similar vectors share a bucket), **HNSW** (layered graph of nearest neighbours; the usual default).
- HNSW's `ef` = candidates kept open while searching. Must be >= k (typically 50-200). **Measured, not guessed**:
  raise it until recall vs exact search is ~99% on the golden questions (retrieval_eval.py).
- Similarity: with normalised vectors, cosine, dot product and Euclidean give the same ranking (we normalise).
- Filtering: **post-filter** (search, then drop) can silently leave 1-2 chunks, or keep only the wrong one
  (e.g. a central fee table answering a Delhi question). **Pre-filter** (filter, then search) always fills k.

### Decision for this project: no vector database
- **Speed**: 143-370 chunks, exact search well under 1 ms. The Groq answer call is ~1,500 ms, so even a 0 ms search
  would make answers <0.1% faster. Optimise the slow part.
- **Accuracy**: exact search skips no vector. ANN could only lower hit@5.
- **Operations**: one user, documents barely change. Nothing to update, filter or restore at scale.
- If a state filter is needed: a true/false mask on the rows before `embeddings @ q` (pre-filter), no database.

### What would change the decision (each trigger on its own)

| trigger | what breaks | needs a vector database? |
|---|---|---|
| ~1 million vectors, few users | little: exact search ~20-100 ms, ~1.5 GB | no: file + numpy, or FAISS |
| high traffic (questions per second, not number of users) | one search at a time can't keep up | at high traffic |
| documents change weekly, edited by staff | rebuilds by hand, files out of sync, no rollback of a bad upload | **yes, the strongest reason**, even at small size |

- Middle path: **pgvector** (vectors inside PostgreSQL) if the client already runs Postgres: vectors, metadata filters
  and backups in a system their IT team already knows.

### If it flipped (a real transport department), the features needed
- metadata storage + **pre-search filtering** (state, doc type, superseded circulars)
- data management and real-time updates (add/replace circulars without rebuilding)
- replication and monitoring (citizens rely on it)
- **access control and backups**: public to read is not public to write. Whoever can add a chunk controls the answers
  (a fake rule would be retrieved, cited, and pass the groundedness check). A bad upload must be undoable.

## Every experiment follows the same steps

1. Write a hypothesis before running.
2. Change **one** thing.
3. Run the questions with `runner.py`.
4. Grade with `evaluate.py` (the same judge, so the runs can be compared).
5. Compare with the earlier runs **on the same questions**.
6. Write what you learned as a decision rule.
