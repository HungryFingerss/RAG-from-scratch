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
| **exp5** | chunking and top-k | same search, different chunk sizes / overlap / number of chunks | all 37 | ⬜ |
| **exp6** | file vs vector database | (speed test, not an answer test) | n/a | ⬜ |
| **exp7** | contextual retrieval + reranking | better chunks: context added, results reordered | all 37 | ⬜ |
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
- **exp6: file vs vector database.** Time searches at 1,000, 100,000 and 1,000,000 vectors, then try a real vector database. *When does a plain file stop being enough?*
- **exp7: contextual retrieval + reranking.** Add context to each chunk, and reorder the results with a second model. *Do the advanced tricks really help?*
- **exp8: the answer step.** Answer only from the retrieved text, with citations and an honest "I don't know". *How do we stop invented answers?*

## Every experiment follows the same steps

1. Write a hypothesis before running.
2. Change **one** thing.
3. Run the questions with `runner.py`.
4. Grade with `evaluate.py` (the same judge, so the runs can be compared).
5. Compare with the earlier runs **on the same questions**.
6. Write what you learned as a decision rule.
