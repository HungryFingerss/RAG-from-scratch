# Golden set changes (eval/test_questions.csv)

Every change to a golden answer or its evidence is listed here, with the reason and what was re-graded.
Grades made before a change are not comparable with grades made after it, for the changed question.

## 2026-12-07: q22 (add a class of vehicle to a licence)

**Found by:** exp3. The model's answer was graded wrong for listing test exceptions. Checked against the Act:
the exceptions are real (current Section 9(3) proviso, the text substituted in 1994), so the golden answer was incomplete.
The judge marked the model wrong for being more correct than the key.

**answer, before:**
> ... Section 9 then applies as if it were an application for a new licence for that class (Section 11(2)),
> so the licence is issued only if you pass the test prescribed under Section 9(3).

**answer, after:** the same, then "so you have to pass the test prescribed under Section 9(3), unless you produce proof of an exception":
- (a)(i) you previously held a licence for that class and no more than five years have passed since it expired
- (a)(ii) you hold or have held a licence for that class issued under Section 18
- (a)(iii) you hold a licence for that class from a competent authority outside India
- second proviso: for a non-transport vehicle the authority may waive the test if you have a driving certificate from an institution recognised by the State Government

**location:** `Section 11(2); Section 9(3)` -> `Section 11(2); Section 9(3) and its provisos`

**evidence_2:** was only the first line of 9(3) ("If the applicant passes such test ... he shall be issued the driving licence").
Now runs from `[(3) If the applicant passes` to the end of (a)(ii).
It stops there on purpose: in the file, the repealed pre-1994 version of 9(3) (footnote 11) sits between (a)(ii) and (a)(iii).
Including it would show the judge repealed law (the q21 trap). (a)(iii) and the second proviso are in the golden answer only.

**Effect on retrieval:** none. The wider evidence_2 sits in the same chunks: q22 rank BM25 23, dense 4 (unchanged), all hit@k tables unchanged.

**Re-graded with judge_v2:** exp1a, exp1c, exp2, exp3 (exp1c has no q22: re-graded only as a check on judge stability).

**Result:** q22 in exp3 wrong -> partial (2 of the 4 exceptions; "otherwise you must pass" closes the list too early).
exp2 q22 stays refused, exp1a q22 stays wrong.

**Judge noise seen in the same re-grade** (identical inputs, only q22's golden changed): 3 of the other 103 verdicts flipped, each by one step:
exp1a q15 wrong -> partial, exp2 q11 wrong -> partial, exp2 q28 correct -> partial. exp1c unchanged.
The new grades are kept as the record (no mixing of old and new verdicts). Treat differences of 1-2 questions between runs as noise.
