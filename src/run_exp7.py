import sys
from run_exp5 import run_sections

# exp7 = exp5 with contextual retrieval: the same 143 section chunks, but each was embedded as context + text
# (index/sections_ctx). Dense, the 7,500 budget, the cite prompt and the sleep are all the same as exp5.
# The answer model still sees only the original chunk text, so only the ranking changed.

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_sections("exp7", "sections_ctx")
