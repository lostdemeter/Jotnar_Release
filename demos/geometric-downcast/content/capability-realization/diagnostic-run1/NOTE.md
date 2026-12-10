# Diagnostic pass (run 1) — archived, not a result

These artifacts come from the first pass of `frame_capability_realization.py`. That version had
three measurement bugs (unequal budgets, the code realization graded the model's *claimed* output
instead of executing the code, `latex` took the first integer). **Do not read accuracies from
these files.**

They are kept for one narrow reason: run 1's code prompt did *not* forbid prose, so the models
stated an `Output:` block after their program. `frame_capability_claims.py` uses that text to ask
whether a model can read the result of its own program. That comparison is valid here and is
reported as a diagnostic observation, not as a battery result.
