# Table 2. Judge accuracy by blinding condition

**Both Claude rows are invalid as they stand — do not read this table without
this note.** They were produced with the Anthropic backend at `max_tokens=400`
(fixed in 463d541, now 1024). Models that narrate before emitting JSON hit the
cap mid-object, so the response truncated to unclosed JSON or came back empty
and `parse_verdict` scored it as a refusal. The loss is condition-dependent —
haiku dropped 228/300 blinded against 116/300 named — so the surviving rows are
a non-random subset and these per-condition accuracies are selection-biased in
exactly the direction that would manufacture a blinding effect. The haiku arm is
void; the sonnet arm is weak evidence at best. Both need re-running before use.

The gpt-5.2 rows are not in this table; they are in `table2_blinding.md` from the
earlier run (named 0.667, blinded 0.497, pseudonymised 0.500, 0 unparseable).

Evaluation set: {'name_resolution_rate': 0.9651567944250871, 'n_candidates': 2227, 'n_eval': 300, 'pos_rate': 0.5}

| model                   | prompt_variant   | condition     |   n |   accuracy |   accuracy_ci_low |   accuracy_ci_high |    f1 |   mcc |   positive_rate |   unparseable |
|:------------------------|:-----------------|:--------------|----:|-----------:|------------------:|-------------------:|------:|------:|----------------:|--------------:|
| claude-haiku-5-5        | balanced_prior   | blinded       |  72 |      0.694 |             0.583 |              0.806 | 0.267 | 0.323 |           0.056 |           228 |
| claude-haiku-5-5        | balanced_prior   | named         | 184 |      0.685 |             0.62  |              0.75  | 0.37  | 0.298 |           0.12  |           116 |
| claude-haiku-5-5        | balanced_prior   | pseudonymised |  69 |      0.667 |             0.551 |              0.768 | 0     | 0     |           0     |           231 |
| claude-sonnet-5-5       | balanced_prior   | blinded       | 249 |      0.727 |             0.671 |              0.779 | 0.724 | 0.455 |           0.482 |            51 |
| claude-sonnet-5-5       | balanced_prior   | named         | 299 |      0.696 |             0.642 |              0.746 | 0.709 | 0.393 |           0.545 |             1 |
| claude-sonnet-5-5       | balanced_prior   | pseudonymised | 244 |      0.754 |             0.701 |              0.807 | 0.741 | 0.508 |           0.463 |            56 |
| gemma4:26b              | balanced_prior   | blinded       | 300 |      0.5   |             0.44  |              0.557 | 0.085 | 0     |           0.047 |             0 |
| gemma4:26b              | balanced_prior   | named         | 300 |      0.61  |             0.553 |              0.667 | 0.494 | 0.248 |           0.27  |             0 |
| gemma4:26b              | balanced_prior   | pseudonymised | 300 |      0.503 |             0.443 |              0.557 | 0.026 | 0.034 |           0.01  |             0 |
| qwen3-coder-next:latest | balanced_prior   | blinded       | 300 |      0.5   |             0.44  |              0.557 | 0     | 0     |           0     |             0 |
| qwen3-coder-next:latest | balanced_prior   | named         | 300 |      0.613 |             0.557 |              0.667 | 0.554 | 0.235 |           0.367 |             0 |
| qwen3-coder-next:latest | balanced_prior   | pseudonymised | 300 |      0.5   |             0.44  |              0.557 | 0     | 0     |           0     |             0 |
