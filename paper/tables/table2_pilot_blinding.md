# Table 2. Judge accuracy by blinding condition

Evaluation set: {'name_resolution_rate': 0.9752808988764045, 'n_candidates': 303, 'n_eval': 40, 'pos_rate': 0.5}

| model   | prompt_variant   | condition     |   n |   accuracy |   accuracy_ci_low |   accuracy_ci_high |    f1 |   mcc |   positive_rate |   unparseable |
|:--------|:-----------------|:--------------|----:|-----------:|------------------:|-------------------:|------:|------:|----------------:|--------------:|
| gpt-5.2 | balanced_prior   | blinded       |  40 |      0.5   |             0.325 |              0.651 | 0.286 | 0     |           0.2   |             0 |
| gpt-5.2 | balanced_prior   | named         |  40 |      0.575 |             0.425 |              0.725 | 0.485 | 0.16  |           0.325 |             0 |
| gpt-5.2 | balanced_prior   | pseudonymised |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
| gpt-5.2 | conservative     | blinded       |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
| gpt-5.2 | conservative     | named         |  40 |      0.575 |             0.425 |              0.725 | 0.32  | 0.227 |           0.125 |             0 |
| gpt-5.2 | conservative     | pseudonymised |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
| gpt-5.2 | neutral          | blinded       |  40 |      0.525 |             0.375 |              0.675 | 0.095 | 0.16  |           0.025 |             0 |
| gpt-5.2 | neutral          | named         |  40 |      0.525 |             0.375 |              0.675 | 0.387 | 0.056 |           0.275 |             0 |
| gpt-5.2 | neutral          | pseudonymised |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
