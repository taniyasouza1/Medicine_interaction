# Table 2. Judge accuracy by blinding condition

Evaluation set: {'name_resolution_rate': 0.9651567944250871, 'n_candidates': 2227, 'n_eval': 300, 'pos_rate': 0.5}

| model   | prompt_variant   | condition     |   n |   accuracy |   accuracy_ci_low |   accuracy_ci_high |    f1 |    mcc |   positive_rate |   unparseable |
|:--------|:-----------------|:--------------|----:|-----------:|------------------:|-------------------:|------:|-------:|----------------:|--------------:|
| gpt-5.2 | balanced_prior   | blinded       | 300 |      0.497 |             0.437 |              0.553 | 0.107 | -0.014 |           0.063 |             0 |
| gpt-5.2 | balanced_prior   | named         | 300 |      0.667 |             0.617 |              0.72  | 0.603 |  0.352 |           0.34  |             0 |
| gpt-5.2 | balanced_prior   | pseudonymised | 300 |      0.5   |             0.44  |              0.557 | 0     |  0     |           0     |             0 |
