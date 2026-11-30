# Table 2. Judge accuracy by blinding condition

Evaluation set: {'name_resolution_rate': 0.9752808988764045, 'n_candidates': 303, 'n_eval': 40, 'pos_rate': 0.5}

| model   | condition     |   n |   accuracy |   accuracy_ci_low |   accuracy_ci_high |    f1 |   mcc |   positive_rate |   unparseable |
|:--------|:--------------|----:|-----------:|------------------:|-------------------:|------:|------:|----------------:|--------------:|
| gpt-5.2 | blinded       |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
| gpt-5.2 | named         |  40 |      0.575 |             0.425 |              0.725 | 0.261 | 0.285 |           0.075 |             0 |
| gpt-5.2 | pseudonymised |  40 |      0.5   |             0.35  |              0.65  | 0     | 0     |           0     |             0 |
