# Table 1. Chemistry vs. popularity under two negative samplers

`degree_only` sees no molecular structure whatsoever. Its AUROC is the
share of the benchmark explained by how often each drug is documented.

|                                 |   ('accuracy', 'chemistry') |   ('accuracy', 'degree_only') |   ('auroc', 'chemistry') |   ('auroc', 'degree_only') |   ('mcc', 'chemistry') |   ('mcc', 'degree_only') |
|:--------------------------------|----------------------------:|------------------------------:|-------------------------:|---------------------------:|-----------------------:|-------------------------:|
| ('degree_matched', 'cold_both') |                       0.576 |                         0.644 |                    0.619 |                      0.705 |                  0.167 |                    0.287 |
| ('degree_matched', 'cold_one')  |                       0.622 |                         0.646 |                    0.674 |                      0.705 |                  0.252 |                    0.292 |
| ('degree_matched', 'random')    |                       0.661 |                         0.66  |                    0.722 |                      0.723 |                  0.323 |                    0.32  |
| ('edge_swap', 'cold_both')      |                       0.631 |                         0.642 |                    0.606 |                      0.661 |                  0.142 |                    0.162 |
| ('edge_swap', 'cold_one')       |                       0.65  |                         0.655 |                    0.658 |                      0.677 |                  0.189 |                    0.207 |
| ('edge_swap', 'random')         |                       0.664 |                         0.662 |                    0.704 |                      0.687 |                  0.231 |                    0.232 |
| ('uniform', 'cold_both')        |                       0.634 |                         0.822 |                    0.72  |                      0.894 |                  0.294 |                    0.644 |
| ('uniform', 'cold_one')         |                       0.714 |                         0.815 |                    0.794 |                      0.892 |                  0.432 |                    0.631 |
| ('uniform', 'random')           |                       0.777 |                         0.822 |                    0.857 |                      0.9   |                  0.554 |                    0.645 |
