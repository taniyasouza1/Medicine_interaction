# Table 4. Human CPI benchmark: ligand-only control

`ligand_only` is never shown the protein, so it cannot know whether a compound binds that particular target. Its AUROC measures how far the benchmark is decided by compound identity alone.

Label purity: 99.24% of rows carry a compound that appears with only one label (17 of 2726 compounds appear in both classes).

| split        |   ('auprc', 'full') |   ('auprc', 'ligand_only') |   ('auprc', 'protein_only') |   ('auroc', 'full') |   ('auroc', 'ligand_only') |   ('auroc', 'protein_only') |   ('mcc', 'full') |   ('mcc', 'ligand_only') |   ('mcc', 'protein_only') |
|:-------------|--------------------:|---------------------------:|----------------------------:|--------------------:|---------------------------:|----------------------------:|------------------:|-------------------------:|--------------------------:|
| cold         |               0.749 |                      0.71  |                       0.49  |               0.83  |                      0.798 |                       0.627 |             0.531 |                    0.489 |                     0.156 |
| cold_dedup   |               0.764 |                      0.694 |                       0.441 |               0.837 |                      0.796 |                       0.611 |             0.532 |                    0.439 |                     0.118 |
| random       |               0.982 |                      0.968 |                       0.894 |               0.984 |                      0.972 |                       0.908 |             0.873 |                    0.823 |                     0.668 |
| random_dedup |               0.982 |                      0.968 |                       0.894 |               0.984 |                      0.972 |                       0.908 |             0.873 |                    0.823 |                     0.668 |
