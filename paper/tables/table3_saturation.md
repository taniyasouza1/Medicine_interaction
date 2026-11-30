# Table 3. Saturation of the DrugBank DDI graph

Among the top-K drugs by degree, the fraction of all possible pairs that is already a documented interaction. At K=25 there are no unobserved pairs at all, so no negative can be sampled there.

| subset     |   documented |   possible |   saturation_pct |
|:-----------|-------------:|-----------:|-----------------:|
| top 25     |          300 |        300 |           100    |
| top 50     |         1208 |       1225 |            98.61 |
| top 100    |         4679 |       4950 |            94.53 |
| top 200    |        16794 |      19900 |            84.39 |
| top 400    |        52279 |      79800 |            65.51 |
| bottom 100 |            1 |       4950 |             0.02 |
| bottom 400 |          103 |      79800 |             0.13 |
