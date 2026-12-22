### Results: Known phrasings (`test`)

| Router | Accuracy (95% CI) | Cost | Saved vs best tier | McNemar p | Usage F1 |
|---|---|---|---|---|---|
| always small | 10.7% (7.6% to 14.1%) | 15 | 92.8% | <0.001 |  |
| always medium | 48.0% (42.9% to 53.1%) | 39 | 80.7% | <0.001 |  |
| always large | 73.7% (69.2% to 78.2%) | 202 | 0.0% | 1.000 |  |
| random | 45.2% (40.1% to 50.6%) | 80 | 60.4% | <0.001 |  |
| rules | 56.5% (51.4% to 61.6%) | 124 | 38.7% | <0.001 |  |
| tfidf | 69.8% (65.0% to 74.6%) | 116 | 42.6% | 0.065 | 1.000 |
| knn | 70.1% (65.2% to 74.6%) | 130 | 35.7% | 0.053 | 1.000 |
| transformer | 71.8% (67.0% to 76.3%) | 143 | 29.6% | 0.324 | 1.000 |
| oracle | 79.7% | 86 | 57.6% |  |  |

### Results: Unseen phrasings (`ood`)

| Router | Accuracy (95% CI) | Cost | Saved vs best tier | McNemar p | Usage F1 |
|---|---|---|---|---|---|
| always small | 3.8% (2.0% to 5.9%) | 16 | 92.7% | <0.001 |  |
| always medium | 41.3% (36.2% to 46.2%) | 52 | 77.1% | <0.001 |  |
| always large | 58.7% (53.8% to 63.3%) | 226 | 0.0% | 1.000 |  |
| random | 37.2% (32.4% to 42.1%) | 99 | 56.2% | <0.001 |  |
| rules | 47.4% (42.4% to 52.3%) | 140 | 37.8% | <0.001 |  |
| tfidf | 53.3% (48.2% to 58.2%) | 158 | 30.0% | 0.009 | 1.000 |
| knn | 52.5% (47.7% to 57.4%) | 150 | 33.5% | 0.005 | 1.000 |
| transformer | 50.5% (45.4% to 55.4%) | 147 | 34.9% | <0.001 | 1.000 |
| oracle | 66.3% | 77 | 66.0% |  |  |

### Ablations: Known phrasings (`test`)

| Router | Accuracy (95% CI) | Cost | Saved vs best tier | McNemar p | Usage F1 |
|---|---|---|---|---|---|
| tfidf: no character n-grams | 71.5% (66.7% to 76.0%) | 114 | 43.5% | 0.302 | 1.000 |
| tfidf: 25% of training data | 68.4% (63.6% to 73.2%) | 145 | 28.4% | 0.002 | 1.000 |
| knn: k = 1 | 64.4% (59.3% to 69.2%) | 88 | 56.7% | <0.001 | 1.000 |
| knn: k = 50 | 69.8% (64.7% to 74.6%) | 160 | 20.9% | 0.001 | 1.000 |
| transformer: no usage loss | 72.0% (67.2% to 76.5%) | 136 | 32.7% | 0.430 | 0.087 |
| transformer: frozen encoder | 69.8% (64.7% to 74.6%) | 151 | 25.3% | 0.004 | 1.000 |
| transformer: 25% of training data | 72.6% (67.8% to 77.1%) | 191 | 5.6% | 0.219 | 1.000 |

### Ablations: Unseen phrasings (`ood`)

| Router | Accuracy (95% CI) | Cost | Saved vs best tier | McNemar p | Usage F1 |
|---|---|---|---|---|---|
| tfidf: no character n-grams | 55.6% (50.8% to 60.2%) | 157 | 30.4% | 0.148 | 0.976 |
| tfidf: 25% of training data | 53.8% (48.7% to 58.7%) | 180 | 20.4% | 0.001 | 1.000 |
| knn: k = 1 | 41.6% (36.5% to 46.4%) | 97 | 56.8% | <0.001 | 1.000 |
| knn: k = 50 | 55.9% (51.0% to 60.7%) | 171 | 24.3% | 0.061 | 0.968 |
| transformer: no usage loss | 50.8% (45.7% to 55.6%) | 148 | 34.4% | <0.001 | 0.060 |
| transformer: frozen encoder | 57.4% (52.5% to 62.2%) | 171 | 24.1% | 0.359 | 0.981 |
| transformer: 25% of training data | 58.9% (54.1% to 63.5%) | 194 | 13.8% | 1.000 | 1.000 |
