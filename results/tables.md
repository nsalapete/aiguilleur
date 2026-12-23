### Results: Known phrasings (`test`)

| Router | Accuracy (95% CI) | McNemar p | Lenient accuracy | Lenient p | Cost | Saved vs best tier | Usage F1 |
|---|---|---|---|---|---|---|---|
| always small | 10.7% (7.6% to 14.1%) | <0.001 | 15.5% | <0.001 | 15 | 92.8% |  |
| always medium | 48.0% (42.9% to 53.1%) | <0.001 | 54.5% | <0.001 | 39 | 80.7% |  |
| always large | 73.7% (69.2% to 78.2%) | 1.000 | 83.3% | 1.000 | 202 | 0.0% |  |
| random | 45.2% (40.1% to 50.6%) | <0.001 | 53.4% | <0.001 | 80 | 60.4% |  |
| rules | 56.5% (51.4% to 61.6%) | <0.001 | 59.0% | <0.001 | 124 | 38.7% |  |
| tfidf | 69.8% (65.0% to 74.6%) | 0.065 | 78.0% | 0.005 | 116 | 42.6% | 1.000 |
| knn | 70.1% (65.2% to 74.6%) | 0.053 | 78.2% | 0.005 | 130 | 35.7% | 1.000 |
| transformer | 71.8% (67.0% to 76.3%) | 0.324 | 79.9% | 0.050 | 143 | 29.6% | 1.000 |
| oracle | 79.7% |  |  |  | 86 | 57.6% |  |

### Results: Unseen phrasings (`ood`)

| Router | Accuracy (95% CI) | McNemar p | Lenient accuracy | Lenient p | Cost | Saved vs best tier | Usage F1 |
|---|---|---|---|---|---|---|---|
| always small | 3.8% (2.0% to 5.9%) | <0.001 | 8.7% | <0.001 | 16 | 92.7% |  |
| always medium | 41.3% (36.2% to 46.2%) | <0.001 | 58.2% | <0.001 | 52 | 77.1% |  |
| always large | 58.7% (53.8% to 63.3%) | 1.000 | 83.2% | 1.000 | 226 | 0.0% |  |
| random | 37.2% (32.4% to 42.1%) | <0.001 | 52.3% | <0.001 | 99 | 56.2% |  |
| rules | 47.4% (42.4% to 52.3%) | <0.001 | 66.1% | <0.001 | 140 | 37.8% |  |
| tfidf | 53.3% (48.2% to 58.2%) | 0.009 | 74.5% | <0.001 | 158 | 30.0% | 1.000 |
| knn | 52.5% (47.7% to 57.4%) | 0.005 | 75.0% | <0.001 | 150 | 33.5% | 1.000 |
| transformer | 50.5% (45.4% to 55.4%) | <0.001 | 70.9% | <0.001 | 147 | 34.9% | 1.000 |
| oracle | 66.3% |  |  |  | 77 | 66.0% |  |

### Ablations: Known phrasings (`test`)

| Router | Accuracy (95% CI) | McNemar p | Lenient accuracy | Lenient p | Cost | Saved vs best tier | Usage F1 |
|---|---|---|---|---|---|---|---|
| tfidf: no character n-grams | 71.5% (66.7% to 76.0%) | 0.302 | 79.1% | 0.028 | 114 | 43.5% | 1.000 |
| tfidf: 25% of training data | 68.4% (63.6% to 73.2%) | 0.002 | 76.3% | <0.001 | 145 | 28.4% | 1.000 |
| knn: k = 1 | 64.4% (59.3% to 69.2%) | <0.001 | 68.4% | <0.001 | 88 | 56.7% | 1.000 |
| knn: k = 50 | 69.8% (64.7% to 74.6%) | 0.001 | 79.4% | 0.003 | 160 | 20.9% | 1.000 |
| transformer: no usage loss | 72.0% (67.2% to 76.5%) | 0.430 | 80.2% | 0.090 | 136 | 32.7% | 0.087 |
| transformer: frozen encoder | 69.8% (64.7% to 74.6%) | 0.004 | 79.1% | 0.003 | 151 | 25.3% | 1.000 |
| transformer: 25% of training data | 72.6% (67.8% to 77.1%) | 0.219 | 81.6% | 0.070 | 191 | 5.6% | 1.000 |

### Ablations: Unseen phrasings (`ood`)

| Router | Accuracy (95% CI) | McNemar p | Lenient accuracy | Lenient p | Cost | Saved vs best tier | Usage F1 |
|---|---|---|---|---|---|---|---|
| tfidf: no character n-grams | 55.6% (50.8% to 60.2%) | 0.148 | 76.5% | <0.001 | 157 | 30.4% | 0.976 |
| tfidf: 25% of training data | 53.8% (48.7% to 58.7%) | 0.001 | 73.5% | <0.001 | 180 | 20.4% | 1.000 |
| knn: k = 1 | 41.6% (36.5% to 46.4%) | <0.001 | 60.5% | <0.001 | 97 | 56.8% | 1.000 |
| knn: k = 50 | 55.9% (51.0% to 60.7%) | 0.061 | 81.9% | 0.383 | 171 | 24.3% | 0.968 |
| transformer: no usage loss | 50.8% (45.7% to 55.6%) | <0.001 | 71.7% | <0.001 | 148 | 34.4% | 0.060 |
| transformer: frozen encoder | 57.4% (52.5% to 62.2%) | 0.359 | 82.1% | 0.481 | 171 | 24.1% | 0.981 |
| transformer: 25% of training data | 58.9% (54.1% to 63.5%) | 1.000 | 78.8% | <0.001 | 194 | 13.8% | 1.000 |
