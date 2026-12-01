# BookAI - Hybrid Software Validation Report

Release target: v0.3.0

## Unit Test Results

| Category | Passed | Total |
|---|---:|---:|
| Baseline | 3 | 3 |
| ALS | 13 | 13 |
| Ranking | 8 | 8 |
| Cosine CF | 12 | 12 |
| Hybrid Routing | 6 | 6 |
| Adaptive Weights | 6 | 6 |
| Weighted RRF | 11 | 11 |
| Adaptive Hybrid | 10 | 10 |
| Total | 69 | 69 |

Success rate: 100%
Execution time: 0.055 seconds
Failed tests: 0

## Regression and Integrity Validation

- Explicit ALS CSV regression: PASS (4/4)
- Implicit ALS CSV regression: PASS (4/4)
- Cosine CF CSV regression: PASS (3/3)
- Adaptive Hybrid replay comparison: PASS
- Weighted Hybrid CF endpoint regression: PASS
- Weighted Hybrid ALS endpoint regression: PASS
- Adaptive Weighted aggregate metric consistency: PASS
- Adaptive Weighted runtime integrity assertions: PASS
- Adaptive Weighted exact CSV comparison: pending confirmation
- Hybrid runner import safety: PASS

## Validation Dataset

- Evaluated users: 53,008
- Catalog size: 10,000
- Training interactions: 4,345,954
- Relevant rating threshold: 4
- Recommendation list length: 10

## Model Performance

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|
| Cosine CF | 0.081993 | 0.142849 | 0.129944 | 45.08% |
| Optimized ALS | 0.084578 | 0.144342 | 0.133818 | 11.74% |
| Adaptive Hybrid | 0.085178 | 0.147063 | 0.135566 | 21.82% |
| Weighted Hybrid | 0.088502 | 0.153944 | 0.140055 | 30.61% |
| Adaptive Weighted Balanced | 0.088821 | 0.154211 | 0.140983 | 25.92% |
| Adaptive Weighted Optimized | 0.089124 | 0.154815 | 0.141052 | 28.00% |

## Hyperparameter Optimization

- ALS configurations: 9
- Weighted RRF configurations: 5
- Adaptive Weighted configurations: 250

## Selected Configurations

### Balanced

- Interaction threshold: 50
- Low-activity CF weight: 1.0
- High-activity CF weight: 0.5

### Optimized

- Interaction threshold: 75
- Low-activity CF weight: 0.75
- High-activity CF weight: 0.5

Both configurations use:

- CF neighbors: 30
- ALS factors: 64
- ALS alpha: 1.0
- ALS regularization: 0.1
- ALS iterations: 10
- Candidate depth: 100
- RRF constant: 60
- Random seed: 42

## Limitations

Hyperparameter selection was performed on the validation
dataset. Validation improvements do not establish
independent test-set performance.

The original test dataset was examined in earlier
exploratory experiments.

Low-activity user groups are substantially smaller
than high-activity groups.

Runtime measurements are not statistically controlled
benchmarks and hybrid experiments reuse trained ALS factors.

Zero-interaction behavior was checked using synthetic
unit tests for Adaptive Hybrid routing and fallback.
Population-level cold-start performance was not measured.

## Conclusion

All 69 unit tests passed.

The hybrid implementations improved validation ranking
accuracy relative to the standalone CF and ALS models.

The Balanced configuration better preserves performance
for low-activity users, while the Optimized configuration
achieves the highest overall validation NDCG.

Both configurations will be retained for final evaluation.
