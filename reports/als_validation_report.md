# BookAI - ALS Software Validation Report

Date: 2026-12-01
Release target: v0.2.0

## Unit Tests

| Category | Passed | Total |
|---|---:|---:|
| Baseline | 3 | 3 |
| ALS | 13 | 13 |
| Ranking | 8 | 8 |
| Total | 24 | 24 |

Success rate: 100%
Execution time: 0.021 seconds
Repeated executions: 2

## Regression Tests

Both ALS implementations were evaluated after
extracting reusable algorithm and ranking modules.

All four CSV comparisons passed for each model,
excluding runtime-related columns.

| Model | Evaluation users | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Explicit ALS | 53344 | 0.000441 | 0.000319 | 0.000412 |
| Implicit ALS | 53008 | 0.084578 | 0.144342 | 0.133818 |

Explicit ALS evaluated on the original test split.
Implicit ALS evaluated on the validation split.

These models must not be directly compared across
different evaluation splits.

## Runtime Measurements

| Model | Before (s) | After (s) |
|---|---:|---:|
| Explicit ALS | 85.23 | 88.91 |
| Implicit ALS | 109.24 | 112.77 |

Runtime measurements are individual observations,
not statistically controlled benchmarks.

## Import Safety

Importing both experiment runners completed
without loading data or starting model training.

Status: PASS

## Conclusion

The modular refactoring preserved the recorded
evaluation results and mathematical behavior
under the tested configurations.

Unit tests and regression tests support software
correctness under the evaluated conditions.
They do not establish correctness for all inputs.
