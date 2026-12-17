# BookAI - Final Experimental Evaluation Report

## 1. Overview

This report documents the final experimental evaluation,
statistical analysis, computational performance and
software verification of the BookAI recommendation system.

## 2. Dataset and Evaluation Protocol

- Dataset: Goodbooks-10k
- Total ratings: 5,976,479
- Users: 53,424
- Books: 10,000
- Training interactions: 4,802,569
- Test interactions: 1,173,910
- Fit interactions: 4,345,954
- Validation interactions: 456,615
- Eligible test users: 53,344
- Relevance threshold: rating >= 4
- Recommendation cutoff: Top-10
- Random seed: 42

Training and test interactions are disjoint.
Fit and validation interactions are disjoint and their
union exactly reconstructs the original training dataset.

Model configurations were selected using validation
results and were frozen before the unified final
evaluation.

The original test dataset had already been examined
during earlier exploratory experiments. Therefore,
it should not be interpreted as a completely untouched
external evaluation dataset.

## 3. Final Model Configurations

| Model | Configuration |
|---|---|
| Cosine CF | 30 neighbors |
| Implicit ALS | 64 factors, alpha=1, regularization=0.1, 10 iterations |
| Adaptive Hybrid | CF for <=50 interactions, ALS otherwise |
| Weighted Hybrid | CF weight=0.75, ALS weight=0.25 |
| Adaptive Weighted Balanced | Threshold=50, CF weights=1.0/0.5 |
| Adaptive Weighted Optimized | Threshold=75, CF weights=0.75/0.5 |

Weighted recommendation models use reciprocal rank
fusion with rank constant 60 and candidate depth 100.

## 4. Final Recommendation Accuracy

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Bayesian Rating | 0.001981 | 0.001346 | 0.001971 |
| Interaction Popularity | 0.076798 | 0.051627 | 0.087992 |
| Positive Popularity | 0.073287 | 0.049253 | 0.090826 |
| Cosine CF | 0.234639 | 0.159374 | 0.278988 |
| Mean-Centered CF | 0.130991 | 0.091125 | 0.161338 |
| Explicit ALS | 0.000441 | 0.000319 | 0.000412 |
| Initial Implicit ALS | 0.176773 | 0.122245 | 0.197863 |
| Optimized Implicit ALS | 0.243501 | 0.162339 | 0.290852 |
| Adaptive Hybrid | 0.244685 | 0.164883 | 0.292672 |
| Weighted Hybrid | 0.253884 | 0.171859 | 0.301385 |
| Adaptive Weighted Balanced | 0.255635 | 0.172771 | 0.303799 |
| Adaptive Weighted Optimized | 0.256421 | 0.173370 | 0.304261 |

The optimized adaptive weighted hybrid achieved the
highest observed values for all three ranking metrics.

Its relative NDCG improvement over cosine CF was
approximately 9.06%.

These results represent 12 model variants, rather
than 12 independent algorithm families.

## 5. User Activity Analysis

| Model | 1-20 | 21-50 | 51+ |
|---|---:|---:|---:|
| Cosine CF | 0.211605 | 0.253024 | 0.279822 |
| Optimized ALS | 0.081378 | 0.194021 | 0.293927 |
| Adaptive Hybrid | 0.211605 | 0.253024 | 0.293927 |
| Weighted Hybrid | 0.181670 | 0.243548 | 0.303217 |
| Balanced | 0.211605 | 0.253024 | 0.305396 |
| Optimized | 0.181670 | 0.243548 | 0.306181 |

Values represent NDCG@10.

Group sizes:

- 1-20 interactions: 44 users
- 21-50 interactions: 1,548 users
- 51+ interactions: 51,752 users

The balanced configuration achieved higher observed
mean NDCG for users with up to 50 interactions.

However, its advantage over the optimized model in
these groups was not statistically significant after
Holm correction.

## 6. EXP-014: Statistical Analysis

The optimized model was compared with five reference
models using paired user-level observations.

- Paired t-test
- Wilcoxon signed-rank test
- Holm multiple-comparison correction
- Paired bootstrap confidence intervals
- Cohen's dz effect size
- User-level win/tie/loss analysis
- Bootstrap iterations: 2,000 per comparison
- Seed: 42
- Alpha: 0.05
- Overall comparisons: 15
- Group comparisons: 15
- Runtime: 12.132 seconds

### Primary NDCG Results

| Comparator | Mean difference | 95% CI | Holm t-test p | Cohen dz |
|---|---:|---|---:|---:|
| Cosine CF | 0.025273 | [0.024299, 0.026289] | <0.001 | 0.215282 |
| Optimized ALS | 0.013409 | [0.012519, 0.014375] | 8.917983e-168 | 0.120182 |
| Adaptive Hybrid | 0.011589 | [0.010723, 0.012545] | 9.970824e-129 | 0.104995 |
| Weighted Hybrid | 0.002876 | [0.002418, 0.003383] | 1.055234e-32 | 0.051849 |
| Balanced | 0.000462 | [0.000159, 0.000765] | 0.003048941 | 0.012828 |

All five overall NDCG comparisons were statistically
significant under both paired tests after Holm correction.

The effect size against the balanced configuration
was extremely small, despite statistical significance.

Bootstrap intervals are nominal percentile intervals,
not simultaneous multiple-comparison-adjusted intervals.

Numerical p-value underflow is not interpreted as
a literal probability of zero.

### User-Level NDCG Outcomes

| Comparator | Wins | Ties | Losses |
|---|---:|---:|---:|
| Cosine CF | 28616 | 8073 | 16655 |
| Optimized ALS | 25498 | 8029 | 19817 |
| Adaptive Hybrid | 25290 | 8054 | 20000 |
| Weighted Hybrid | 17739 | 20913 | 14692 |
| Balanced | 4031 | 45401 | 3912 |

Equal NDCG values do not necessarily imply identical
recommendation lists.

## 7. EXP-015: Catalog Coverage and Popularity

| Model | Unique books | Coverage | Average recommendation popularity |
|---|---:|---:|---:|
| Cosine CF | 4587 | 45.87% | 6913.803468 |
| Implicit ALS | 1317 | 13.17% | 5461.107092 |
| Adaptive Hybrid | 2023 | 20.23% | 5417.383108 |
| Weighted Hybrid | 3185 | 31.85% | 5741.664480 |
| Balanced | 2530 | 25.30% | 5520.210631 |
| Optimized | 2769 | 27.69% | 5562.531691 |

Average recommendation popularity is measured using
training interaction counts across recommended slots.

Cosine CF achieved the highest catalog coverage.
The optimized hybrid achieved higher coverage than
optimized ALS and the balanced configuration.

Coverage and popularity are not equivalent to
individual recommendation diversity or fairness.

## 8. EXP-016: Computational Performance

Hardware:

- Intel Core i7-1165G7
- Approximately 16 GB RAM
- CPU-based execution

Benchmark configuration:

- 256 sampled test users
- 3 repetitions
- Seed: 42
- Thread limit: 4
- Batch size: 128
- Top-10 recommendations
- Pretrained ALS factors
- Warm-up requests excluded from timing

### Benchmark Run 1

| Model | Mean latency ms | P50 ms | P95 ms | Batch users/sec |
|---|---:|---:|---:|---:|
| Cosine CF | 2.803421 | 2.586400 | 5.133275 | 435.200514 |
| Implicit ALS | 0.992098 | 0.836600 | 1.940090 | 1178.719509 |
| Adaptive Hybrid | 1.196210 | 1.114850 | 2.053590 | 995.595527 |
| Weighted Hybrid | 7.083583 | 6.443750 | 11.369110 | 199.525887 |
| Balanced | 4.626419 | 4.416200 | 7.903995 | 299.318104 |
| Optimized | 3.902250 | 3.484550 | 6.934765 | 307.680708 |

Total runtime: 34.951672 seconds.

### Benchmark Run 2

| Model | Mean latency ms | P50 ms | P95 ms | Batch users/sec |
|---|---:|---:|---:|---:|
| Cosine CF | 1.823953 | 1.790050 | 2.589370 | 496.097912 |
| Implicit ALS | 0.921303 | 0.759400 | 1.926465 | 1291.346849 |
| Adaptive Hybrid | 0.966214 | 0.709350 | 1.948055 | 1391.080061 |
| Weighted Hybrid | 3.265141 | 2.902550 | 6.288395 | 378.909596 |
| Balanced | 3.382370 | 2.947600 | 6.528285 | 367.114443 |
| Optimized | 3.341723 | 2.921100 | 6.597245 | 367.028352 |

Total runtime: 23.177023 seconds.

Both runs passed factor alignment and recommendation
integrity checks for all six models.

Timing differences between runs are not attributed to
algorithmic improvements because model implementations
were unchanged.

### Memory and Storage

Memory monitoring: psutil 7.2.2.

| Resource | Value |
|---|---:|
| Initial process RSS | 145.429688 MiB |
| Setup process RSS | 312.023438 MiB |
| Final process RSS | 317.542969 MiB |
| CSR matrix | 36.844494 MiB |
| ALS factor file | 14.474989 MiB |
| ALS factor arrays | 15.484375 MiB |
| Data preparation | 1.322662 s |
| ALS factor loading | 0.079098 s |
| CF setup | 0.112990 s |

RSS values represent process memory snapshots,
not peak or model-specific memory consumption.

Benchmark sample distribution:

- 1-20 interactions: 0 users
- 21-50 interactions: 10 users
- 51+ interactions: 246 users

Consequently, latency results primarily represent
high-activity users.

## 9. Software Verification

Unit tests:

- ALS: 13
- Baseline: 3
- Hybrid and RRF: 33
- Ranking: 8
- User-based CF: 12
- Total: 69/69 passed

The complete unit test suite passed twice in
0.109 and 0.055 seconds.

Python compilation checks also passed.

### Final Recommendation Verification

Verification script: verify_final_evaluation.py

- Passed checks: 30/30
- Verified models: 6/6
- Evaluated users per model: 53,344
- Recommendations per model: 533,440
- Total verified recommendations: 3,200,640
- Reconstructed metric values: 960,192
- Maximum absolute metric difference: 3.3306690738754696e-16
- Absolute comparison tolerance: 1e-10
- Runtime: 12.8829 seconds

Verification confirmed:

- Dataset partition integrity
- Exact reconstruction of training data
- User alignment across models
- Valid book identifiers
- Ten unique recommendations per user
- Correct ranking structure
- Exclusion of training interactions
- Reconstruction of all three ranking metrics
- Total recommendation count

Catalog coverage and average recommendation popularity
were also recalculated from stored recommendations.

This verification confirms the consistency of stored
recommendation lists and evaluation metrics. It is
not an independent retraining experiment.

## 10. Main Limitations

1. The dataset represents a restricted book catalog.
2. Random user-level splits do not model chronological
   recommendation scenarios.
3. The original test set was previously inspected.
4. The low-activity user group contains only 44 users.
5. True unseen-user cold-start performance was not
   empirically evaluated in the final test.
6. Shared training data may induce dependence between
   user-level evaluation observations.
7. Small p-values do not necessarily imply practically
   important improvements.
8. Performance tests use fixed model execution order
   and uncontrolled background system load.
9. Benchmark latency excludes web interface and
   network overhead.
10. Process RSS snapshots do not measure peak memory.

## 11. Conclusions

The adaptive weighted optimized hybrid achieved the
highest observed aggregate ranking accuracy.

The balanced configuration remains a reasonable
application default because it showed better observed
mean NDCG in lower-activity groups while maintaining
nearly identical aggregate accuracy.

This is an application design preference rather than
proof of statistically significant low-activity
superiority.

Both configurations should remain available in the
BookAI application.

The final evaluation establishes a verified
experimental foundation for the Streamlit prototype.

## 12. Reproducibility

Relevant experiment outputs are stored in reports/.

Large datasets, pretrained factors and user-level
raw result files are maintained locally according to
the repository ignore policy.

Repository:
https://github.com/ttubatakiim/BookAi

The next development phase focuses on the reusable
recommendation service and Streamlit interface.
