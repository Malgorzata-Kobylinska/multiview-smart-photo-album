# Submissions and leaderboard scores

Scores are on the hidden test set, as shown by the evaluation server (rounded to 0.1).
Each team could upload 5 submissions per day, at least 15 minutes apart, and the best one counted.

## Early pipeline

| Submission | Change | Score |
|---|---|---|
| first candidate | first complete pipeline (an earlier upload failed: Windows `\` paths inside the zip) | 87.0 |
| team best in early December | improved pipeline | 87.5 |
| 88.3 package | core pipeline + fine-tuned MiniLM event encoder + story links + type pairs | 88.3 |

## Probes on the 88.3 package

| Submission | Change | Score |
|---|---|---|
| noise060 | noise threshold 0.5 → 0.6 | 88.2 |
| share4 | sharper choice of the key shot within a burst | 88.2 |
| combined | five changes that each helped in cross-validation, together | 88.0 |

These changes were positive in album-grouped cross-validation but negative on the test set. After
this we tested one change at a time.

## Second pipeline (88.4 package) and diagnostics

| Submission | Change | Score |
|---|---|---|
| 88.4 package | a second, gradient-boosted pipeline votes yes/no on key-photo candidates near our cut-off | 88.4 |
| highlights ×1.25 | 25% more key photos per story | 87.7 |
| no highlights (diagnostic) | no key photos at all: measures story type + segmentation alone | 58.9 |
| kw15 | decisive-word evidence for story types | 88.4 |
| vote 0.8 / vote 1.2 | stronger yes/no votes | 88.5 / 88.5 |
| vote 1.8 | even stronger votes | 88.4 |
| **softvote** | **soft votes: the second pipeline's key probability relative to its own cut-off** | **88.6** |
| late variants | soft votes + story types from the second pipeline; stronger soft votes | best score stayed 88.6 |

## Reading the diagnostics

- Without key photos the score was 58.9 = 0.3 · type + 0.3 · segmentation. Both parts were therefore
  about 98% on the test set.
- That puts the key-photo F1 of the 88.6 submission at about (88.6 − 58.9) / 0.4 ≈ 74. Key photos
  were by far the largest remaining source of error.
- Predicting 25% more key photos cost 0.7 points. That matches a test set dominated by templated
  albums, the kind where over-predicting hurts most in cross-validation.
