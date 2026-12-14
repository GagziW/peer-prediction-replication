# GPQA sensitivity analysis from aggregate counts

Run `python -m gpqa_counts` from the repository root with Python 3.11 and NumPy.
Use normal Python mode so validation assertions run. Add `--out gpqa-replay.json`
to create a new file with the computed statistics. No network access is needed.

The command checks the numerical results against `expected/gpqa.json` with an
absolute tolerance of 1e-10 for floating point values. It enumerates 30,720
setting profiles for each of two reporting rules and three rewards. It checks
all 625 unilateral maps per setting, evaluates deviations chosen on calibration
data, computes held-out best responses, and checks all ten reference agents on
both halves. The same 75 items per half enter the denominators, including when
a response is invalid.

## What the counts contain

`counts.npz` contains only integer arrays. Model order follows the reference
JSON. Each model's settings follow the archive's ascending setting index.

- `sizes` gives the number of settings per agent and `n` the number of items
  per half. Each half has a separate set of counts and token totals.
- `*_counts[a,z,b,w]` counts joint occurrences of output positions z and w
  under model-settings a and b. The diagonal gives marginal counts. Invalid
  outputs contribute zeros to all four indicators. The covariance used for
  scoring is (joint count − marginal product / n) / (n − 1).
- `*_tokens` gives total tokens per model-setting. Costs use the mean in
  thousands of tokens per item.
- `correct_counts` stores six paired 2 by 2 tables in identity then pairs order,
  with rewards 8, 32 and 128 for each. Rows record whether unchanged reports at
  the selected settings give a correct plurality. Columns record whether the
  played rule gives a correct plurality. Both axes use 0 for wrong and 1 for
  correct. These tables enter accuracy evaluation only, after fitting.
- `bootstrap_hist` stores frequencies of the signed difference in correct counts
  (unchanged minus played) from −75 to 75 over 2,000 paired item resamples
  with seed 42. The public check takes the 2.5th and 97.5th percentiles of the
  stored distribution after dividing by 75. Fresh item-level resampling and
  independent verification of the votes require the original archive.

## Optional private audit

Holders of the exact historical archive can run
`python -m gpqa_counts --archive /path/to/archive.zip` with pandas and PyArrow
installed. The reader in `joint/gpqa.py` verifies the archive SHA-256.
The audit regenerates every array in memory, including the paired resamples,
and checks exact equality with the distributed counts. The evaluator reads the
key only after the calibration choices have been frozen. The archive, benchmark
text, item-level outputs and answer keys are excluded from this release.
