# Evaluation protocol

## Reference benchmark

The simulated room is 6 × 4 × 3 m with a vertical temperature profile. Each trial uses 170, 260 and 340 Hz signals, eight initial positions, 12 candidate extra microphone sites, 12 possible source locations and 24 hidden map sites. The reference uses a 37 × 27 × 25 modal representation. Estimation uses 17 × 11 × 12 modes, retaining only the relevant symmetry class in depth.

The development, calibration, test and replication seeds are 612401 through 612404 respectively. The reproduction script uses the last seed and the previously frozen single-source thresholds, with candidate 9 as the fixed extra site (zero based). It generates the original draws, including the −18 dB cases needed for random-stream consistency. Only single sources and the −24 dB pairs enter the published comparison. No scoring on the archived cases is blind.

A pressure pass means the squared complex prediction error summed across hidden locations and tones divided by total true field energy is at most 0.1. Joint success also requires the exact unordered pair. Report false additions on singles separately. Repeat draws from one room are related. Resample entire room profiles in paired comparisons.

## Fresh acoustic inputs and outputs

Generate inputs in a folder outside any candidate workspace. A fixed extra site holds measurement cost constant. This is a baseline for the inverse problem with a restricted room model. The proposed adaptive acquisition and broader spatial-medium task would require separate experiments.

| Public input array | Meaning |
| --- | --- |
| pressure | Complex pressure with shape (N, 3, 9), ordered by case, frequency and microphone |
| temperatures | Shape (N, 2), mean endpoint temperature in °C and ceiling-minus-floor difference in K |
| source_positions | 12 candidate sites in metres, ordered by length, height and depth |
| microphones | 9 positions with the same coordinate convention |
| query_positions | 24 locations to predict, with no observed pressures supplied |
| frequencies_hz | 170, 260 and 340 Hz in order |

A candidate returns a NumPy NPZ file with the input row order unchanged. Use a signed integer array named `sites` with shape (N, 2) and a complex array named `field` with shape (N, 3, 24). A source pair has two distinct IDs in 0–11. One source uses (ID, −1). An abstention uses (−1, −1). Keep all rows and supply finite values throughout. A deferred pair remains a failure in joint recovery. The report counts deferred singles separately to expose apparent gains in specificity.

For a real test, the evaluator generates new inputs, runs each solver under the same resource limits in its own sandbox and scores frozen predictions against the key. Never send the key or reference predictions to the candidate. Do not run unreviewed candidate code alongside the evaluator. Fix thresholds before scoring and report unsuccessful runs.

## Proposed design scoring

This is an evaluation contract for future work. The numerical examples in the tests are software fixtures only.

1. Build targets from feasible hidden unit cells. Hold out entire geometry families. Keep exploratory, possibly infeasible requests in a separate set.
2. Lock material choices, mass, connectivity, minimum feature size, solver-call budget, inner frequency grid, temperature range and geometric perturbations before opening the test. Reserve up to five submitted designs per target.
3. Have an independent evaluator reject infeasible geometries, recompute both edges on a finer Bloch finite-element mesh and solve a finite array. Use the same forcing, boundary conditions, sensor position and beam length in the reference. Define vibration reduction in dB as 20 log10(reference amplitude / candidate amplitude). Treat nonfinite checks or a vanishing reference amplitude as an evaluation error and review the test condition.
4. For the proposed nominal pass, require ≤2% relative error at **both** edges and ≥10 dB reduction at the worst point of the declared inner grid. Report robustness across perturbations separately, repeating the same test for each condition.

Use `python score_designs.py targets.csv reviews.csv` with comma-separated UTF-8 data and headers.

- `targets.csv` has target_id, low_hz and high_hz. Each distinct target enters the denominator once.
- `reviews.csv` has target_id, slot, status, low_hz, high_hz and min_reduction_db. Slot must be 1–5. Status is verified, invalid, solver_error or timeout. A verified row requires all measurements, obtained by the evaluator. A failed row still uses a slot and can leave the measurements blank.
- One independently verified passing design counts as one solved target. Missing submissions count as unsolved. Duplicate slots, unknown targets and invalid input values raise an error.

## Model comparison and feedback

Use a named, versioned reference coding assistant and the same repository revision, prompt, tool allowance, time and numerical budget. Proposed design is five independent attempts per task, each allowing one repair after a standard test message. Log first-pass and repaired success on all attempts. Record timeouts, edits and regressions as well as improvements. Compare the resulting methods on matched cases, with paired 95% intervals resampling entire profiles or target families. Report the raw numbers behind each rate.
