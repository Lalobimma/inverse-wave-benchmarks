# Reference data

## Acoustic localization

`outcomes.csv` comes from `portfolio/adaptive/results/direct0/replica.csv.gz`. Each of 96 simulated room profiles has 12 single-source trials (cases 0 to 11) and 12 pairs with the second source 24 dB weaker (cases 12 to 23). The −18 dB group is excluded. Three placement policies share the same underlying cases. Trials from a given profile are related. The original policy named `ordinary` is called `adaptive` here.

- Source IDs run from 0 to 11. A blank `weak` field denotes one source. Pair IDs index the 66 unordered pairs of distinct sites in lexicographic order, starting at zero.
- A score above its frozen cutoff selects the pair estimate. Otherwise the solver uses the single estimate. The pressure check uses the selected estimate’s stored normalized mean squared error at 24 hidden points. Joint success on a pair requires both exact sites and error ≤ −10 dB. False additions use only single-source cases.
- `feedback.csv` shows two actual examples from the simulation archive. Timing, human edits and repeat-run fields are blank where they were unrecorded or inapplicable. These examples illustrate the proposed feedback format.

## Metamaterial diagnostics

`periodic_scan.csv` contains both gap estimates and the bare beam’s first modal frequency from `metamaterial_research/results/periodic_temperature_scan.csv`. The inclusive edge test is a retrospective diagnostic on a 1 °C grid from −40 to 40 °C under one assumed thermal law. The 81 grid points come from the same design. They cannot establish a weather probability, a manufacturing failure rate or vibration isolation in a finite beam.

`search_stops.csv` contains 28 combinations from `cap_designs.csv` with two differential-evolution starts each. A search that did not converge missed a numerical stopping tolerance and may still have returned a useful design.

`layout_peaks.csv` selects four rows of `nested_cap_designs.csv` under the inherited thermal law. Peak acceleration per unit force is expressed in (m/s²)/N. Lower peaks are better. The ranking changes with the range of temperatures over which the damping cap applies. All results are simulations.

## Traceability

Original acoustic archive SHA-256

`4658ee226d0c855afdd988ce796330f460bba96f7e053b66db123cbec8dfe5ec`

The tables support the pressure, placement, temperature and optimization counts in this benchmark. The neural comparison and wall-response replay are separate studies. This repository reproduces the direct inverse baseline and the periodic gap analysis.
