# Inverse wave benchmarks

This private research repository tests two ways that a wave calculation can mislead a design decision. An accurate pressure map can hide a missing source. A periodic band gap can shift away from the intended frequency as temperature changes.

The [163-page research draft](docs/Acoustic_Research_Draft.pdf) covers the acoustic work. It is a working manuscript. The periodic beam benchmark is a separate simulation study.

## Reproduce the evidence

The reference environment is CPython 3.11.9 on CPU, NumPy 1.26.4 and SciPy 1.13.1. No API key, model weights or commercial simulator is needed. From the repository root, use a clean Python 3.11 environment.

```sh
python verify.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py --full
```

- `verify.py` requires only the standard library. It recounts stored predictions, verifies the pairing and checks the search and temperature summaries. Compare its output with [expected.txt](expected.txt).
- The full suite has 22 tests. Fifteen need only the standard library. Seven require both numerical libraries. The tests include corrupted records, missing rows, threshold boundaries, withheld data and rejection of invalid designs.
- `reproduce.py --full` regenerates the 96 acoustic profiles and checks 6,912 policy decisions. It also solves the periodic beam at all 81 temperatures by finite elements and a transfer matrix. Omit `--full` for a quick single-profile check plus the thermal sweep. Use `--json new-name.json` for a machine-readable report. Compare with [the reference run](docs/reference_run.json). Small floating-point differences are expected across platforms.

## Reference results

| Task | Result | Denominator |
| --- | --- | --- |
| Adaptive ninth microphone, pressure pass | 1,152 | 1,152 simulated weak pairs |
| Adaptive ninth microphone, joint failure | 527 (45.75%) | Same pairs, 386 missed sources and 141 wrong pairs |
| Adaptive ninth microphone, false addition | 63 (5.47%) | 1,152 separate simulated singles |
| Bare mode outside the periodic gap | 72 (88.89%) | 81 temperatures of one simulated design |
| Search stopping tolerance missed | 22 (39.29%) | 56 differential-evolution starts |

The last row is a recount of archived optimization runs. The full reproduction command does not repeat the optimization. These numbers are method-specific diagnostics. They give no success rate for a general source-and-medium inversion, a unit-cell generator or an AI assistant.

## Evaluate a new acoustic method

[Fresh cases](docs/protocol.md) use eight microphones and a common fixed ninth, giving every solver the same input. The example seed below is for a rehearsal. Choose a different undisclosed seed for a blinded evaluation and run the generator in evaluator-controlled storage.

```sh
python fresh.py generate runs/demo --profiles 3 --seed 725193
python fresh.py predict runs/demo/inputs.npz runs/demo/repeat.npz
python fresh.py score runs/demo/private.npz runs/demo/repeat.npz --reference runs/demo/reference.npz
```

The last command should show zero gains and losses when the reference implementation is compared with itself. Give the competing solver **only** `inputs.npz`. Keep `private.npz`, the output of the reference method and all labels separate. Use a new directory for each run.

## Research extensions

The proposed experiments extend these baselines to joint source and medium estimation and to inverse design of phononic unit cells. The proposed scoring code in [score_designs.py](score_designs.py) evaluates independently checked candidates. It cannot generate a unit cell or certify its physics.

- [Methods and archived data](docs/methods.md)
- [Evaluation protocol and file formats](docs/protocol.md)
- [Feedback process](docs/feedback.md) and [two archived failure examples](feedback.csv)
- [Blank comparison log](feedback_template.csv)

No model service is contacted by these scripts. The examples use simulations. The repository contains no private conversations, credentials or raw room recordings.
