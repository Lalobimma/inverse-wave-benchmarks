# Structured feedback

For every evaluation round I will supply a paired result summary, a log of failed attempts and reproducible examples for failures that materially affect the conclusion. I will report regressions, abstentions, invalid designs and timeouts alongside improvements.

## What to return

1. Record the repository revision, software versions, task, model and mode, prompt revision, test seed or restricted case identifier, time and solver-call budget.
2. State the expected result, the actual result and the rule that failed. Keep a minimal safe input, the relevant code change and the shortest test command that reproduces the behavior.
3. Record elapsed time, number of tool and solver calls, manual changes and any retry. Record unresolved cases, including cases where reaching a conclusion is impossible from the available measurements.
4. Rerun both versions on the same frozen case. Capture the observed difference and whether it fixed the issue, caused a regression or left it unresolved. Describe a cause as confirmed only after an isolating test supports it.

Use [feedback_template.csv](../feedback_template.csv) for new comparisons. Leave unmeasured values blank. Never substitute zero for a missing measurement. The [two examples](../feedback.csv) are archived acoustic solver failures. They have no AI prompt, human intervention count or logged repair.

## Example for a missed source

- Case P00-C15 has sources at sites 4 and 5. The adaptive baseline selects site 4 only.
- The pressure NMSE is −20.18 dB, which passes the field criterion. The joint criterion fails because site 5 was missed.
- Run `python verify.py` to recount the case or `python reproduce.py` to regenerate its entire profile.
- A proposed retest would hold the room and noise fixed and compare a different microphone selection rule. A change in pressure error alone cannot resolve this failure.

## Sharing

Store new raw runs outside Git. Use synthetic examples or approved aggregates in external reports. Withhold secrets, private manuscripts, personal data and unreleased test labels unless separately authorized. For blind tests, disclose seeds only after the evaluation has closed.
