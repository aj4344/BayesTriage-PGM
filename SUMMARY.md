# BayesTriage-PGM in one page

**What it does.** When a patient arrives at an emergency department, someone must decide how urgent the case is. This project keeps a probability for each level (routine, urgent, emergent), updates it after every answer, and picks the next question or measurement that should reduce the uncertainty most. This is called *expected information gain*.

**The data.** There are two separate studies:

- **Real visits:** <!--real/n-->8,160<!----> adult visits to <!--real/hospitals-->147<!----> US emergency departments, from a public CDC survey (NHAMCS 2022). The model learns from some hospitals and is tested on others.
- **Simulated patients:** made-up patients with chest pain or breathlessness, from a network written by hand.

## Three main findings, on real visits

1. **Choosing the next question for each patient did not beat one good fixed order.** After 3 questions the difference in log loss (a measure of prediction error) was <!--real/primary-->+0.0043<!---->, slightly in favour of the fixed order. Across <!--real/splits-->100<!----> random splits it mostly ranged from <!--real/primary/range-->−0.0065 to +0.0153<!---->, so there is no clear difference.
2. **More confident did not mean more correct.** As the main model asked all 8 questions, its uncertainty fell from <!--real/tan/information_gain/entropy_bits/0-->1.26<!----> to <!--real/tan/information_gain/entropy_bits/8-->1.09<!----> bits, but its error rose from <!--real/tan/information_gain/log_loss/0-->0.892<!----> to <!--real/tan/information_gain/log_loss/8-->0.906<!---->. Plain logistic regression did better, at <!--real/logistic/log_loss-->0.871<!---->.
3. **Averages hide the patients who matter most.** A safety layer built to be right 90% of the time covered only <!--real/cp/hospital/information_gain@3/marginal/emergent_pct-->71<!---->% of emergent patients. Setting it separately for each level raised that to <!--real/cp/hospital/information_gain@3/mondrian/emergent_pct-->90<!---->%, but the answer then lists <!--real/cp/hospital/information_gain@3/mondrian/size-->2.27<!----> of the 3 levels on average, which says little.

## What it cannot claim

- It does not know the true urgency. It predicts the level a nurse chose.
- It is not a medical tool. Picking its most likely level would rate <!--real/missed_pct-->81<!---->% of emergent patients too low after 3 questions.
- The figures are not national estimates, and no live interview took place.
- Better results on simulated patients say nothing about real ones.

## Example: choosing the next question

This patient is invented: aged 65-74, arrived by ambulance, with breathing symptoms. The probabilities come from the network learned in the first split.

<!-- BEGIN example -->
Before any question, the network says 4% / 44% / 53% for routine / urgent / emergent. These are the expected drops in uncertainty:

| Possible next item | Expected gain (bits) |
| --- | :-: |
| Breathing rate | 0.110 |
| Pulse | 0.031 |
| Pain score | 0.021 |
| Oxygen saturation | 0.021 |
| Systolic blood pressure | 0.015 |
| Seen in the last 72 hours | 0.008 |
| Temperature | 0.005 |
| Second complaint | 0.004 |

The system asks for **breathing rate**. What it would believe next depends on the answer:

| Answer (breaths per minute) | How likely | Routine / urgent / emergent afterwards |
| --- | :-: | :-: |
| 8 or less | 1% | 8% / 29% / 64% |
| 9-11 | 2% | 3% / 22% / 75% |
| 12-20 | 57% | 6% / 57% / 38% |
| 21-24 | 21% | 1% / 36% / 64% |
| 25 or more | 18% | 1% / 16% / 83% |
<!-- END example -->

Breathing rate wins because its answer can move the decision in either direction.

Built with Claude Code. Details are in [README.md](README.md), [PROTOCOL.md](PROTOCOL.md) and [THEORY.md](THEORY.md).
