# Protocol: question selection on real emergency visits

Written on 2026-12-24, before any model was fitted and before any test result existed. Changes made later are listed at the end with a reason.

## The question

On real emergency visits, does choosing the next measurement for each patient (expected information gain) beat asking in one good fixed order?

"No, a fixed order is just as good" is an acceptable answer.

## Data

The 2022 Emergency Department public-use file of the National Hospital Ambulatory Medical Care Survey (NHAMCS), from the US National Center for Health Statistics.

- [Data file](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/dataset_documentation/nhamcs/stata/ed2022-stata.zip), [codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf), [data use agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html).
- Statistical analysis only. We make no attempt to identify any person or hospital. The hospital code is used only to split the data, and no result is reported for a single hospital.
- The raw file is not committed. `experiments/download_nhamcs.py` fetches it, checks its fingerprint and counts, and writes `results/real/data_checks.json`.

No records are invented or simulated, and no missing value is filled in.

## Who is included

Adults (18 or over) whose visit has a nurse triage level from 1 to 5. The flow from all visits to the final sample is in `results/real/data_checks.json`.

An age that NCHS imputed (`AGEFL` = -9) counts as unknown, so that visit cannot be confirmed as adult and is left out. Children are left out because normal vital signs differ.

## Label

| Label | Triage level (`IMMEDR`) |
| --- | --- |
| emergent | 1 and 2 |
| urgent | 3 |
| routine | 4 and 5 |

This is the level a nurse assigned on arrival. It is not the true urgency, and every place that shows results will say so.

## Inputs

**Known at the start**

| Input | Values |
| --- | --- |
| Age band | 18-24, 25-44, 45-64, 65-74, 75 or over |
| Arrived by ambulance (`ARREMS`) | yes, no |
| Main reason for visit (`RFV1`) | 13 groups, below |

**Items that can be asked or measured next (core set)**

| Item | Column | Values |
| --- | --- | --- |
| Breathing rate | `RESPR` | 8 or less, 9-11, 12-20, 21-24, 25 or more |
| Oxygen saturation (%) | `POPCT` | 91 or less, 92-93, 94-95, 96 or more |
| Systolic blood pressure | `BPSYS` | 90 or less, 91-100, 101-110, 111-219, 220 or more |
| Pulse | `PULSE` | 40 or less, 41-50, 51-90, 91-110, 111-130, 131 or more |
| Temperature (°C) | `TEMPF` | 35.0 or less, 35.1-36.0, 36.1-38.0, 38.1-39.0, 39.1 or more |
| Pain score | `PAINSCALE` | 0, 1-3, 4-6, 7-10 |
| Seen in this department in the last 72 hours | `SEEN72` | yes, no |
| A second reason for visit is written down | `RFV2` | yes, no |

The vital-sign bands are the NEWS2 bands (Royal College of Physicians, 2017), using oxygen scale 1. Pain is not part of NEWS2. No band was tuned on this data.

**Extended set, reported separately.** The core items plus 20 history items from the chart's checkboxes: alcohol misuse, dementia, asthma, cancer, stroke or TIA, chronic kidney disease, COPD, heart failure, coronary disease, depression, diabetes (the three diabetes boxes combined), end-stage kidney disease, past blood clot, HIV, high lipids, high blood pressure, obesity, sleep apnoea, osteoporosis and substance misuse. These may have been written down after triage.

**Never used:** diagnoses, tests, medicines, procedures, disposition, waiting time, length of stay, `INJURY`, and the hospital code (except to split). The code reads only the columns named above, and a test checks that changing any other column changes nothing.

### Reason-for-visit groups

These are the headings of the codebook's Reason for Visit Classification (Appendix II).

| Group | Codes |
| --- | --- |
| General symptoms (includes chest pain, 1050, and fever, 1010) | 1001-1099 |
| Psychological and mental symptoms | 1100-1199 |
| Nervous system symptoms | 1200-1259 |
| Cardiovascular and lymphatic symptoms | 1260-1299 |
| Eye and ear symptoms | 1300-1399 |
| Respiratory symptoms | 1400-1499 |
| Digestive symptoms | 1500-1639 |
| Genitourinary symptoms | 1640-1829 |
| Skin, nail and hair symptoms | 1830-1899 |
| Musculoskeletal symptoms | 1900-1999 |
| Disease module | 2001-2999 |
| Injuries and adverse effects | 5001-5999 |
| Other: screening, treatment, test results, administrative, uncodable, blank | everything else |

The injury group here comes from the coded reason for visit. It is not the `INJURY` flag, which also uses diagnosis codes.

## Special codes and missing values

- `-9` (blank) and `-8` (unknown) mean **not recorded**.
- `PULSE` = 998 means the pulse was found by Doppler. It is not a heart rate, so it is not recorded.
- `TEMPF` has one implied decimal: 986 is 98.6 °F. It is converted to Celsius, rounded to one decimal, then banded. 998 and 999 are real readings (99.8 and 99.9 °F).
- History items are not recorded when the whole history block is blank (`NOCHRON` = 2).
- Values are used as recorded. We do not remove unusual readings such as a breathing rate of 150.
- `RFV2` blank is read as "no second reason written down". This is a statement about the record, not about the patient.

**Main analysis.** Asking for an item that was not recorded uses up one turn and leaves the posterior unchanged. This assumes values are missing at random.

**Sensitivity analysis.** "Not recorded" becomes one more possible value for every input, known or asked. Everything else is the same.

## Splits

By hospital, never by visit: 74 hospitals for training, 15 for validation, 29 for calibration and 29 for testing (about 50, 10, 20 and 20% of 147). Splits are drawn with seeds 0 to 99. Every method uses the same 100 splits.

## Models

All are refitted on each split, on its training hospitals.

1. **Naive Bayes network** with Dirichlet smoothing.
2. **Tree-augmented network (TAN).** A maximum-weight spanning tree on the conditional mutual information between inputs given the label, computed without smoothing from training records where both inputs were recorded. The tree is rooted at age band. Each probability table is estimated from the records where the input and its tree parent were both recorded.
3. **Logistic regression** (multinomial) on all items at once. An input that was not recorded has all its indicator columns set to zero. It is a reference, not a question-asking method.
4. **Majority baseline:** every visit gets the training hospitals' label shares.

**Smoothing** is chosen per split, per model and per item set, from 0.1, 0.25, 0.5, 1, 2, 4, 8 and 16, by the lowest log loss on the validation hospitals with all items shown. The logistic regression's penalty `C` is chosen the same way from 0.01, 0.03, 0.1, 0.3, 1 and 3.

**The primary model is the TAN.** Naive Bayes results are reported beside it and do not change the primary answer.

## Ways of choosing the next item

1. **Expected information gain** about the label, computed from the model. It does not know in advance whether an item was recorded.
2. **Learned fixed order.** On training hospitals, add items one at a time, each time taking the one that lowers training log loss the most. All patients then get that order.
3. **NEWS2-style clinical order:** breathing rate, oxygen saturation, systolic blood pressure, pulse, temperature, pain, seen in 72 hours, second reason, then history items in the order listed above.
4. **Highest answer entropy:** the item whose value is least predictable.
5. **Random order,** drawn once per patient with a fixed seed.
6. **All items at once.**

Ties go to the item listed first.

The learned fixed order can see how often each item is recorded, through the training data. Information gain, as defined here, cannot. That is a known handicap for information gain in the main analysis. The sensitivity analysis removes it.

## Primary comparison

**Log loss after 3 questions, expected information gain minus learned fixed order,** on test visits, core set, TAN, paired by split. Log loss uses the natural logarithm.

We report the mean difference, its standard deviation, the 2.5th and 97.5th percentiles over the 100 splits, and the share of splits where information gain is lower.

**Decision rule.**

- "Information gain is better" only if the whole 2.5th to 97.5th percentile range is below zero.
- "The fixed order is better" only if the whole range is above zero.
- Otherwise: "no clear difference".

The 100 splits reuse the same visits, so this range describes how much the answer moves between splits. It is not a confidence interval, and we do not report a p-value.

## Secondary measures (described, not used for the decision)

For every method after 1 to 8 questions, on both item sets:

- log loss;
- macro-F1 of the most probable label;
- share of emergent visits rated lower than emergent;
- calibration error (top-label, 10 equal-width bins);
- mean entropy of the posterior, in bits;
- accuracy, always shown next to the majority baseline.

Lower entropy alone does not count as success, because a model can be confident and wrong.

## Safety layer

Conformal prediction sets at α = 0.10, with score 1 minus the probability of the true label, using the TAN:

- marginal and Mondrian (per label) sets;
- after 3 questions (information gain and learned fixed order) and after all items;
- coverage overall and for each label, and set size.

The whole experiment is repeated with splits by visit, in the same proportions, to show how much ignoring hospitals changes the picture. Visits from one hospital are not independent, so the conformal guarantee does not strictly hold across hospitals.

## What had already been looked at

Before writing this, we read the codebook and looked at counts in the whole file: the flow table, how often each input is missing, how that differs by label, how many visits each reason group has, how visits and emergent shares spread across hospitals (summaries only), and the extreme values of vital signs. No model was fitted and nothing was split. None of this was used to choose an input, a band or a model, except that the reason groups follow the codebook's own headings.

## Changes since this was written

**2026-12-25, approved as written.** The protocol was approved with no change to the inputs, groups, primary comparison or decision rule.

**2026-12-25, details filled in before any model was fitted.** The text above left these open. Reason: the code needs one exact meaning for each.

- Smoothing strength `a` is a pseudo-count added to every cell of every table, including the label shares. The estimate is (count + a) / (total + a × number of values). If two strengths tie on validation log loss, the smaller is used. The same rule applies to `C`.
- In the sensitivity analysis, the extra value "not recorded" is added only to inputs that can be unrecorded. Age band, reason group and second reason never are, by the rules above.
- After all 8 core questions, every order has asked the same items, so all orders must give identical results there. This is used as a check.
- On the extended set, methods are followed for 8 questions, and "all items" uses all 28.
- Macro-F1 gives a label with no true and no predicted visits an F1 of zero.
- Random orders are drawn separately for each visit and split.
- Splits by visit use 50, 10, 20 and 20% of the visits, with the same seeds. Only the safety layer is repeated on them, on the core set.
- The worked example in `SUMMARY.md` uses the network from split 0 and an invented profile, not a visit from the file: aged 65-74, arrived by ambulance, respiratory symptoms.

**2026-12-25, after the results: file layout only.** This file and `THEORY.md` moved to `docs/`, and `SUMMARY.md` was removed. The worked example described above is still in `results/real/summary.json`, under `example`. No input, method, comparison or result changed.
