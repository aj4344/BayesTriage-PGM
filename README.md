# BayesTriage-PGM

Exact and variational inference in Bayesian networks, and information-theoretic active questioning for
emergency triage.

A triage nurse has time for only a few questions and measurements, so their order matters. A
probabilistic graphical model gives a natural way to choose: keep a posterior over the triage level,
and ask next for the item with the largest *expected information gain* (EIG), the expected drop in the
posterior's entropy. This project asks whether choosing the next item separately for each patient beats
asking everyone in one good fixed order. It answers in two settings. The first is real data: 8,160
adult visits to 147 US hospitals from the NHAMCS 2022 survey, with networks learned from records and
tested on hospitals they have not seen. The second is a controlled 36-variable clinical Bayesian
network, where the truth is known, exact inference is possible, and the error of variational inference
can be measured.

- [Technical report](report/report.pdf) (4 pages)
- [Theory](docs/THEORY.md): derivations, each with a small worked example
- [Protocol](docs/PROTOCOL.md): inputs, primary comparison and decision rule, written before any model
  was fitted

This is research code. It has not been validated for clinical use.

## Findings

- **On real visits, EIG shows no clear advantage over a fixed order.** After 3 questions, the log loss of
  EIG minus that of a learned fixed order is +0.0043 (lower is better). The middle 95% of 100 hospital
  splits runs from −0.0065 to +0.0153. The range also includes zero with naive Bayes, with medical
  history added, and with "not recorded" treated as an answer.
- **More confident is not more correct.** Over 8 questions the entropy of the tree-augmented network
  (TAN) falls from 1.26 to 1.09 bits while its log loss rises from 0.892 to 0.906. Logistic regression
  (0.871) and naive Bayes (0.881) both predict better. With 3 EIG questions, the TAN's most probable
  level is too low for 81% of emergent patients.
- **When the model is correct, EIG helps.** On simulated patients, 5 questions chosen by EIG on the
  triage level give 0.784 triage accuracy, against 0.662 for random questions. If 20% of answers are
  wrong, however, EIG rates 70% of emergent patients too low (81% when it targets the condition), and a
  fixed red-flag checklist only 57%.
- **Mean-field inference is overconfident; keeping one dependence fixes it.** After 5 questions its KL
  divergence from the exact posterior is 0.155 bits. A structured family that keeps the link between
  the condition and each mechanism reduces this to 0.00006 bits.

## Results

Mean ± standard deviation, over 100 hospital splits (real), 10 seeds of 1,000 patients (simulated), or
200 calibration sets (simulated conformal rows). Real labels are the level a nurse assigned.

| Setting | Method | Main measure | Second measure |
| --- | --- | :-: | :-: |
| **Real visits, 3 questions** | | *Log loss* | *Emergent rated too low* |
| | Majority class | 0.992 ± 0.024 | 1.000 ± 0.000 |
| | TAN, EIG | 0.894 ± 0.030 | 0.806 ± 0.041 |
| | TAN, learned fixed order | 0.890 ± 0.028 | 0.809 ± 0.044 |
| | TAN, random order | 0.893 ± 0.028 | 0.835 ± 0.041 |
| | Naive Bayes, EIG | 0.880 ± 0.025 | 0.754 ± 0.045 |
| **Real visits, all 8 items** | TAN | 0.906 ± 0.033 | 0.792 ± 0.046 |
| | Naive Bayes | 0.881 ± 0.027 | 0.733 ± 0.044 |
| | Logistic regression | 0.871 ± 0.025 | 0.790 ± 0.045 |
| **Simulated, 5 questions** | | *Triage accuracy* | *Entropy of condition (bits)* |
| | EIG on the triage level | 0.784 ± 0.009 | 1.79 ± 0.04 |
| | EIG on the condition | 0.758 ± 0.008 | 1.64 ± 0.04 |
| | Red-flag checklist | 0.683 ± 0.013 | 2.22 ± 0.01 |
| | Random questions | 0.662 ± 0.010 | 2.16 ± 0.02 |
| **Inference, 5 questions** | | *KL from exact (bits)* | *Entropy of condition (bits)* |
| | Mean field | 0.155 ± 0.005 | 1.21 ± 0.04 |
| | Structured variational | 0.00006 ± 0.00001 | 1.64 ± 0.04 |
| **Conformal check, target 0.90** | | *Coverage, all* | *Coverage, critical class* |
| | Real, one threshold | 0.901 ± 0.013 | 0.710 ± 0.043 |
| | Real, one threshold per level | 0.901 ± 0.012 | 0.902 ± 0.025 |
| | Simulated, one threshold | 0.900 ± 0.010 | 0.28 ± 0.15 |
| | Simulated, one threshold per condition | 0.904 ± 0.010 | 0.93 ± 0.07 |

The critical class is "emergent" for real visits and aortic dissection for simulated patients. The two
studies differ in questions, patients and labels, so their accuracies must not be compared.

![Real visits: log loss, entropy and paired differences by question policy](figures/fig10_real_questions.png)

*Real visits. Left and middle: TAN, mean over splits. Right: EIG minus each other order after 3 questions,
with the middle 95% of splits. Left of zero favours EIG.*

![Exact against variational inference on simulated patients](figures/fig3_kl_exact_vs_variational.png)

*Simulated patients. Mean field drifts away from the exact posterior as evidence arrives; the structured
family does not.*

## Method

**Real visits.** Triage level is grouped as emergent (1 and 2), urgent (3) or routine (4 and 5). Age band,
ambulance arrival and reason for visit are known at the start. The system chooses among eight items:
breathing rate, oxygen saturation, systolic blood pressure, pulse, temperature, pain score, a visit in
the last 72 hours, and a second complaint. Vital signs use RCP NEWS2 Scale 1 cut-points. An item that
staff did not record uses up a question and leaves the posterior unchanged.

**Learned networks.** Naive Bayes and a TAN with a Chow-Liu tree, both with Dirichlet smoothing. Hospitals,
never visits, are split into training (50%), validation (10%), calibration (20%) and test (20%).

**Simulated patients.** A hand-written network links risk factors, nine conditions, hidden mechanisms and
24 yes/no findings. The survey does not record these findings, so the two studies stay separate.

**Inference.** Exact posteriors come from variable elimination. Mean-field and structured variational
inference maximise the evidence lower bound by coordinate ascent.

**Downstream check.** Conformal prediction turns a posterior into a set of labels with a coverage target.
It is used here only to test calibration. On real visits, one threshold per level restores coverage of
emergent patients, but the sets then hold 2.27 of the 3 levels on average. On simulated patients,
conformal risk control at α = 0.02 holds the average under-triage loss at 0.019 ± 0.004, yet 0.158 ± 0.031
of emergent patients are still rated too low.

## Reproduce

```bash
make install     # pip install -e .
make test        # pytest
make reproduce   # python experiments/run_all.py
```

`make audit` checks every number in this file and in the report against `results/`. `make report` rebuilds
the PDF. The raw survey file is not stored here: `python experiments/download_nhamcs.py` fetches it and
checks its counts. Without it, the real study is skipped and its saved results are used. The
[NCHS terms](https://www.cdc.gov/nchs/policy/data-user-agreement.html) allow statistical analysis only,
with no attempt to identify any person or hospital.

| Path | Contents |
| --- | --- |
| `src/bayestriage/` | Networks, exact and variational inference, question policies, conformal layer |
| `src/bayestriage/realdata/` | Survey coding, learned networks, question selection, hospital splits |
| `experiments/` | Studies, figures, report tables, audit |
| `results/`, `figures/`, `report/` | Saved results, figures, technical report |

## Limitations

**Real visits**

- Labels are nurse decisions, not outcomes. Records were collected after the visit, and no live interview
  took place.
- Results are unweighted, so they are not national estimates.
- Answers exist only for what staff recorded. The pain score is missing for 25% of the sample, and we
  assume values are missing at random.
- The learned order can take into account which items often go unrecorded. EIG cannot, which may hold it
  back.
- Naive Bayes often chose the strongest smoothing on offer, so a wider range might have helped it.
- Visits to one hospital are not independent, so the conformal guarantee does not strictly hold for new
  hospitals.

**Simulated patients**

- Probabilities are hand-written, and each patient has exactly one condition.
- EIG is greedy and neglects rare dangers. After 3 questions, sets built with one threshold cover aortic
  dissection 0.03 of the time under EIG on the condition, against 0.65 under the checklist.
- Conformal coverage fails when the link between answers and conditions changes after calibration. At
  drift strengths 0.5, 1 and 2 it falls to 0.880, 0.822 and 0.672.
- When the new population contains patients unlike any in calibration, valid sets hold 7.73 of 9
  conditions, which is useless in practice.

## References

- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., and Schuster, T. (2024). Conformal risk control. *ICLR*.
- Angelopoulos, A. N., Bates, S., Malik, J., and Jordan, M. I. (2021). Uncertainty sets for image classifiers using conformal prediction. *ICLR*.
- Chow, C. K., and Liu, C. N. (1968). Approximating discrete probability distributions with dependence trees. *IEEE Transactions on Information Theory*, 14(3), 462-467.
- Friedman, N., Geiger, D., and Goldszmidt, M. (1997). Bayesian network classifiers. *Machine Learning*, 29, 131-163.
- Jordan, M. I., Ghahramani, Z., Jaakkola, T. S., and Saul, L. K. (1999). An introduction to variational methods for graphical models. *Machine Learning*, 37, 183-233.
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *Annals of Mathematical Statistics*, 27(4), 986-1005.
- National Center for Health Statistics (2022). *National Hospital Ambulatory Medical Care Survey: 2022 emergency department public-use file*. CDC.
- Romano, Y., Sesia, M., and Candès, E. J. (2020). Classification with valid and adaptive coverage. *NeurIPS*.
- Royal College of Physicians (2017). *National Early Warning Score (NEWS) 2*. London.
- Sadinle, M., Lei, J., and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. *Journal of the American Statistical Association*, 114(525), 223-234.
- Tibshirani, R. J., Foygel Barber, R., Candès, E. J., and Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*.
- Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
