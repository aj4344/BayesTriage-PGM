# BayesTriage-PGM

This project uses two sources of data: US emergency visits from a public CDC survey, and simulated patients.

It asks which question to ask, or which measurement to take, next when deciding how urgently a patient needs care.

> **Research code.** It has not been validated for clinical use. Do not use it for care.

Built with Claude Code. A one-page version in simple English is in [SUMMARY.md](SUMMARY.md).

## 1. Problem

A triage nurse has time for only a few questions and measurements, so the order matters. A Bayesian network gives a probability for each triage level after every answer, and *expected information gain* (EIG) picks the item expected to remove the most uncertainty for this particular patient. The main question here is whether that personal choice beats asking everyone in one good fixed order.

**Answer on real visits: <!--real/verdict-->no clear difference<!---->.** After 3 questions, the log loss of information gain minus that of the learned fixed order is <!--real/primary-->+0.0043<!----> on average. Lower is better, so the fixed order is slightly ahead. The middle 95% of <!--real/splits-->100<!----> random hospital splits runs from <!--real/primary/range-->−0.0065 to +0.0153<!---->, which includes zero.

## 2. Methods

| Method | What it does | What is guaranteed |
| --- | --- | --- |
| Naive Bayes network | Learns one table per input from records | Smoothed estimates equal the Dirichlet posterior mean |
| Tree-augmented network | Also lets each input depend on one other input | The tree fits complete training records best; new hospitals may differ |
| Variable elimination | Computes the posterior exactly | Exact, if the model is right |
| Expected information gain | Asks the item expected to remove the most uncertainty | Best single next question under the model; not necessarily best over several |
| Mean-field and structured inference | Approximate the posterior | A lower bound on the evidence that never gets worse as it runs |
| Conformal prediction and risk control | Turn a posterior into a set of candidates, or a cautious triage level | Average coverage or average loss, if calibration and new patients are exchangeable |

The derivations, each with a small example, are in [THEORY.md](THEORY.md). The write-up is [report/report.pdf](report/report.pdf).

## 3. Real emergency visits

**Data.** The NHAMCS 2022 emergency department file from the US National Center for Health Statistics. The label is the triage level *a nurse assigned*, not the true urgency: emergent (levels 1 and 2), urgent (3) or routine (4 and 5). The sample is <!--real/n-->8,160<!----> adult visits to <!--real/hospitals-->147<!----> hospitals: <!--real/n/routine-->2,145<!----> routine, <!--real/n/urgent-->4,493<!----> urgent and <!--real/n/emergent-->1,522<!----> emergent.

**Set-up.** Age band, ambulance arrival and reason for visit are known at the start. The system can then ask for eight items: breathing rate, oxygen saturation, blood pressure, pulse, temperature, pain score, a visit in the last 72 hours, and a second complaint. Vital signs are banded with the NEWS2 cut-points. If staff did not record an item, the question is used up and the posterior stays the same. This assumes that values are missing at random.

**Protocol.** Hospitals, never visits, are split into training (50%), validation (10%), calibration (20%) and test (20%), <!--real/splits-->100<!----> times. [PROTOCOL.md](PROTOCOL.md) fixed the inputs, the primary comparison and the decision rule before any model was fitted.

### Which question next?

Mean ± standard deviation over splits. The label is the nurse's triage level.

<!-- BEGIN real_questions -->
| After 3 questions, tree network | Log loss | Macro-F1 | Accuracy | Emergent rated too low | Calibration error | Entropy (bits) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| Majority class | 0.992 ± 0.024 | 0.238 ± 0.007 | 0.556 ± 0.027 | 1.000 ± 0.000 | 0.030 ± 0.023 | 1.43 ± 0.02 |
| No question | 0.892 ± 0.025 | 0.452 ± 0.020 | 0.579 ± 0.016 | 0.870 ± 0.044 | 0.031 ± 0.013 | 1.26 ± 0.02 |
| Information gain | 0.894 ± 0.030 | 0.475 ± 0.019 | 0.584 ± 0.018 | 0.806 ± 0.041 | 0.059 ± 0.018 | 1.15 ± 0.02 |
| Learned fixed order | 0.890 ± 0.028 | 0.476 ± 0.020 | 0.583 ± 0.018 | 0.809 ± 0.044 | 0.049 ± 0.018 | 1.17 ± 0.02 |
| Clinical fixed order | 0.891 ± 0.030 | 0.477 ± 0.018 | 0.584 ± 0.017 | 0.811 ± 0.043 | 0.050 ± 0.017 | 1.17 ± 0.02 |
| Answer entropy | 0.893 ± 0.027 | 0.463 ± 0.018 | 0.581 ± 0.016 | 0.832 ± 0.041 | 0.048 ± 0.016 | 1.19 ± 0.02 |
| Random order | 0.893 ± 0.028 | 0.465 ± 0.019 | 0.582 ± 0.017 | 0.835 ± 0.041 | 0.044 ± 0.016 | 1.19 ± 0.02 |
| All 8 items | 0.906 ± 0.033 | 0.481 ± 0.018 | 0.586 ± 0.016 | 0.792 ± 0.046 | 0.072 ± 0.018 | 1.09 ± 0.02 |
| Logistic regression, all items | 0.871 ± 0.025 | 0.479 ± 0.026 | 0.592 ± 0.019 | 0.790 ± 0.045 | 0.030 ± 0.013 | 1.24 ± 0.02 |
<!-- END real_questions -->

![Log loss, entropy and paired differences on real visits](figures/fig10_real_questions.png)

- **Information gain does not beat a fixed order,** learned or clinical. With the tree network it does not clearly beat a random order either.
- **More questions made the tree network more confident, not more right.** From 0 to 8 questions its entropy falls from <!--real/tan/information_gain/entropy_bits/0-->1.26<!----> to <!--real/tan/information_gain/entropy_bits/8-->1.09<!----> bits, while its log loss rises from <!--real/tan/information_gain/log_loss/0-->0.892<!----> to <!--real/tan/information_gain/log_loss/8-->0.906<!---->. Lower entropy is not success by itself.
- **Simpler models predict better.** With all items, naive Bayes reaches a log loss of <!--real/naive_bayes/information_gain/log_loss/8-->0.881<!----> and logistic regression <!--real/logistic/log_loss-->0.871<!---->, against <!--real/tan/information_gain/log_loss/8-->0.906<!----> for the tree network.
- **Every model misses most emergent patients** when it simply picks the most probable level: <!--real/missed_pct-->81<!---->% are rated too low after 3 questions with information gain. Accuracy looks acceptable only because about half of the visits are urgent.

The same comparison under other choices gives the same answer. Each cell is the mean difference in log loss after 3 questions, with the middle 95% of splits in brackets. A negative number favours information gain.

<!-- BEGIN real_gaps -->
| Network and inputs | Minus learned fixed order | Splits where lower | Minus random order | Splits where lower |
| --- | :-: | :-: | :-: | :-: |
| Tree network (**primary**) | +0.0043 [−0.0065, +0.0153] | 28% | +0.0010 [−0.0128, +0.0108] | 44% |
| Naive Bayes | +0.0050 [−0.0042, +0.0177] | 20% | −0.0054 [−0.0177, +0.0123] | 86% |
| Tree, "not recorded" as an answer | +0.0073 [−0.0032, +0.0281] | 16% | +0.0040 [−0.0101, +0.0190] | 26% |
| Naive Bayes, "not recorded" as an answer | +0.0055 [−0.0064, +0.0217] | 25% | −0.0020 [−0.0159, +0.0155] | 64% |
| Tree, with medical history | +0.0042 [−0.0071, +0.0182] | 30% | +0.0021 [−0.0119, +0.0191] | 39% |
| Naive Bayes, with medical history | +0.0110 [−0.0016, +0.0307] | 6% | −0.0027 [−0.0175, +0.0132] | 62% |
| Tree, with history, "not recorded" as an answer | +0.0068 [−0.0052, +0.0275] | 19% | +0.0052 [−0.0142, +0.0312] | 34% |
| Naive Bayes, with history, "not recorded" as an answer | +0.0106 [−0.0046, +0.0300] | 15% | −0.0011 [−0.0200, +0.0174] | 53% |
<!-- END real_gaps -->

"Medical history" adds 20 chart items, such as heart failure and diabetes. Staff may have recorded them after triage, so these rows are kept apart from the main result.

<details>
<summary>From all visits to the final sample</summary>

<!-- BEGIN flow -->
| Step | Removed | Left |
| --- | :-: | :-: |
| All visits |  | 16,025 |
| Triage level blank | 364 | 15,661 |
| Triage level unknown | 3,788 | 11,873 |
| No triage reported | 587 | 11,286 |
| Department does not do nursing triage | 1,079 | 10,207 |
| Age imputed | 1 | 10,206 |
| Under 18 | 2,046 | 8,160 |
<!-- END flow -->

</details>

### What each study can and cannot show

The two studies have different questions, patients and labels, so their accuracies must not be compared.

| | Real visits | Simulated patients |
| --- | --- | --- |
| Probabilities | Learned from records | Written by hand |
| Label | Triage level a nurse assigned | The simulated patient's condition, known exactly |
| Can show | Whether a way of choosing questions predicts nurses' decisions at hospitals it has not seen | How the methods behave when the truth is known, including approximate inference and wrong answers |
| Cannot show | Whether the nurse was right, or what a live interview would find | Anything about real patients |

## 4. Simulated patients

Here a hand-written network of 36 variables covers nine causes of chest pain and breathlessness, with 24 yes/no questions. The survey does not record these questions, so this study stays separate. "Misspecified" means that patients come from a randomly changed copy of the network.

<!-- BEGIN policies -->
Interview policies (10 seeds × 1,000 simulated patients, mean ± std over seeds):

| Question policy | Entropy after 5 q. (bits) | Triage acc., 3 q. | Triage acc., 5 q. | Triage acc., 7 q. | Acc., 5 q., misspecified |
| --- | :-: | :-: | :-: | :-: | :-: |
| EIG, diagnosis | 1.64 ± 0.04 | 0.678 ± 0.015 | 0.758 ± 0.008 | 0.792 ± 0.010 | 0.736 ± 0.026 |
| EIG, triage level | 1.79 ± 0.04 | 0.731 ± 0.008 | 0.784 ± 0.009 | 0.813 ± 0.011 | 0.750 ± 0.020 |
| Static EIG script | 1.71 ± 0.04 | 0.674 ± 0.019 | 0.742 ± 0.010 | 0.770 ± 0.014 | 0.721 ± 0.025 |
| Max. answer entropy | 1.83 ± 0.03 | 0.670 ± 0.013 | 0.720 ± 0.012 | 0.758 ± 0.010 | 0.711 ± 0.018 |
| Red-flag checklist | 2.22 ± 0.01 | 0.585 ± 0.016 | 0.683 ± 0.013 | 0.742 ± 0.010 | 0.680 ± 0.024 |
| Random | 2.16 ± 0.02 | 0.613 ± 0.008 | 0.662 ± 0.010 | 0.698 ± 0.007 | 0.661 ± 0.022 |
| All 24 findings (ceiling) | 0.93 ± 0.02 | – | 0.874 ± 0.011 | – | 0.854 ± 0.013 |

Approximate inference, 5 questions:

| Quantity | Value |
| --- | :-: |
| Error of mean field: KL divergence from the exact posterior (bits) | 0.155 ± 0.005 |
| Error of the structured version, same measure (bits) | 0.00006 ± 0.00001 |
<!-- END policies -->

EIG on the diagnosis lowers entropy fastest, as it is built to. For the triage decision, information about the *triage level* does better at every budget. An LLM interviewer is included in [`llm.py`](src/bayestriage/llm.py), but it was never evaluated.

**Wrong answers.** Here each yes/no answer is wrong with the given probability, and the network does not know it. Results are after 5 questions. "Missed emergencies" is the share of emergent patients rated too low.

<!-- BEGIN noise -->
| Wrong answers | Accuracy: EIG, diagnosis | EIG, triage level | Checklist | Missed emergencies: EIG, diagnosis | EIG, triage level | Checklist |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| 0% | 0.758 ± 0.008 | 0.784 ± 0.009 | 0.683 ± 0.013 | 0.675 ± 0.043 | 0.601 ± 0.047 | 0.590 ± 0.029 |
| 5% | 0.722 ± 0.009 | 0.738 ± 0.013 | 0.656 ± 0.012 | 0.720 ± 0.032 | 0.626 ± 0.051 | 0.578 ± 0.041 |
| 10% | 0.679 ± 0.010 | 0.692 ± 0.011 | 0.622 ± 0.015 | 0.765 ± 0.039 | 0.662 ± 0.050 | 0.567 ± 0.044 |
| 20% | 0.609 ± 0.016 | 0.609 ± 0.012 | 0.554 ± 0.019 | 0.814 ± 0.041 | 0.705 ± 0.036 | 0.567 ± 0.058 |
<!-- END noise -->

![Triage accuracy and missed emergencies when answers are wrong](figures/fig12_wrong_answers.png)

Information gain is more accurate at every error rate. After 5 questions the fixed checklist misses fewer emergencies, although with correct answers it is about level with EIG on the triage level, and after 7 questions with correct answers EIG on the diagnosis misses fewer. With 20% wrong answers, EIG on the diagnosis misses <!--noise/0.2/eig/missed_pct-->81<!---->% of them and the checklist <!--noise/0.2/checklist/missed_pct-->57<!---->%.

## 5. Safety layer

A conformal layer returns a set of possible answers instead of one. The target is to include the true answer 90% of the time.

**Real visits.** One shared threshold meets the target on average but includes the true level for only <!--real/cp/hospital/information_gain@3/marginal/emergent_pct-->71<!---->% of emergent patients. A separate threshold for each level (Mondrian) reaches <!--real/cp/hospital/information_gain@3/mondrian/emergent_pct-->90<!---->%, with sets that hold <!--real/cp/hospital/information_gain@3/mondrian/size-->2.27<!----> of the 3 levels on average. That is safe but not very informative.

<!-- BEGIN real_safety -->
| Setting | All | Routine | Urgent | Emergent | Set size (of 3) |
| --- | :-: | :-: | :-: | :-: | :-: |
| New hospitals, 3 questions, one threshold | 0.901 ± 0.013 | 0.839 ± 0.040 | 0.994 ± 0.004 | 0.710 ± 0.043 | 2.01 ± 0.05 |
| New hospitals, 3 questions, one per level | 0.901 ± 0.012 | 0.899 ± 0.027 | 0.902 ± 0.015 | 0.902 ± 0.025 | 2.27 ± 0.06 |
| New hospitals, all items, one threshold | 0.900 ± 0.012 | 0.843 ± 0.036 | 0.993 ± 0.005 | 0.707 ± 0.042 | 2.01 ± 0.05 |
| New hospitals, all items, one per level | 0.901 ± 0.012 | 0.898 ± 0.028 | 0.903 ± 0.016 | 0.898 ± 0.022 | 2.27 ± 0.06 |
| Same hospitals, 3 questions, one threshold | 0.900 ± 0.011 | 0.839 ± 0.025 | 0.994 ± 0.004 | 0.707 ± 0.033 | 2.00 ± 0.04 |
| Same hospitals, 3 questions, one per level | 0.899 ± 0.011 | 0.899 ± 0.021 | 0.898 ± 0.016 | 0.902 ± 0.026 | 2.26 ± 0.05 |
| Same hospitals, all items, one threshold | 0.900 ± 0.011 | 0.844 ± 0.023 | 0.993 ± 0.004 | 0.704 ± 0.032 | 1.99 ± 0.04 |
| Same hospitals, all items, one per level | 0.900 ± 0.010 | 0.900 ± 0.022 | 0.899 ± 0.014 | 0.901 ± 0.026 | 2.26 ± 0.05 |
<!-- END real_safety -->

"Same hospitals" splits by visit, so test patients share hospitals with the training data. Average coverage hardly changes. Its spread across splits is wider for new hospitals: <!--real/cp/hospital/information_gain@3/marginal/sd_emergent-->0.043<!----> against <!--real/cp/visit/information_gain@3/marginal/sd_emergent-->0.033<!----> for emergent patients with one threshold.

**Simulated patients.**

<!-- BEGIN safety -->
Prediction sets after 5 EIG questions, target coverage 0.90 (200 calibration draws of n = 1,000, mean ± std over draws, misspecified model):

| Method | Marginal coverage | Aortic dissection coverage | Mean set size (of 9) |
| --- | :-: | :-: | :-: |
| Posterior credible set | 0.918 ± 0.011 | 0.27 ± 0.09 | 4.17 ± 0.15 |
| Split, LAC score | 0.900 ± 0.010 | 0.28 ± 0.15 | 3.72 ± 0.32 |
| Split, APS score | 0.901 ± 0.010 | 0.27 ± 0.08 | 4.11 ± 0.33 |
| Split, RAPS score | 0.900 ± 0.010 | 0.20 ± 0.08 | 4.06 ± 0.33 |
| Mondrian, LAC score | 0.904 ± 0.010 | 0.93 ± 0.07 | 4.50 ± 0.35 |
| Mondrian, tiered levels | 0.864 ± 0.011 | 1.00 ± 0.02 | 4.67 ± 0.32 |

Risk control and shift:

| Quantity | Value |
| --- | :-: |
| Under-triage loss, most probable condition | 0.082 ± 0.012 |
| Under-triage loss, risk control at α = 0.02 | 0.019 ± 0.004 |
| Emergent patients under-triaged, most probable condition | 0.519 ± 0.048 |
| Emergent patients under-triaged, risk control at α = 0.02 | 0.158 ± 0.031 |
| Over-triage loss, risk control at α = 0.02 | 0.265 ± 0.028 |
| Coverage under full covariate shift, unweighted | 0.892 ± 0.019 |
| Coverage under full covariate shift, weighted (estimated ratio) | 0.905 ± 0.023 |
<!-- END safety -->

The under-triage loss is averaged over all patients, so a small loss can hide a large share of missed emergencies. That is why both are shown.

![Class-conditional coverage of split and Mondrian conformal prediction](figures/fig2_class_conditional_coverage.png)

![Coverage under covariate shift, with and without weighting](figures/fig4_covariate_shift_recovery.png)

## 6. Reproduce

```bash
pip install -e .
pytest
python experiments/run_all.py
```

The real study also needs the CDC file, which is not stored here. Run `python experiments/download_nhamcs.py` before `run_all.py` to fetch it and check its counts. Without the file, the real study is skipped with a message and its saved results are used. By using the data you accept the [NCHS terms](https://www.cdc.gov/nchs/policy/data-user-agreement.html): statistical analysis only, and no attempt to identify any person or hospital.

`run_all.py` rewrites `results/`, `figures/`, `report/generated/` and the numbers in this file. To rebuild the PDF, run `pdflatex report.tex` twice inside `report/`.

## 7. Limitations

**Real visits**

- Labels are nurse decisions, not outcomes.
- Results are unweighted, so they are not national estimates.
- Records were collected after the visit. No live interview took place.
- Real answers exist only for what staff chose to record. The pain score is missing for <!--real/pain_missing-->25<!---->% of the sample.
- Simpler methods tie or win: a fixed order ties with information gain, and naive Bayes and logistic regression predict better than the tree network.
- The learned fixed order can take into account which items often go unrecorded. Information gain cannot, which may hold it back.
- Naive Bayes often chose the strongest smoothing on offer, so a wider range might have helped it.
- The NEWS2 bands were not checked against the original publication.

**Simulated patients**

- The probabilities were written by hand, and each patient has exactly one condition.
- The main results assume truthful answers. Only the wrong-answer experiment relaxes this.
- EIG rarely asks about rare dangers early on. The fixed checklist does.

**Both**

- Not validated for clinical use.
- Coverage and risk are averages over patients, not promises about one patient. The table shows where they fail in the simulation.

<!-- BEGIN limits -->
| Failure mode | Measured effect (target 0.90) |
| --- | :-: |
| Concept drift: the link between interview and condition changes after calibration (drift strength 0.5 / 1.0 / 2.0) | coverage 0.880 ± 0.022 / 0.822 ± 0.051 / 0.672 ± 0.119 |
| No support: nobody aged 65+ in calibration, 75% of the target is | honest infinite weights give coverage 0.975 ± 0.004 with 7.73 ± 0.11 of 9 labels |
| Small strata: n = 200, on average 2.5 dissections | dissection is in every set; mean size 5.47 ± 0.50, against 4.34 ± 0.30 at n = 2000 |
| Pooled quantile hides rare classes | dissection coverage 0.28 ± 0.15 after 5 EIG questions, 0.03 ± 0.03 after 3 |
<!-- END limits -->

## References

```bibtex
@article{chow1968approximating, title={Approximating Discrete Probability Distributions with Dependence Trees}, author={Chow, C. K. and Liu, C. N.}, journal={IEEE Transactions on Information Theory}, volume={14}, number={3}, pages={462--467}, year={1968}}
@article{friedman1997bayesian, title={Bayesian Network Classifiers}, author={Friedman, Nir and Geiger, Dan and Goldszmidt, Moises}, journal={Machine Learning}, volume={29}, pages={131--163}, year={1997}}
@techreport{rcp2017news2, title={National Early Warning Score (NEWS) 2}, author={{Royal College of Physicians}}, institution={Royal College of Physicians, London}, year={2017}}
@misc{nchs2022nhamcs, title={National Hospital Ambulatory Medical Care Survey, 2022 Emergency Department Public-Use File}, author={{National Center for Health Statistics}}, howpublished={Centers for Disease Control and Prevention}, year={2022}}
@book{vovk2005algorithmic, title={Algorithmic Learning in a Random World}, author={Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn}, year={2005}, publisher={Springer}}
@inproceedings{vovk2012conditional, title={Conditional Validity of Inductive Conformal Predictors}, author={Vovk, Vladimir}, booktitle={Asian Conference on Machine Learning}, year={2012}}
@article{sadinle2019least, title={Least Ambiguous Set-Valued Classifiers with Bounded Error Levels}, author={Sadinle, Mauricio and Lei, Jing and Wasserman, Larry}, journal={Journal of the American Statistical Association}, volume={114}, number={525}, pages={223--234}, year={2019}}
@inproceedings{tibshirani2019conformal, title={Conformal Prediction Under Covariate Shift}, author={Tibshirani, Ryan J. and Foygel Barber, Rina and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya}, booktitle={Advances in Neural Information Processing Systems}, year={2019}}
@inproceedings{romano2020classification, title={Classification with Valid and Adaptive Coverage}, author={Romano, Yaniv and Sesia, Matteo and Cand{\`e}s, Emmanuel J.}, booktitle={Advances in Neural Information Processing Systems}, year={2020}}
@inproceedings{angelopoulos2021uncertainty, title={Uncertainty Sets for Image Classifiers using Conformal Prediction}, author={Angelopoulos, Anastasios N. and Bates, Stephen and Malik, Jitendra and Jordan, Michael I.}, booktitle={International Conference on Learning Representations}, year={2021}}
@inproceedings{angelopoulos2024conformal, title={Conformal Risk Control}, author={Angelopoulos, Anastasios N. and Bates, Stephen and Fisch, Adam and Lei, Lihua and Schuster, Tal}, booktitle={International Conference on Learning Representations}, year={2024}}
@article{lindley1956measure, title={On a Measure of the Information Provided by an Experiment}, author={Lindley, D. V.}, journal={The Annals of Mathematical Statistics}, volume={27}, number={4}, pages={986--1005}, year={1956}}
@article{jordan1999introduction, title={An Introduction to Variational Methods for Graphical Models}, author={Jordan, Michael I. and Ghahramani, Zoubin and Jaakkola, Tommi S. and Saul, Lawrence K.}, journal={Machine Learning}, volume={37}, pages={183--233}, year={1999}}
```
