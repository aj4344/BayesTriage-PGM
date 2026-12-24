# BayesTriage-PGM

Exact and variational inference with information-theoretic active questioning, and conformal risk control for triage.

> **Research code on synthetic patients.** The network's probabilities were written by hand to be clinically plausible. They were not estimated from data, and nothing here may be used for care.

## 1. Problem

A triage interviewer must decide how urgently a patient needs care after only a few questions, so each question should be the one expected to resolve the most diagnostic uncertainty. This project casts the interview as inference in a Bayesian network over risk factors, conditions, latent mechanisms and findings, and picks each question by expected information gain. Because a posterior from a wrong model is not calibrated, a conformal layer then turns it into prediction sets and triage decisions with finite-sample guarantees that do not depend on the network being right.

## 2. Algorithms and guarantees

Here α is the error rate we accept (0.1 means a 90% target).

| Method | What it does | What is guaranteed |
| --- | --- | --- |
| Variable elimination | Computes the posterior exactly | Exact, if the model is right |
| Mean-field inference | Approximates the posterior, treating the unknowns as independent | A lower bound on the evidence that never gets worse as it runs; may stop at a local optimum |
| Structured inference | Also keeps the link between the condition and each mechanism | Its best possible bound is at least as good as mean field's |
| Expected information gain | Asks the question expected to remove the most uncertainty | Best single next question under the model; not necessarily best over several |
| Split conformal (LAC, APS, RAPS) | Returns a set of candidate conditions | The true condition is in the set at least 1 − α of the time |
| Mondrian conformal | Uses a separate threshold for each condition | The same target holds for each condition; useful only with enough patients of that condition (9 when α is 0.1) |
| Weighted conformal | Reweights calibration patients to match a new population | The target holds under a changed patient mix, if the weights are exact; approximate if estimated |
| Conformal risk control | Raises the triage level when in doubt | Average under-triage loss is at most α |

The conformal guarantees assume that calibration and new patients come from the same population (or, for the weighted method, differ only in patient mix). The derivations are in [THEORY.md](THEORY.md), and the write-up is [report/report.pdf](report/report.pdf).

## 3. Results

<!-- BEGIN results -->
Interview policies (10 seeds × 1,000 simulated patients, mean ± std over seeds):

| Question policy | Entropy after 5 q. (bits) | Triage acc., 3 q. | Triage acc., 5 q. | Triage acc., 7 q. | Acc., 5 q., misspecified |
| --- | :-: | :-: | :-: | :-: | :-: |
| EIG, diagnosis | 1.64 ± 0.04 | 0.678 ± 0.015 | 0.758 ± 0.008 | 0.792 ± 0.010 | 0.736 ± 0.026 |
| EIG, triage level | 1.79 ± 0.04 | 0.731 ± 0.008 | 0.784 ± 0.009 | 0.813 ± 0.011 | 0.750 ± 0.020 |
| Static EIG script | 1.71 ± 0.04 | 0.674 ± 0.019 | 0.742 ± 0.010 | 0.770 ± 0.014 | 0.721 ± 0.025 |
| Max. answer entropy | 1.83 ± 0.03 | 0.670 ± 0.013 | 0.720 ± 0.012 | 0.758 ± 0.010 | 0.711 ± 0.018 |
| Red-flag checklist | 2.22 ± 0.01 | 0.585 ± 0.016 | 0.683 ± 0.013 | 0.742 ± 0.010 | 0.680 ± 0.024 |
| Random | 2.16 ± 0.02 | 0.613 ± 0.008 | 0.662 ± 0.010 | 0.698 ± 0.007 | 0.661 ± 0.022 |
| LLM interviewer | not run | not run | not run | not run | not run |
| All 24 findings (ceiling) | 0.93 ± 0.02 | – | 0.874 ± 0.011 | – | 0.854 ± 0.013 |

Prediction sets after 5 EIG questions, target coverage 0.90 (200 calibration draws of n = 1,000, mean ± std over draws, misspecified model):

| Method | Marginal coverage | Aortic dissection coverage | Mean set size (of 9) |
| --- | :-: | :-: | :-: |
| Posterior credible set | 0.918 ± 0.011 | 0.27 ± 0.09 | 4.17 ± 0.15 |
| Split, LAC score | 0.900 ± 0.010 | 0.28 ± 0.15 | 3.72 ± 0.32 |
| Split, APS score | 0.901 ± 0.010 | 0.27 ± 0.08 | 4.11 ± 0.33 |
| Split, RAPS score | 0.900 ± 0.010 | 0.20 ± 0.08 | 4.06 ± 0.33 |
| Mondrian, LAC score | 0.904 ± 0.010 | 0.93 ± 0.07 | 4.50 ± 0.35 |
| Mondrian, tiered levels | 0.864 ± 0.011 | 1.00 ± 0.02 | 4.67 ± 0.32 |

Inference, risk control and shift:

| Quantity | Value |
| --- | :-: |
| Error of mean field: KL divergence from the exact posterior, 5 questions (bits) | 0.155 ± 0.005 |
| Error of the structured version, same measure (bits) | 0.00006 ± 0.00001 |
| Under-triage loss, most probable condition | 0.082 ± 0.012 |
| Under-triage loss, risk control at α = 0.02 | 0.019 ± 0.004 |
| Emergent patients under-triaged, most probable condition | 0.519 ± 0.048 |
| Emergent patients under-triaged, risk control at α = 0.02 | 0.158 ± 0.031 |
| Over-triage loss, risk control at α = 0.02 | 0.265 ± 0.028 |
| Coverage under full covariate shift, unweighted | 0.892 ± 0.019 |
| Coverage under full covariate shift, weighted (estimated ratio) | 0.905 ± 0.023 |
<!-- END results -->

EIG on the diagnosis lowers entropy fastest, as it is built to. For the triage decision itself, information about the *triage level* does better at every budget. The LLM interviewer is implemented in [`llm.py`](src/bayestriage/llm.py); where it says "not run", no transcripts were collected and no number is implied.

## 4. Figures

**Per-class coverage.** A pooled quantile meets its marginal target while missing rare, dangerous conditions. Per-class quantiles fix that. Bars are ±1 std.

![Class-conditional coverage of split and Mondrian conformal prediction](figures/fig2_class_conditional_coverage.png)

**Covariate shift.** Left: coverage as the target population becomes older and more often immobilised (band: ±1 std, unweighted). Right: the price of reweighting is a smaller effective sample size and a wider spread.

![Coverage under covariate shift, with and without weighting](figures/fig4_covariate_shift_recovery.png)

The other figures are in [`figures/`](figures).

## 5. Reproduce

```bash
pip install -e .
pytest
python experiments/run_all.py
```

`run_all.py` rewrites `results/`, `figures/`, `report/generated/` and the tables in this file; it takes 1.5 to 2.5 minutes on 4 cores. Then, to rebuild the PDF, run `pdflatex report.tex` twice inside `report/`.

The LLM baseline is optional and makes paid API calls (8 requests for each of 60 patients, on Claude Opus 5.6):

```bash
pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python experiments/run_all.py --llm
```

Transcripts are saved to `results/llm_transcripts.jsonl`, and later runs replay them without any call.

## 6. Limitations

<!-- BEGIN limits -->
| Failure mode | Measured effect (target 0.90) |
| --- | :-: |
| Concept drift: the link between interview and condition changes after calibration (drift strength 0.5 / 1.0 / 2.0) | coverage 0.880 ± 0.022 / 0.822 ± 0.051 / 0.672 ± 0.119 |
| No support: nobody aged 65+ in calibration, 75% of the target is | honest infinite weights give coverage 0.975 ± 0.004 with 7.73 ± 0.11 of 9 labels |
| Small strata: n = 200, on average 2.5 dissections | dissection is in every set; mean size 5.47 ± 0.50, against 4.34 ± 0.30 at n = 2000 |
| Pooled quantile hides rare classes | dissection coverage 0.28 ± 0.15 after 5 EIG questions, 0.03 ± 0.03 after 3 |
<!-- END limits -->

- **Synthetic data.** Patients are sampled from the network or from a randomly perturbed copy of it. Performance on real patients is unknown.
- **One condition at a time.** The condition is a single variable, so comorbid causes cannot be represented.
- **Noise-free answers.** Patients answer every question truthfully and without ambiguity.
- **EIG neglects rare dangers.** Early on, a rare condition carries little entropy, so EIG rarely asks about it. The fixed red-flag checklist covers dissection better at 3 questions.
- **Guarantees are averages.** Coverage and risk hold over calibration and test draws, not for an individual patient.

## References

```bibtex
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
