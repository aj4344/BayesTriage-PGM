# Theory

This file derives the methods used in the project and says where each one is coded and tested.

Every result starts with a plain statement of what it says. The derivation follows one step at a time, and most results end with a small example you can check by hand.

## How to check this document

| Result | Section | Code | Check |
| --- | --- | --- | --- |
| Exact posterior | [A1](#a1-the-model-and-exact-inference) | `exact.py`, `engine.py` | `test_variable_elimination_matches_brute_force`, `test_engine_matches_variable_elimination` |
| Evidence lower bound | [A2](#a2-the-evidence-lower-bound) | `variational.py` | `test_elbo_identity_and_monotone_ascent` |
| Mean-field updates and pruning | [A3](#a3-mean-field-updates) | `variational.py` | `test_elbo_identity_and_monotone_ascent`, `test_bound_ordering_and_pruning` |
| Structured approximation | [A4](#a4-a-structured-approximation) | `engine.py` | `test_bound_ordering_and_pruning` |
| Choosing the next question | [A5](#a5-choosing-the-next-question) | `engine.py`, `policies.py` | `test_eig_equals_expected_entropy_reduction` |
| Quantile lemma | [B1](#b1-the-quantile-lemma) | `conformal.py` | `test_rank_is_exact_not_floating_point` |
| Beta coverage law | [B2](#b2-coverage-for-one-calibration-set) | `conformal.py` | `test_coverage_given_calibration_is_beta`, `figures/fig6` |
| Mondrian validity and minimum size | [B3](#b3-one-guarantee-per-condition-mondrian) | `conformal.py` | `test_min_stratum_size_is_tight`, `figures/fig2` |
| Under-triage risk control | [B4](#b4-controlling-under-triage) | `conformal.py` | `test_under_triage_loss_monotone_and_bounded`, `test_crc_controls_expected_risk` |
| Covariate shift | [B5](#b5-when-the-patient-mix-changes) | `conformal.py` | `test_weighted_conformal_recovers_known_shift` |
| Effective sample size | [B6](#b6-why-the-effective-sample-size-matters) | `conformal.py` | `figures/fig4` |
| Smoothed estimates | [D1](#d1-why-the-smoothed-estimate-is-a-posterior-mean) | `realdata/learn.py` | `test_smoothed_probabilities_match_a_hand_computed_example` |
| Chow-Liu tree | [D2](#d2-why-the-chow-liu-tree-fits-the-training-data-best) | `realdata/learn.py` | `test_tree_is_the_best_of_all_spanning_trees`, `test_tree_has_the_highest_training_likelihood_on_complete_data` |
| Information gain in a learned network | [D3](#d3-information-gain-is-mutual-information-and-greedy-can-lose) | `realdata/ask.py` | `test_information_gain_is_the_expected_drop_in_entropy`, `test_fast_inference_agrees_with_variable_elimination` |
| Visits from one hospital | [D4](#d4-visits-from-one-hospital-are-not-independent) | `realdata/split.py` | `test_no_hospital_is_in_two_splits` |

The source files are in `src/bayestriage`, and the tests are in `tests`.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $`D`$ | The condition, one of 9 |
| $`R`$ | Risk factors, known from the intake form |
| $`Z_1,\dots,Z_5`$ | Hidden mechanisms (yes or no), such as infection or congestion |
| $`S_1,\dots,S_{24}`$ | Findings (yes or no) that can be asked about |
| $`s`$ | Everything known so far: intake facts and answers |
| $`X`$, $`Y`$ | In Part B: the whole interview, and the true condition |
| $`V`$ | The "nonconformity score". A larger value means the condition fits the interview worse |
| α | The error rate we are willing to accept, for example 0.1 |
| $`n`$ | Number of calibration patients |

![The network](../figures/fig0_network.png)

---

## Part A. Inference and questioning

### A1. The model and exact inference

Arrows in the network run from risk factors to the condition, from the condition to the mechanisms, and from both to the findings. The joint probability is the product of one table per node:

```math
p(r,d,z,s) = p(r)\; p(d \mid r)\; \prod_{k=1}^{5} p(z_k \mid d)\; \prod_{j=1}^{24} p(s_j \mid \text{parents of } S_j)
```

**Findings are "noisy-OR".** A finding is absent only if every possible cause fails to produce it, including a small background rate called the *leak*:

```math
P(S_j = 0 \mid d, z) = (1 - \text{leak}_j)\,(1 - \theta_{jd}) \prod_{k:\, z_k = 1} (1 - \theta_{jk})
```

Here θ is the chance that one cause, on its own, produces the finding.

*Example.* Fever has a leak of 0.03 and one cause, infection, with θ = 0.75. With infection present, the chance of fever is $`1 - 0.97 \times 0.25 = 0.7575`$.

**Variable elimination** gets the posterior by summing out the unknown variables one at a time, keeping each sum inside only the tables that mention that variable.

Two shortcuts are exact:

1. **Unasked findings can be deleted.** An unasked finding has nothing below it, and its probabilities add to 1, so it drops out of the sum.
2. **Only 288 cases need tracking.** Once the condition and the five mechanisms are fixed, the findings do not depend on each other. There are $`9 \times 2^5 = 288`$ such combinations, and each new answer just multiplies these 288 numbers.

### A2. The evidence lower bound

*In words:* any guess q at the posterior gives a number that can never exceed the log-probability of the evidence. The shortfall is exactly how far q is from the true posterior.

Write $`x`$ for the evidence and $`z`$ for all the unknowns. Let $`q(z)`$ be any distribution that puts weight only where the true posterior does.

**Step 1.** By the definition of conditional probability, this holds for every $`z`$:

```math
\log p(x) = \log p(x,z) - \log p(z \mid x)
```

**Step 2.** Add and subtract $`\log q(z)`$:

```math
\log p(x) = \big[\log p(x,z) - \log q(z)\big] + \big[\log q(z) - \log p(z \mid x)\big]
```

**Step 3.** Average both sides over $`q`$. The left side has no $`z`$, so it does not change:

```math
\log p(x) = \underbrace{\mathbb{E}_{q(z)}[\log p(x,z)] - \mathbb{E}_{q(z)}[\log q(z)]}_{\text{the ELBO, } \mathcal{L}(q)} \;+\; \mathrm{KL}\big(q(z) \,\Vert\, p(z \mid x)\big)
```

**Conclusion.** A KL divergence is never negative, so $`\mathcal{L}(q) \le \log p(x)`$, with equality only when $`q`$ is the true posterior. Making the ELBO larger is therefore the same as making the KL divergence smaller.

Because we can also compute $`\log p(x)`$ exactly, we can measure the shortfall rather than only bound it.

### A3. Mean-field updates

*In words:* assume the unknowns are independent under q. Then improve one of them at a time, and the ELBO can only go up.

Assume $`q(z) = \prod_i q_i(z_i)`$.

**Step 1.** Hold every factor fixed except $`q_i`$. Define the average log-probability seen by $`z_i`$:

```math
f_i(z_i) = \mathbb{E}_{\text{all other factors}}\big[\log p(x,z)\big]
```

**Step 2.** The ELBO, viewed as a function of $`q_i`$ alone, is:

```math
\mathcal{L} = \sum_{z_i} q_i(z_i)\, f_i(z_i) \;-\; \sum_{z_i} q_i(z_i) \log q_i(z_i) \;+\; \text{constant}
```

**Step 3.** Define $`q_i^{*}(z_i) = e^{f_i(z_i)} / \sum_{z'} e^{f_i(z')}`$. Substituting it gives:

```math
\mathcal{L} = -\,\mathrm{KL}\big(q_i \,\Vert\, q_i^{*}\big) + \text{constant}
```

**Conclusion.** The best choice is $`q_i = q_i^{*}`$. An update never lowers the ELBO, and the ELBO cannot pass $`\log p(x)`$, so the values converge.

Only the tables that mention $`z_i`$ affect $`f_i`$, which keeps each update cheap. The limit may be a local optimum, so the code tries several starting points and keeps the best.

**Unasked findings must be removed first.** Deleting them is harmless for exact inference, but leaving them inside q makes the bound worse.

To see why, let $`S`$ be an unasked finding kept in q, and let P be its parents. After choosing the best $`q(s)`$, it adds this to the ELBO:

```math
\log \sum_{s} \exp\big(\mathbb{E}_q[\log p(s \mid P)]\big) \;\le\; \log \sum_{s} \mathbb{E}_q\big[p(s \mid P)\big] \;=\; \log 1 = 0
```

The inequality is Jensen's. The term is zero only if the finding's probability does not vary under q; otherwise it lowers the bound for no benefit.

### A4. A structured approximation

*In words:* keep the link between the condition and each mechanism, and give up only the links between mechanisms.

Assume $`q(d,z) = q(d) \prod_k q(z_k \mid d)`$.

**Step 1.** For each condition $`d`$ on its own, solve a mean-field problem over the mechanisms. Call the best value $`\mathcal{L}_d`$.

**Step 2.** The full ELBO is then:

```math
\mathcal{L} = \sum_{d} q(d)\,\big[\mathcal{L}_d - \log q(d)\big]
```

**Step 3.** By the same argument as in A3, the best $`q(d)`$ is proportional to $`e^{\mathcal{L}_d}`$, which gives:

```math
q(d) = \frac{e^{\mathcal{L}_d}}{\sum_{d'} e^{\mathcal{L}_{d'}}}, \qquad \mathcal{L} = \log \sum_{d} e^{\mathcal{L}_d}
```

This family includes every mean-field q (set $`q(z_k \mid d) = q(z_k)`$), so its best possible bound is at least as good. The one thing still missing is the dependence between mechanisms, which comes from findings that have two or more mechanism causes.

### A5. Choosing the next question

*In words:* ask the question whose answer is expected to remove the most uncertainty about the condition.

The score of question $`j`$ is the **expected information gain**:

```math
\text{gain}(j) = H(D \mid s) \;-\; \sum_{a \in \{\text{yes},\,\text{no}\}} P(S_j = a \mid s)\; H(D \mid s, S_j = a)
```

The first term is today's uncertainty (entropy, in bits). The second is the uncertainty we expect to have after hearing the answer. The first term is the same for every question, so the best question is the one that leaves the least expected uncertainty. This quantity is also called the mutual information $`I(D; S_j \mid s)`$.

*Example.* Two conditions, A and B, are equally likely. A finding is present 90% of the time under A and 10% under B.

- Uncertainty now: 1 bit.
- Each answer has probability 0.5 and leaves odds of 90 to 10, an entropy of 0.469 bits.
- Gain: $`1 - 0.469 = 0.531`$ bits.

Three points matter when reading the results.

**Aiming at the triage level.** Let $`T`$ be the triage level, which is determined by $`D`$. A question cannot tell us more about $`T`$ than about $`D`$ (the data processing inequality). The two goals can still rank questions differently: telling reflux from muscle pain says a lot about $`D`$ and nothing about $`T`$.

**Greedy is not optimal.** The method looks one question ahead, so it misses pairs of questions that are useful only together. A known guarantee (within $`1 - 1/e`$ of the best fixed set) needs answers to be independent given $`D`$. The hidden mechanisms break that condition, so we do not claim the guarantee.

**Mean field needs care here.** Under $`q(d)\,q(z)`$, a finding caused only by mechanisms looks independent of $`D`$, so its gain reads as exactly zero. The mean-field policy therefore refits q for each possible answer.

---

## Part B. Conformal guarantees

*The idea:* use a set of past patients whose condition is known (the calibration set) to decide how long the list of candidate conditions must be.

Give every calibration patient a score $`V_i`$ for their true condition, and sort the scores from smallest to largest. With error rate α, take the score in position

```math
k = \lceil (n+1)(1-\alpha) \rceil
```

and call it the threshold $`\hat{q}`$. (If $`k > n`$, the threshold is infinite.) For a new patient, the **prediction set** contains every condition whose score is at most $`\hat{q}`$.

All of Part B before B5 assumes that calibration and new patients are **exchangeable**: shuffling them would not change their joint distribution. Patients drawn independently from one population satisfy this.

Adaptive questioning does not break it. The questioning rule is fixed in advance and uses only the patient's own answers, never the calibration data.

### B1. The quantile lemma

> **Lemma 1.** A new patient's score is at most $`\hat{q}`$ with probability at least $`1-\alpha`$. If ties have probability zero, this probability is also below $`1-\alpha+\frac{1}{n+1}`$.

*Proof sketch.* If $`k > n`$ the set contains everything, so assume $`k \le n`$. Call the new score $`V_{n+1}`$.

1. Compare $`V_{n+1}`$ with the $`k`$-th smallest of the $`n`$ calibration scores, or with the $`k`$-th smallest of all $`n+1`$ scores. The answer is the same: either way, $`V_{n+1}`$ is larger only if at least $`k`$ calibration scores lie strictly below it.
2. Among all $`n+1`$ scores, exchangeability means each one is equally likely to be the new patient's.
3. At least $`k`$ of the $`n+1`$ scores are no larger than the $`k`$-th smallest. So the chance that the new one is among them is at least $`k/(n+1)`$.
4. By the choice of $`k`$, we have $`k/(n+1) \ge 1-\alpha`$. Without ties the count is exactly $`k`$, and $`k < (n+1)(1-\alpha)+1`$ gives the upper bound. ∎

*Example.* With $`n = 9`$ and α = 0.1, we get $`k = 9`$. The threshold is the largest calibration score, and a new score falls at or below it 9 times out of 10.

### B2. Coverage for one calibration set

Lemma 1 is an average over calibration sets. In practice you have one, and you want to know how far its coverage can be from the average.

> **Proposition 2.** Suppose scores are independent draws with a continuous distribution and $`k \le n`$. Then the coverage obtained from one calibration set follows a $`\text{Beta}(k,\; n+1-k)`$ distribution.

*Proof.*

1. Let $`F`$ be the distribution function of a score. Once the calibration set is fixed, the coverage is $`F(\hat{q})`$.
2. The values $`U_i = F(V_i)`$ are independent and uniform on $`[0,1]`$, because $`F`$ is continuous.
3. $`F`$ preserves order, so $`F(\hat{q})`$ is the $`k`$-th smallest of the $`U_i`$.
4. The $`k`$-th smallest of $`n`$ uniform numbers has a $`\text{Beta}(k, n+1-k)`$ distribution:

```math
\text{density}(u) = \frac{n!}{(k-1)!\,(n-k)!}\; u^{k-1}\,(1-u)^{n-k} \qquad \blacksquare
```

The mean is $`k/(n+1)`$. The variance is

```math
\frac{k\,(n+1-k)}{(n+1)^2\,(n+2)} \;\approx\; \frac{\alpha(1-\alpha)}{n}
```

The distribution does not depend on the model at all, so it is the same for a good model and a bad one.

*Example.* With $`n = 200`$ and α = 0.1: $`k = 181`$, so coverage follows Beta(181, 20). Its mean is 0.9005 and its standard deviation is 0.0211. `figures/fig6_beta_coverage_law.png` compares this curve with 1,000 simulated calibration sets.

**Handling ties.** A Bayesian network can only produce finitely many probabilities, so scores repeat. The code adds uniform noise of size $`10^{-6}`$ to each score. The noisy score is still a valid score and is continuous, so the proposition applies to it exactly.

### B3. One guarantee per condition (Mondrian)

A single threshold can give 90% coverage overall while failing badly on a rare condition. The fix is one threshold per condition.

For condition $`y`$, let $`n_y`$ be the number of calibration patients who have it, and $`\alpha_y`$ its allowed error rate. Its threshold $`\hat{q}_y`$ is the score in position $`\lceil (n_y+1)(1-\alpha_y) \rceil`$ among those patients, or infinity if there are not that many. Condition $`y`$ is in the set when the new patient's score for it is at most $`\hat{q}_y`$.

> **Theorem 3.** For every condition that can occur, patients who truly have it find it in their set with probability at least $`1-\alpha_y`$. This holds for any sample size.

*Proof.*

1. Fix the true condition of every patient, calibration and new, and suppose the new patient has $`y`$.
2. Look only at the patients with condition $`y`$: the $`n_y`$ calibration ones and the new one. Shuffling them changes no labels, so their scores are still exchangeable.
3. Apply Lemma 1 to these $`n_y+1`$ scores. The new score is at most $`\hat{q}_y`$ with probability at least $`1-\alpha_y`$.
4. That is the same as saying $`y`$ is in the set. Averaging over the other patients' conditions keeps the bound. ∎

> **Corollary 4 (smallest useful group).** The threshold is finite exactly when $`n_y \ge \lceil 1/\alpha_y \rceil - 1`$.

*Proof.* The threshold is finite when the position fits inside the group. Because $`n_y`$ is a whole number, the rounding can be dropped:

```math
\lceil (n_y+1)(1-\alpha_y) \rceil \le n_y
\iff (n_y+1)(1-\alpha_y) \le n_y
\iff 1 \le \alpha_y\,(n_y+1)
\iff n_y \ge \frac{1}{\alpha_y} - 1 \qquad \blacksquare
```

Since $`n_y`$ is a whole number, the last condition is the same as $`n_y \ge \lceil 1/\alpha_y \rceil - 1`$.

*Example.* α = 0.1 needs at least 9 patients with that condition, and α = 0.05 needs 19. With fewer, the guarantee still holds, but only because that condition is put into *every* set.

The code computes the position with exact fractions, because floating-point rounding can shift it by one.

### B4. Controlling under-triage

*In words:* limit how often, and how badly, patients are sent to a lower level of care than they need.

Each condition has an urgency $`u`$: 0 routine, 1 urgent, 2 emergent. A setting λ between 0 and 1 controls caution:

1. Keep every condition with probability at least $`1-\lambda`$, plus the most probable one.
2. Triage at the highest urgency among the kept conditions. Call this level $`a_\lambda`$.

The loss is how many levels too low we went, scaled to lie between 0 and 1:

```math
L(\lambda) = \frac{\max\big(u(\text{true condition}) - a_\lambda,\; 0\big)}{2}
```

> **Proposition 5.** For every patient, $`L(\lambda)`$ never increases as λ grows, lies between 0 and 1, is right-continuous, and equals 0 at λ = 1.

*Proof.*

- **Never increases.** A larger λ lowers the bar, so the kept list can only grow. The highest urgency in a longer list cannot be lower, so the shortfall cannot be larger.
- **Between 0 and 1.** Urgency runs from 0 to 2, and the shortfall is divided by 2.
- **Right-continuous.** A condition joins the list exactly at $`\lambda = 1 - \text{its probability}`$ and stays for all larger λ.
- **Zero at λ = 1.** The bar is 0, so every condition is kept and the level is 2. ∎

> **Theorem 6** (Angelopoulos et al., 2024). Choose the smallest λ for which the corrected calibration risk is at most α:
> ```math
> \frac{n}{n+1}\,\hat{R}(\lambda) + \frac{1}{n+1} \;\le\; \alpha
> ```
> Here $`\hat{R}(\lambda)`$ is the average loss on the calibration set. Then a new patient's expected loss is at most α, provided $`\alpha \ge \frac{1}{n+1}`$.

*Proof.* Call the chosen value $`\hat{\lambda}`$.

1. Imagine we could also see the new patient's loss, and picked the smallest λ whose average over all $`n+1`$ patients is at most α. Call it $`\lambda'`$.
2. The new loss is at most 1. So the average over $`n+1`$ patients is never above the corrected risk, and therefore $`\lambda' \le \hat{\lambda}`$.
3. The loss never increases with λ, so the new patient's loss at $`\hat{\lambda}`$ is no larger than at $`\lambda'`$.
4. $`\lambda'`$ treats all $`n+1`$ patients alike. By exchangeability the new patient is a typical one of them, so their expected loss equals the expected average at $`\lambda'`$, which is at most α. (Right-continuity ensures the average at $`\lambda'`$ itself is at most α.) ∎

*Example.* With $`n = 1000`$ and α = 0.02, the average calibration loss may be at most $`(0.02 \times 1001 - 1)/1000 = 0.01902`$. The README shows the measured test loss at this setting, next to the share of emergent patients still rated too low. That share is much larger than α, because the loss is averaged over all patients and most are not emergent.

Two warnings:

- The result needs a loss that never increases with λ. **Over**-triage *increases* with λ, so this method cannot control it, nor a weighted sum of the two losses.
- The code searches a fixed list of λ values that includes 1. The proof works the same way on such a list.
- When simply acting on the most probable condition already meets α, the method changes nothing and the risk ends up below α. This is what happens in most calibration draws at α = 0.1.

### B5. When the patient mix changes

Suppose a new hospital sees a different mix of patients, but a patient with a given interview has the same chance of each condition as before. This is called **covariate shift**.

Calibration interviews follow $`P(x)`$ and new ones follow $`\tilde{P}(x)`$. Each interview gets a weight saying how much more common it is at the new site:

```math
w(x) = \frac{\tilde{P}(x)}{P(x)}
```

This needs every kind of new patient to be possible in the calibration population.

> **Lemma 7** (weighted exchangeability; Tibshirani et al., 2019). Suppose we are told the $`n+1`$ patients and their scores, but not which one is new. Then the chance that patient $`i`$ is the new one is
> ```math
> p_i = \frac{w(x_i)}{\sum_{j=1}^{n+1} w(x_j)}
> ```

*Proof.* Only the new patient comes from the shifted population, so the probability of any particular ordering is proportional to the weight of whoever is last. Patient $`i`$ is last in $`n!`$ orderings, so their total is proportional to $`n!\, w(x_i)`$. Divide by the sum over all patients. ∎

**The method.** Place weight $`p_i`$ on each calibration score and the new patient's weight on +∞. Take the threshold to be the smallest score at which the running total of weight reaches $`1-\alpha`$. The same argument as Lemma 1 then gives coverage of at least $`1-\alpha`$ at the new site. With all weights equal, this is the ordinary method.

**In this project** only age and immobilisation shift. Everything that happens after the intake form follows the same rules at both sites. So the weight depends only on those two facts, even though the interview is adaptive.

When the true weights are unknown, the code estimates them with a logistic regression that tells the two sites apart. Only relative sizes matter, since the weights are divided by their total.

### B6. Why the effective sample size matters

*In words:* weighting makes some calibration patients count for much more than others, so the threshold behaves as if there were fewer of them.

Kish's **effective sample size** measures how many:

```math
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2}
```

It equals $`n`$ when all weights are equal and is smaller otherwise.

This section is a large-sample approximation, not an exact result. Let $`q`$ be the true threshold at the new site, and let $`B`$ be 1 if a calibration score is at most $`q`$ and 0 if not. Scale the weights to average 1, and assume the new patient's own weight is tiny compared with the total.

**Step 1.** The error in coverage is, to first order, the error in the weighted fraction of scores below $`q`$.

**Step 2.** The variance of that weighted fraction is approximately

```math
\mathrm{Var}(\text{coverage}) \;\approx\; \frac{\mathbb{E}\big[w^2\,(B - (1-\alpha))^2\big]}{n}
```

**Step 3.** If the weights are unrelated to whether a score falls below $`q`$, the two parts separate:

```math
\mathrm{Var}(\text{coverage}) \;\approx\; \frac{\mathbb{E}[w^2]}{n}\;\alpha(1-\alpha) \;\approx\; \frac{\alpha(1-\alpha)}{n_{\text{eff}}}
```

This is the variance from B2 with $`n`$ replaced by $`n_{\text{eff}}`$.

If the weights *are* related to the errors, the constant can differ. For α ≤ 0.5 the variance is still at most about $`(1-\alpha)^2 / n_{\text{eff}}`$. `figures/fig4` plots the observed spread against the prediction.

*Example.* With α = 0.1 and $`n_{\text{eff}} = 160`$, the predicted standard deviation is $`\sqrt{0.09/160} = 0.024`$.

---

## Part C. Limitations and failure modes

**C1. The link between interview and condition can change.** This is *concept drift*. Neither Lemma 1 nor Lemma 7 applies, and reweighting cannot repair it. The loss in coverage is no larger than the total variation distance between the old and new distributions, but it cannot be detected without new labelled patients. Our drift experiments use random changes, so they show typical losses, not the worst case.

**C2. New kinds of patients.** Weighting needs calibration patients of every kind seen at the new site. Suppose a share δ of new patients has none. There are two options:

- Give them infinite weight. They receive every condition. Coverage is valid, at least $`(1-\delta)(1-\alpha)+\delta`$, but the answer is useless for them.
- Cap or extrapolate the weight. The sets look informative, but nothing guarantees them for this group, and the calibration data cannot show whether they are right.

A falling effective sample size is the early warning. Estimated weights add error that the guarantee does not cover.

**C3. Rare conditions make Mondrian sets cautious.** Below the minimum size in Corollary 4, the condition appears in every set. Just above it, the guarantee is meaningful but unstable: with 9 patients and α = 0.1, coverage follows Beta(9, 1), with a standard deviation of about 0.09. Merging rare conditions helps, but the guarantee then applies only to the merged group.

**C4. Guarantees are averages.** Lemma 1 and Theorem 6 average over patients and calibration sets. Theorem 3 holds per condition, not per patient. None of them says how reliable the answer is for one particular person. If you need a high-probability statement about *one* calibration set, use the Beta law in B2 and choose a larger $`k`$.

**C5. Information gain follows the model, including its mistakes.** A rare condition adds little entropy, so questions about it come late, however dangerous it is. Low entropy means the model is confident, not that it is right.

**C6. Mean field is overconfident.** Minimising the KL divergence from q to the posterior penalises q for putting weight where the posterior has little. So q tends to settle on one explanation when the truth leaves the condition and the mechanisms tangled together.

**C7. The two studies have different limits.** In the simulated study the probabilities were written by hand and each patient has exactly one condition; answers are truthful except in the wrong-answer experiment. In the study on real visits the label is a nurse's decision, not the true urgency, and an answer exists only if staff recorded it. We treat unrecorded values as missing at random, which may not hold.

---

## Part D. Learning from real visits

Parts A to C use a network written by hand. The study on real visits learns its network from records instead. This part covers the learning, the choice of the next item, and why visits from one hospital need care. Here $`Y`$ is the triage level a nurse assigned (routine, urgent or emergent), and $`X_1, X_2, \dots`$ are the inputs, such as age band and pulse band.

### D1. Why the smoothed estimate is a posterior mean

*In words:* adding $`a`$ to every count is the same as starting with a mild belief that all values are equally likely, then averaging over what the data leave open.

Take one row of one table: an input with $`m`$ values and unknown probabilities $`p_1, \dots, p_m`$. Suppose value $`v`$ was seen $`n_v`$ times, $`n`$ times in total.

**Step 1.** The prior belief is a Dirichlet distribution with the same strength $`a`$ for every value:

```math
\text{prior}(p) \;\propto\; \prod_{v=1}^{m} p_v^{\,a-1}
```

**Step 2.** The probability of the data is $`\prod_v p_v^{\,n_v}`$. Multiply the two:

```math
\text{posterior}(p) \;\propto\; \prod_{v=1}^{m} p_v^{\,n_v + a - 1}
```

This is again a Dirichlet distribution, now with strengths $`b_v = n_v + a`$. Their sum is $`n + ma`$.

**Step 3.** The mean of a Dirichlet distribution follows from its normalising constant, $`\prod_v \Gamma(b_v) \,/\, \Gamma(\sum_v b_v)`$. Multiplying the density by $`p_v`$ raises $`b_v`$ by 1, and $`\Gamma(b+1) = b\,\Gamma(b)`$, so everything cancels except:

```math
\mathbb{E}[p_v \mid \text{data}] = \frac{b_v}{\sum_u b_u} = \frac{n_v + a}{n + ma} \qquad \blacksquare
```

*Example.* An input with two values was seen 2 times and 1 time, and $`a = 1`$. The estimates are $`3/5`$ and $`2/5`$, instead of the raw $`2/3`$ and $`1/3`$. With no data at all they would be $`1/2`$ each. No probability is ever zero, so one unusual reading cannot rule out a level.

### D2. Why the Chow-Liu tree fits the training data best

*In words:* naive Bayes assumes the inputs are unrelated once the level is known. The tree lets each input also depend on one other input. The best tree is the one that joins the pairs with the most left to say about each other.

Let input $`i`$ have tree parent $`\pi(i)`$. For now, assume every record is complete and the tables are the plain training frequencies.

**Step 1.** The average training log-likelihood per record is:

```math
\frac{1}{n}\log \text{likelihood} = -H(Y) - \sum_{i} H\big(X_i \mid X_{\pi(i)},\, Y\big)
```

This is because the average of $`\log(\text{frequency})`$, taken over the same records, is minus an entropy.

**Step 2.** By the definition of conditional mutual information:

```math
H\big(X_i \mid X_{\pi(i)},\, Y\big) = H(X_i \mid Y) - I\big(X_i; X_{\pi(i)} \mid Y\big)
```

**Step 3.** Put the second line into the first. The terms $`H(Y)`$ and $`H(X_i \mid Y)`$ are the same for every tree, so:

```math
\frac{1}{n}\log \text{likelihood} = \text{constant} + \sum_{\text{edges } (i,\, \pi(i))} I\big(X_i; X_{\pi(i)} \mid Y\big)
```

**Conclusion.** The best tree is the spanning tree with the largest total weight, where the weight of a pair is its conditional mutual information. Prim's algorithm finds it. The weight is the same in both directions, so the choice of root does not matter. ∎

*Example.* Three inputs have weights A-B 0.30, B-C 0.20 and A-C 0.10. The possible trees have totals 0.50 (A-B, B-C), 0.40 (A-B, A-C) and 0.30 (B-C, A-C). The first wins, and it improves on naive Bayes by 0.50 nats per record.

Two warnings:

- Our records have gaps, and our tables are smoothed. Each weight uses the records in which both inputs were recorded, so the result above holds only approximately here.
- Fitting the training inputs best is not the same as predicting the level best. The tree can lose to naive Bayes on new hospitals, which is why both are reported.

### D3. Information gain is mutual information, and greedy can lose

*In words:* the expected drop in uncertainty from [A5](#a5-choosing-the-next-question) can be computed from one small table, and it treats the question and the level symmetrically.

Everything below is given what is already known. Write $`p(y, x)`$ for the joint probability of level $`y`$ and answer $`x`$.

**Step 1.** The expected uncertainty after the answer is:

```math
\sum_x p(x)\, H(Y \mid X = x) = -\sum_{x,\,y} p(y, x) \log_2 \frac{p(y, x)}{p(x)}
```

**Step 2.** Subtract it from $`H(Y) = -\sum_{x,\,y} p(y,x) \log_2 p(y)`$:

```math
\text{gain} = \sum_{x,\,y} p(y, x) \log_2 \frac{p(y, x)}{p(y)\,p(x)} = I(Y; X)
```

**Step 3.** Splitting the logarithm gives the form used in the code: $`H(Y) + H(X) - H(Y, X)`$. ∎

*Example.* Two levels and a yes/no answer have joint probabilities 0.4, 0.1, 0.1 and 0.4. Then $`H(Y) = H(X) = 1`$ bit and $`H(Y,X) = 1.722`$ bits, so the gain is 0.278 bits. Directly: after either answer the odds are 80 to 20, an entropy of 0.722 bits, and $`1 - 0.722 = 0.278`$.

**Greedy need not be best over several questions.** Suppose A and B are two fair coins, and a visit is emergent exactly when they differ. A third question, C, agrees with the true level 75% of the time.

| Asked | Information about the level |
| --- | --- |
| A alone, or B alone | 0 bits |
| C alone | 0.189 bits |
| C, then A or B (the greedy choice) | 0.189 bits |
| A and B | 1 bit |

Greedy starts with C because A and B look useless on their own, and after two questions it has 0.189 bits instead of 1. A fixed order built one item at a time has the same weakness. So the comparison in the real study is between two greedy methods. It says nothing about the best possible plan.

### D4. Visits from one hospital are not independent

*In words:* conformal prediction assumes that calibration and new patients could be shuffled without anyone noticing. Patients from different hospitals cannot.

Hospitals differ in whom they see, in what they write down, and in how their nurses use the triage scale. Two visits to one hospital are therefore more alike than two visits to different hospitals. This has two effects.

**The guarantee of Lemma 1 no longer strictly applies.** Suppose the new patient comes from a hospital that is not in the calibration set. Swapping that patient with a calibration patient changes the joint distribution, because the calibration patient has colleagues from the same hospital and the new one has none. What can be shuffled is whole hospitals. With many hospitals, average coverage should still be near the target, but there is no finite-sample promise.

**Coverage varies more than the Beta law says.** Suppose each hospital contributes $`m`$ visits, and let ρ be the correlation between two visits of one hospital in whether their set contains the true level. The variance of an average over all visits is then larger than for independent visits by the factor

```math
1 + (m - 1)\,\rho
```

To see this, write the variance of a sum of $`m`$ visits as $`m`$ variances plus $`m(m-1)`$ covariances. Each covariance is ρ times the variance, so the total is $`m\,\big(1 + (m-1)\rho\big)`$ times one variance, against $`m`$ if they were independent. ∎

*Example.* With 55 visits per hospital and ρ = 0.02, the factor is $`1 + 54 \times 0.02 = 2.08`$. The spread of coverage is $`\sqrt{2.08} = 1.44`$ times as wide, although a correlation of 0.02 looks negligible.

Splitting by visit hides both effects, because every test patient then has colleagues in the training and calibration sets. We run both kinds of split to show the difference.

---

## References

- Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML.*
- Sadinle, M., Lei, J., and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. *JASA*, 114(525).
- Tibshirani, R. J., Foygel Barber, R., Candès, E. J., and Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS.*
- Romano, Y., Sesia, M., and Candès, E. J. (2020). Classification with valid and adaptive coverage. *NeurIPS.*
- Angelopoulos, A. N., Bates, S., Malik, J., and Jordan, M. I. (2021). Uncertainty sets for image classifiers using conformal prediction. *ICLR.*
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., and Schuster, T. (2024). Conformal risk control. *ICLR.*
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *Ann. Math. Statist.*, 27(4).
- Chow, C. K., and Liu, C. N. (1968). Approximating discrete probability distributions with dependence trees. *IEEE Trans. Information Theory*, 14(3).
- Friedman, N., Geiger, D., and Goldszmidt, M. (1997). Bayesian network classifiers. *Machine Learning*, 29.
- Jordan, M. I., Ghahramani, Z., Jaakkola, T. S., and Saul, L. K. (1999). An introduction to variational methods for graphical models. *Machine Learning*, 37.
