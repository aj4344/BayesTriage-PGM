# Theory

Derivations for the algorithms in `src/bayestriage`. Part A covers the graphical model, the ELBO and question selection. Part B covers the conformal layer. Part C lists limitations and failure modes.

**Notation.** $R$: risk factors, seen at intake. $D\in\lbrace 1,\dots,K\rbrace $: condition, $K=9$. $Z=(Z_1,\dots,Z_5)$: binary latent mechanisms. $S_j$: binary findings. $S_{\text{obs}}$: intake facts and answers so far. $H$: Shannon entropy. For conformal prediction, $X=(R,\text{transcript})$, $Y=D$, and $V=s(X,Y)$ is a score that is larger when $Y$ conforms less.

![The network](figures/fig0_network.png)

---

## Part A. Inference and questioning

### A1. Model and exact inference

The network factorises as

$$p(r,d,z,s)=p(r)\thinspace p(d\mid r)\prod_{k}p(z_k\mid d)\prod_j p\big(s_j\mid \mathrm{pa}(s_j)\big),\qquad \mathrm{pa}(S_j)\subseteq\lbrace D,Z_1,\dots,Z_5\rbrace .$$

Each finding is a noisy-OR of its causes with leak $\ell_j$: $\thickspace p(s_j=0\mid d,z)=(1-\ell_j)(1-\theta_{jd})\prod_{k}(1-\theta_{jk})^{z_k}$.

*Variable elimination* computes $p(d,s_{\text{obs}})=\sum_{z}\sum_{s_{\text{unobs}}}p(\cdot)$ by pushing each sum inside the factors that do not mention its variable. An unobserved node with no observed or queried descendant is **barren**: $\sum_{s_j}p(s_j\mid\mathrm{pa}(s_j))=1$, so it can be deleted.

Given $R$, all findings are independent given $(D,Z)$. The posterior on this clique is a table of $9\cdot2^5=288$ cells, and each answer multiplies it by one likelihood column. `engine.py` uses this form, and the tests check it against `exact.py`.

### A2. The evidence lower bound

Let $z$ stand for all unobserved variables and $x$ for the evidence. For any $q$ with $q\ll p(\cdot\mid x)$,

$$\log p(x)=\mathbb E_q\left[\log\frac{p(x,z)}{q(z)}\right]+\mathbb E_q\left[\log\frac{q(z)}{p(z\mid x)}\right]
=\underbrace{\mathbb E_{q(z)}[\log p(x,z)]-\mathbb E_{q(z)}[\log q(z)]}_{\mathcal L(q)}+\mathrm{KL}\big(q\thinspace \Vert \thinspace p(\cdot\mid x)\big).$$

The first equality uses $p(x)=p(x,z)/p(z\mid x)$, which holds for every $z$. Since $\mathrm{KL}\ge0$, $\mathcal L(q)\le\log p(x)$, with equality iff $q=p(\cdot\mid x)$. Maximising $\mathcal L$ is therefore the same as minimising the KL divergence, and because we have exact inference the gap $\log p(x)-\mathcal L(q)$ is measured, not just bounded.

### A3. Mean-field coordinate ascent

Take $q(z)=\prod_i q_i(z_i)$. Fix every factor except $q_i$ and collect terms:

$$\mathcal L(q)=\sum_{z_i}q_i(z_i)\thinspace \underbrace{\mathbb E_{q_{-i}}[\log p(x,z)]}_{f_i(z_i)}-\sum_{z_i}q_i(z_i)\log q_i(z_i)+\text{const}
=-\mathrm{KL}\big(q_i\thinspace \Vert \thinspace q_i^\star\big)+\text{const},\qquad q_i^\star(z_i)\propto e^{f_i(z_i)}.$$

So the unique maximiser in this coordinate is $q_i^\star$, and each update cannot decrease $\mathcal L$. As $\mathcal L\le\log p(x)$, the sequence converges in value. In a Bayesian network only the factors in the Markov blanket of $z_i$ matter:

$$f_i(z_i)=\sum_{v:\thickspace z_i\in\lbrace v\rbrace \cup\mathrm{pa}(v)}\mathbb E_{q_{-i}}\big[\log p(v\mid\mathrm{pa}(v))\big]+\text{const}.$$

$\mathcal L$ is concave in each $q_i$ but not jointly, so the limit may be a local optimum. We use several starts and keep the best.

**Barren nodes must be removed first.** Suppose $S$ is an unobserved leaf that is kept in $q$. For fixed $q$ on the rest, the best $q(s)\propto\exp\mathbb E_q[\log p(s\mid\mathrm{pa}(S))]$ contributes

$$\log\sum_s\exp\mathbb E_q[\log p(s\mid\mathrm{pa}(S))]\thickspace \le\thickspace \log\sum_s\mathbb E_q[p(s\mid\mathrm{pa}(S))]=0$$

to the ELBO by Jensen's inequality, and strictly less than 0 unless $p(s\mid\mathrm{pa}(S))$ is $q$-almost surely constant. Pruning is exact for the model and can only tighten the bound.

### A4. A structured family

Let $q(d,z)=q(d)\prod_kq(z_k\mid d)$. Then $\mathcal L(q)=\sum_dq(d)\big[\mathcal L_d-\log q(d)\big]$ with

$$\mathcal L_d=\mathbb E_{q(z\mid d)}[\log p(x,d,z)]-\sum_k\mathbb E_{q(z_k\mid d)}[\log q(z_k\mid d)].$$

Each $\mathcal L_d$ is a separate mean-field problem over $z$, and the outer maximum is $q(d)=e^{\mathcal L_d}/\sum_{d'}e^{\mathcal L_{d'}}$, which gives $\mathcal L=\log\sum_de^{\mathcal L_d}$. The family contains the mean-field family (take $q(z_k\mid d)=q(z_k)$), so its global optimum is at least as tight. What remains approximate is only the coupling *between mechanisms given the condition*, created by findings with several mechanism parents.

### A5. Expected information gain

The next question maximises the mutual information between the condition and the answer:

$$j^\star=\arg\max_jI(D;S_j\mid S_{\text{obs}}=s),\qquad
I(D;S_j\mid s)=H(D\mid s)-\sum_{a\in\lbrace 0,1\rbrace }p(S_j=a\mid s)\thinspace H(D\mid s,S_j=a).$$

$H(D\mid s)$ does not depend on $j$, so this is the question with the smallest expected posterior entropy after one more answer. $I\ge0$, so entropy falls in expectation, although a particular answer can raise it.

* **Decision-targeted version.** Let $T=u(D)$ be the triage level. As $S_j\to D\to T$ given $s$, data processing gives $I(T;S_j\mid s)\le I(D;S_j\mid s)$. The two criteria can rank questions differently: telling reflux from muscle pain is informative about $D$ and worthless for $T$.
* **Greedy selection is not optimal in general.** One-step EIG does not anticipate pairs of questions that are only informative together. If the answers were conditionally independent given $D$, $I(D;S_A)$ would be submodular in $A$, and a *fixed* greedy set would reach $1-1/e$ of the best set of its size. Here the latent $Z$ breaks that independence, so we claim no such bound.
* **Mean-field EIG degenerates if read off naively.** Under $q(d)q(z)$, a finding with $\mathrm{pa}(S_j)\subseteq Z$ has $q(d,s_j)=q(d)\sum_zq(z)p(s_j\mid z)=q(d)q(s_j)$, so its apparent mutual information is exactly 0. `eig_mean_field` therefore refits $q$ for each hypothetical answer.

---

## Part B. Conformal guarantees

Let $V_i=s(X_i,Y_i)$ for calibration points $i\le n$ and let $V_{n+1}$ belong to the test point. Let $V_{(1)}\le\dots\le V_{(n)}$ be the ordered calibration scores and

$$k=\lceil(n+1)(1-\alpha)\rceil,\qquad\hat q=V_{(k)}\ (\hat q=+\infty\text{ if }k>n),\qquad C(x)=\lbrace y:s(x,y)\le\hat q\rbrace .$$

**Adaptive interviews do not break exchangeability.** The policy is a fixed function of the model and the patient's own answers, chosen without the calibration data. So $(X_i,Y_i)$, transcripts included, are i.i.d. whenever patients are.

### B1. Exchangeability quantile lemma

> **Lemma 1.** If $V_1,\dots,V_{n+1}$ are exchangeable, $P(V_{n+1}\le\hat q)\ge1-\alpha$. If they are also almost surely distinct, $P(V_{n+1}\le\hat q)<1-\alpha+\frac1{n+1}$.

*Proof sketch.* If $k>n$ the first claim is trivial. Otherwise let $V^+_{(k)}$ be the $k$-th smallest of all $n+1$ scores. Then

$$V_{n+1}\le V_{(k)}\iff V_{n+1}\le V^+_{(k)}.$$

To see this, note that $V_{n+1}>V_{(k)}$ holds iff at least $k$ calibration scores are strictly below $V_{n+1}$, and this is also when $V_{n+1}$ exceeds the $k$-th smallest of all $n+1$. The right-hand event is symmetric in its treatment of the $n+1$ scores, so by exchangeability its probability is the same for each index $i$. Averaging,

$$P(V_{n+1}\le V^+_{(k)})=\mathbb E\Big[\tfrac1{n+1}\sum_{i=1}^{n+1}\mathbf 1\lbrace V_i\le V^+_{(k)}\rbrace \Big]\ge\frac k{n+1}\ge1-\alpha,$$

because at least $k$ scores are at most the $k$-th smallest. Without ties exactly $k$ are, and $k<(n+1)(1-\alpha)+1$. $\square$

### B2. Coverage given the calibration set is exactly Beta

> **Proposition 2.** Let $V_1,\dots,V_{n+1}$ be i.i.d. with continuous CDF $F$ and let $k\le n$. Then
> $$P(Y_{n+1}\in C(X_{n+1})\mid\text{calibration set})\sim\mathrm{Beta}(k,\thickspace n+1-k).$$

*Proof.* Given the calibration data, $\hat q$ is fixed and $V_{n+1}\sim F$ independently, so the conditional coverage is $F(V_{(k)})$. As $F$ is continuous, $U_i=F(V_i)$ are i.i.d. uniform, and $F$ preserves order, so $F(V_{(k)})=U_{(k)}$. The $k$-th order statistic of $n$ uniforms has density

$$\frac{n!}{(k-1)!\thinspace (n-k)!}\thinspace u^{k-1}(1-u)^{n-k},$$

which is $\mathrm{Beta}(k,n+1-k)$. $\square$

Its mean is $k/(n+1)\in[1-\alpha,\thinspace 1-\alpha+\frac1{n+1})$, in agreement with Lemma 1, and its variance is

$$\frac{k(n+1-k)}{(n+1)^2(n+2)}\approx\frac{\alpha(1-\alpha)}n.$$

The law does not involve $F$, so it is the same for a good or a bad model.

*Ties.* A Bayesian network posterior takes finitely many values, so $1-p(y\mid x)$ is not continuous. The code adds independent uniform noise of size $10^{-6}$ to every entry of the score matrix. The perturbed score is a legitimate score with a continuous CDF, so the law above is exact for it.

### B3. Mondrian (class-conditional) validity

Let $I_y=\lbrace i\le n:Y_i=y\rbrace $, $n_y=|I_y|$, and let $\hat q_y$ be the $\lceil(n_y+1)(1-\alpha_y)\rceil$-th smallest score in $I_y$, or $+\infty$ if that rank exceeds $n_y$. Set $C(x)=\lbrace y:s(x,y)\le\hat q_y\rbrace $.

> **Theorem 3.** If $(X_i,Y_i)_{i\le n+1}$ are exchangeable, then $P(Y_{n+1}\in C(X_{n+1})\mid Y_{n+1}=y)\ge1-\alpha_y$ for every $y$ with $P(Y=y)>0$, for every sample size.

*Proof.* Condition on the full label vector $(Y_1,\dots,Y_{n+1})$ with $Y_{n+1}=y$. Any permutation of the indices $I_y\cup\lbrace n+1\rbrace $ leaves this vector unchanged, so by exchangeability the scores $\lbrace V_i:i\in I_y\cup\lbrace n+1\rbrace \rbrace $ are exchangeable given it. Lemma 1 applied to these $n_y+1$ scores gives $P(V_{n+1}\le\hat q_y\mid Y_{1:n+1})\ge1-\alpha_y$. On $\lbrace Y_{n+1}=y\rbrace $, the event $Y_{n+1}\in C(X_{n+1})$ is exactly $V_{n+1}\le\hat q_y$. Average over the other labels. $\square$

> **Corollary 4 (minimum stratum size).** $\hat q_y$ is finite iff $n_y\ge\lceil1/\alpha_y\rceil-1$.

*Proof.* As $n_y$ is an integer, $\lceil(n_y+1)(1-\alpha_y)\rceil\le n_y$ iff $(n_y+1)(1-\alpha_y)\le n_y$, iff $n_y+1\ge1/\alpha_y$. As $n_y+1$ is an integer, this holds iff $n_y+1\ge\lceil1/\alpha_y\rceil$. $\square$

For $\alpha_y=0.1$ this is 9 and for $\alpha_y=0.05$ it is 19. Below it the guarantee still holds, but only because class $y$ enters *every* prediction set. The code computes the rank in rational arithmetic, since floating-point rounding of $(n+1)(1-\alpha)$ can move it by one.

### B4. Conformal risk control for under-triage

Let $u:\lbrace 1,\dots,K\rbrace \to\lbrace 0,1,2\rbrace $ be the urgency of each condition. For $\lambda\in[0,1]$ define

$$C_\lambda(x)=\lbrace y:p(y\mid x)\ge1-\lambda\rbrace \cup\lbrace \hat y(x)\rbrace ,\qquad a_\lambda(x)=\max_{y\in C_\lambda(x)}u(y),\qquad
L_{\text{under}}(\lambda)=\frac{\big(u(Y)-a_\lambda(X)\big)_+}{2},$$

where $\hat y(x)$ is the most probable condition. The action is to triage at the most urgent condition not ruled out.

> **Proposition 5.** For every $(x,y)$, $\lambda\mapsto L_{\text{under}}(\lambda)$ is (i) non-increasing, (ii) right-continuous, (iii) in $[0,1]$, and (iv) zero at $\lambda=1$.

*Proof.* (i) If $\lambda\le\lambda'$ then $C_\lambda(x)\subseteq C_{\lambda'}(x)$. A maximum over a larger set is no smaller, so $a_\lambda\le a_{\lambda'}$, and $t\mapsto(u(y)-t)_+$ is non-increasing. (ii) Each membership indicator $\mathbf 1\lbrace \lambda\ge1-p(y\mid x)\rbrace $ is right-continuous, and $L_{\text{under}}$ is a function of finitely many of them. (iii) $0\le u\le2$. (iv) $C_1(x)$ contains every condition, so $a_1(x)=2$. $\square$

> **Theorem 6** (Angelopoulos et al. 2024). Let $\hat R_n(\lambda)=\frac1n\sum_iL_i(\lambda)$ and $\hat\lambda=\inf\lbrace \lambda:\frac n{n+1}\hat R_n(\lambda)+\frac1{n+1}\le\alpha\rbrace $. If the $L_i$ are exchangeable and satisfy Proposition 5, and $\alpha\ge\frac1{n+1}$, then $\mathbb E[L_{n+1}(\hat\lambda)]\le\alpha$.

*Proof.* Let $\hat R_{n+1}$ include the test loss and $\hat\lambda'=\inf\lbrace \lambda:\hat R_{n+1}(\lambda)\le\alpha\rbrace $. Since $L_{n+1}\le1$, $\hat R_{n+1}(\lambda)\le\frac n{n+1}\hat R_n(\lambda)+\frac1{n+1}$, so $\hat\lambda'\le\hat\lambda$, and by monotonicity $L_{n+1}(\hat\lambda)\le L_{n+1}(\hat\lambda')$. Now $\hat\lambda'$ is a symmetric function of $L_1,\dots,L_{n+1}$, so by exchangeability $\mathbb E[L_{n+1}(\hat\lambda')]=\mathbb E[\hat R_{n+1}(\hat\lambda')]\le\alpha$, where the last step uses right-continuity. The condition $\alpha\ge1/(n+1)$ makes the set defining $\hat\lambda$ non-empty, since the risk is 0 at $\lambda=1$. $\square$

* Monotonicity is essential, and it depends on the action rule. Over-triage *increases* with $\lambda$, so the same procedure would not control it, nor a weighted sum of the two losses.
* The code searches a finite grid that includes $\lambda=1$. The proof holds on a grid with $\inf$ replaced by $\min$.
* When even the most probable label meets the target, $\hat\lambda=0$ and the risk is strictly below $\alpha$. This happens at $\alpha=0.1$ in `fig7`.

### B5. Weighted exchangeability and covariate shift

Calibration points come from $P=P_X\times P_{Y\mid X}$ and the test point from $\tilde P=\tilde P_X\times P_{Y\mid X}$, with $\tilde P_X\ll P_X$ and $w=d\tilde P_X/dP_X$. The conditional $P_{Y\mid X}$ is shared.

> **Lemma 7** (Tibshirani et al. 2019). Let $E$ be the event that the unordered set of the $n+1$ points equals $\lbrace (x_i,y_i)\rbrace _{i\le n+1}$, with distinct scores $v_i$. Then $P(V_{n+1}=v_i\mid E)=p_i:=w(x_i)\big/\sum_{j=1}^{n+1}w(x_j)$.

*Proof.* The joint density of the data with respect to $P^{n+1}$ is $w(X_{n+1})$, as only the last point is reweighted. Given $E$, the probability that point $i$ is last is proportional to the sum of that density over orderings with $i$ in the last place, which is $n!\thinspace w(x_i)$. Normalise. $\square$

Hence, with $\hat q(x)$ the $(1-\alpha)$ quantile of $\sum_{i\le n}p_i\delta_{V_i}+p_{n+1}\delta_{+\infty}$,

$$P_{\tilde P}\big(Y_{n+1}\in\lbrace y:s(X_{n+1},y)\le\hat q(X_{n+1})\rbrace \big)\ge1-\alpha .$$

As in Lemma 1, moving the test atom to $+\infty$ does not change whether $V_{n+1}$ is at or below the quantile. Taking $w\equiv1$ recovers split conformal prediction.

**The weight depends only on the risk-factor roots.** We shift the marginals of root variables. Given $R$, the law of the transcript and the condition is the same in both populations, so $w(X)=\tilde p(R)/p(R)$ exactly, even though $X$ includes an adaptively collected transcript. Estimated weights are the odds of a logistic classifier between the two populations. They are needed only up to scale, because $p_i$ is self-normalised.

### B6. Why Kish's effective sample size governs the spread

Let $\hat F_w(t)=\sum_iw_i\mathbf 1\lbrace V_i\le t\rbrace /\sum_iw_i$ estimate the target CDF $\tilde F(t)=\mathbb E_P[w\thinspace \mathbf 1\lbrace V\le t\rbrace ]$, and let $q$ be the target quantile, $\tilde F(q)=1-\alpha$. When $p_{n+1}$ is negligible, $\hat F_w(\hat q)\approx1-\alpha$, and by the Bahadur expansion the coverage given the calibration set satisfies

$$\tilde F(\hat q)-(1-\alpha)\approx-\big(\hat F_w(q)-\tilde F(q)\big).$$

The delta method for a ratio of means, with $\mathbb E_P[w]=1$ and $B=\mathbf 1\lbrace V\le q\rbrace $, gives

$$\mathrm{Var}\big(\tilde F(\hat q)\big)\approx\frac{\mathbb E_P\big[w^2(B-(1-\alpha))^2\big]}n .\tag{sandwich}$$

If $w$ is independent of $B$ under $P$, then $\mathbb E_P[(B-(1-\alpha))^2]=\alpha(1-\alpha)$ and

$$\mathrm{Var}\big(\tilde F(\hat q)\big)\approx\frac{\mathbb E_P[w^2]}n\thinspace \alpha(1-\alpha)\approx\frac{\alpha(1-\alpha)}{n_{\text{eff}}},\qquad n_{\text{eff}}=\frac{(\sum_iw_i)^2}{\sum_iw_i^2}.$$

This is the Beta variance of Proposition 2 with $n$ replaced by $n_{\text{eff}}$. By Cauchy–Schwarz $n_{\text{eff}}\le n$, with equality iff the weights are equal.

*This is an approximation, not an identity.* Without independence, $(B-(1-\alpha))^2\le(1-\alpha)^2$ for $\alpha\le\frac12$ still gives $\mathrm{Var}\lesssim(1-\alpha)^2/n_{\text{eff}}$, so $n_{\text{eff}}$ always sets the *rate*, but the constant can differ. `fig4` plots the observed spread against both formulas.

---

## Part C. Limitations and failure modes

**C1. Concept drift breaks exchangeability.** If $P_{Y\mid X}$ changes after calibration, neither Lemma 1 nor Lemma 7 applies, and no function of $X$ can repair it. Let $F$ and $G$ be the score CDFs before and after the change. Given the calibration set,

$$\big|G(\hat q)-F(\hat q)\big|\le\sup_t|G(t)-F(t)|\le\mathrm{TV}(P_{XY},\tilde P_{XY}).$$

The loss is thus bounded by the size of the drift, but it cannot be detected without fresh labels. In our experiments drift is a random perturbation of every conditional table, so the reported losses are averages over random drifts and not a worst case.

**C2. Density-ratio support mismatch.** Lemma 7 needs $\tilde P_X\ll P_X$. If a fraction $\delta$ of target patients comes from a region with no calibration data, $w$ is infinite there. Two responses are possible:

* *Infinite weight.* Those patients get the full label set. Coverage is valid, at least $(1-\delta)(1-\alpha)+\delta$, but the sets say nothing.
* *Clipped or extrapolated weight.* The sets look informative, but the guarantee for the region is gone. Coverage there may happen to be close to nominal, as in our simulation, and nothing in the calibration data can confirm it.

Before support fails, the warning sign is a falling $n_{\text{eff}}$. Estimated weights add a further error that the finite-sample guarantee does not cover.

**C3. Small strata make Mondrian sets conservative.** With $n_y<\lceil1/\alpha_y\rceil-1$ class $y$ is in every set. Just above the threshold the guarantee is informative but unstable: at $n_y=9$ and $\alpha_y=0.1$, coverage given the calibration set is $\mathrm{Beta}(9,1)$, whose standard deviation is about 0.09. Average over-coverage is $\lceil(n_y+1)(1-\alpha_y)\rceil/(n_y+1)-(1-\alpha_y)<1/(n_y+1)$. Merging classes lowers this cost, but then the guarantee holds only for the merged group.

**C4. Guarantees are marginal.** Lemma 1 and Theorem 6 average over patients and calibration sets. Theorem 3 also conditions on the true class, but not on $X$. None of them speaks about an individual patient. A decision-maker who needs a high-probability statement about *one* calibration set should use the Beta law and choose $k$ larger.

**C5. EIG inherits the model's errors and its priorities.** A rare condition carries little entropy, so EIG postpones questions about it, however dangerous it is. Entropy also measures the model's confidence, not its correctness: a wrong model can become confidently wrong. Compare entropy with accuracy, never on its own.

**C6. Mean field is overconfident.** Minimising $\mathrm{KL}(q\Vert p)$ penalises mass where $p$ is small, so $q$ concentrates on one explanation when the posterior couples $D$ and $Z$.

**C7. The simulation is synthetic.** All probabilities are author-specified, patients answer truthfully, and exactly one condition is present.

---

## References

- Vovk, Gammerman, Shafer (2005). *Algorithmic Learning in a Random World.* Springer.
- Vovk (2012). Conditional validity of inductive conformal predictors. *ACML.*
- Sadinle, Lei, Wasserman (2019). Least ambiguous set-valued classifiers with bounded error levels. *JASA* 114(525).
- Tibshirani, Foygel Barber, Candès, Ramdas (2019). Conformal prediction under covariate shift. *NeurIPS.*
- Romano, Sesia, Candès (2020). Classification with valid and adaptive coverage. *NeurIPS.*
- Angelopoulos, Bates, Malik, Jordan (2021). Uncertainty sets for image classifiers using conformal prediction. *ICLR.*
- Angelopoulos, Bates, Fisch, Lei, Schuster (2024). Conformal risk control. *ICLR.*
- Lindley (1956). On a measure of the information provided by an experiment. *Ann. Math. Statist.* 27(4).
- Jordan, Ghahramani, Jaakkola, Saul (1999). An introduction to variational methods for graphical models. *Machine Learning* 37.
