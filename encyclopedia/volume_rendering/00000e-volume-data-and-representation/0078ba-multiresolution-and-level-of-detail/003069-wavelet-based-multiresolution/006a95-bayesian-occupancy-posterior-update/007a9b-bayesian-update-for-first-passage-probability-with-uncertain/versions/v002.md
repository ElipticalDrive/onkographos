# Bayesian Update for First-Passage Probability with Uncertainty

Also called: First-Passage Probability Bayesian Update

## Overview
This method calculates the first-passage probability $P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1})$ by integrating the conditional first-passage probability over the uncertain previous state $s_{i-1}$ using a truncated Gaussian posterior [S1, unofficial]. It sets itself apart from sibling methods by providing a closed-form analytical solution to the Bayesian update, explicitly propagating uncertainty in the previous state's signed distance value [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Current state measurement $s_i$ [S1, unofficial].
    *   History of observations $\mathcal{A}_{i-1}$ [S1, unofficial].
    *   Prior mean $\hat{\mu}_{i-1}$ and prior variance $\hat{\sigma}_{i-1}^2$ for the previous state $s_{i-1}$ [S1, unofficial].
    *   Observation parameters $\alpha_{i-1}, \beta_{i-1}, \gamma_{i-1}$ relating $s_i$ to $s_{i-1}$ [S1, unofficial].
    *   Interval parameters $\Omega_{i-1}$ and $\Psi_{i-1}$ [S1, unofficial].
*   **Output:**
    *   The first-passage probability $P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1})$ [S1, unofficial].

**Data Structures**
No specific data structures are defined beyond scalar values for means, variances, and parameters [S1, unofficial]. The posterior is represented as a truncated Gaussian distribution [S1, unofficial].

**Steps**
1.  **Compute the scaling factor** $\xi_{i-1}$:
    $$ \xi_{i-1} := 2\Omega_{i-1}^{-1}\Psi_{i-1}^{-1}s_i $$
    [S1, unofficial]

2.  **Compute the posterior mean** $\mu_{i-1|i}$ and **posterior variance** $\sigma_{i-1|i}^2$ for $s_{i-1}$ given $s_i$ and $\mathcal{A}_{i-1}$:
    $$ \sigma_{i-1|i}^2 := \left(\frac{1}{\hat{\sigma}_{i-1}^2} + \frac{\alpha_{i-1}^2}{\gamma_{i-1}}\right)^{-1} $$
    $$ \mu_{i-1|i} := \sigma_{i-1|i}^2 \left(\frac{\hat{\mu}_{i-1}}{\hat{\sigma}_{i-1}^2} + \frac{\alpha_{i-1}(s_i - \beta_{i-1})}{\gamma_{i-1}}\right) $$
    [S1, unofficial]

3.  **Approximate the posterior PDF** $f_{S_{i-1} \mid S_i, \mathcal{A}_{i-1}}(s_{i-1} \mid s_i)$ as a truncated Gaussian $\varphi_+(s_{i-1}; \mu_{i-1|i}, \sigma_{i-1|i}^2)$:
    $$ f_{S_{i-1} \mid S_i, \mathcal{A}_{i-1}}(s_{i-1} \mid s_i) \approx \varphi_+(s_{i-1}; \mu_{i-1|i}, \sigma_{i-1|i}^2) $$
    This approximation replaces the intractable prior $f_{S_{i-1} \mid \mathcal{A}_{i-1}}$ with a truncated Gaussian and applies Bayes' theorem, yielding a posterior proportional to the product of the likelihood and the truncated Gaussian prior [S1, unofficial].

4.  **Calculate the first-passage probability** by integrating the conditional first-passage probability weighted by the posterior PDF:
    $$ P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1}) = \int_0^\infty P(\mathcal{B}_{i-1}^\uparrow \mid s_{i-1}, s_i) f_{S_{i-1} \mid S_i, \mathcal{A}_{i-1}}(s_{i-1} \mid s_i) ds_{i-1} $$
    [S1, unofficial]

5.  **Substitute the approximations** into the integral. The conditional first-passage probability is approximated as:
    $$ P(\mathcal{B}_{i-1}^\uparrow \mid s_{i-1}, s_i) \approx \mathbb{1}(s_i > 0) \exp\left(-\frac{2s_{i-1}s_i}{\Omega_{i-1} \Psi_{i-1}}\right) = \mathbb{1}(s_i > 0) \exp(-\xi_{i-1}s_{i-1}) $$
    [S1, unofficial]

6.  **Solve the integral analytically**:
    $$ P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1}) \approx \mathbb{1}(s_i > 0) \frac{\int_0^\infty \exp(-\xi_{i-1}s_{i-1}) \varphi(s_{i-1}; \mu_{i-1|i}, \sigma_{i-1|i}^2) ds_{i-1}}{\int_0^\infty \varphi(s_{i-1}; \mu_{i-1|i}, \sigma_{i-1|i}^2) ds_{i-1}} $$
    [S1, unofficial]

7.  **Final closed-form expression**:
    $$ P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1}) \approx \mathbb{1}(s_i > 0) \frac{1 - \Phi\left(\frac{\xi_{i-1}\sigma_{i-1|i}^2 - \mu_{i-1|i}}{\sigma_{i-1|i}}\right)}{1 - \Phi\left(-\frac{\mu_{i-1|i}}{\sigma_{i-1|i}}\right)} \exp\left(-\xi_{i-1}\mu_{i-1|i} + \frac{1}{2}\xi_{i-1}^2\sigma_{i-1|i}^2\right) $$
    where $\Phi(\cdot)$ is the standard normal cumulative distribution function [S1, unofficial]. The numerator term represents the survival function of the Gaussian PDF shifted by the exponential term, and the denominator is the normalization constant of the truncated Gaussian [G].

**Parameters**
*   $\xi_{i-1}$: Scaling factor, $2\Omega_{i-1}^{-1}\Psi_{i-1}^{-1}s_i$ [S1, unofficial].
*   $\Omega_{i-1}$: Parameter related to interval length, scaling as $O(\Delta t_i)$ [S1, unofficial].
*   $\Psi_{i-1}$: Parameter scaling the exponential decay of the conditional first-passage probability [S1, unofficial].
*   $\alpha_{i-1}, \beta_{i-1}, \gamma_{i-1}$: Observation parameters [S1, unofficial].
*   $\hat{\mu}_{i-1}, \hat{\sigma}_{i-1}^2$: Prior mean and variance [S1, unofficial].

**Edge Cases and Pitfalls**
*   If $s_i \leq 0$, the probability is exactly $0$ due to the indicator function $\mathbb{1}(s_i > 0)$ [S1, unofficial].
*   The approximation relies on the truncated Gaussian posterior being a sufficiently accurate fit for the true posterior [S1, unofficial].
*   Precision issues may arise if $\sigma_{i-1|i}^2$ is extremely small or large, affecting the numerical stability of the CDF calculations [G].

## Operating characteristics
Not given in the sources.

## Background
This method is part of the NeuS-Facto framework, which extends NeuS by factoring the neural implicit surface representation into a mean field and a stochastic process [S1, unofficial]. The Bayesian update for first-passage probability is used to incorporate uncertainty in the signed distance field estimation [S1, unofficial].

## Sources
[S1] Stochastic Signed Distance Processes, https://doi.org/10.48550/arxiv.2606.20856, fetched 2026-10-26 (unofficial)
