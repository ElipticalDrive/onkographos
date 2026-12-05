# Likelihood-Ratio Gradient Estimator
Also called: REINFORCE, Score Function Estimator
## Overview
The Likelihood-Ratio Gradient Estimator computes gradients of expected losses by applying the likelihood-ratio identity to move the derivative inside the expectation [S1, unofficial]. It is used in differentiable rendering for visibility and discrete primitive selection where direct differentiation is not possible [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Parameters $\alpha$ defining a probability distribution $p(f; \alpha)$ over a discrete set of outcomes $\mathcal{F}$, a loss function $L(\hat{C})$ dependent on the outcome, and a set of Monte Carlo samples $f \sim p(f)$ [G].
- Output: An unbiased estimate of $\nabla_\alpha \mathbb{E}_{p(f)} [L(\hat{C})]$ [G].

**Data Structures:**
- $\mathcal{F}$: Finite configuration set (e.g., primitive visibility states) [G].
- $p(f)$: Probability mass function for $f \in \mathcal{F}$ [G].
- $L(\hat{C})$: Scalar loss value [G].

**Steps:**
1. Express the expected loss as a sum: $\hat{L} = \sum_{f \in \mathcal{F}} L(\hat{C}) p(f)$ [S1, unofficial].
2. Differentiate with respect to parameter $\alpha_{f'}$: $\frac{\partial \hat{L}}{\partial \alpha_{f'}} = \sum_{f \in \mathcal{F}} \frac{\partial L(\hat{C})}{\partial \alpha_{f'}} p(f) + \sum_{f \in \mathcal{F}} L(\hat{C}) \frac{\partial p(f)}{\partial \alpha_{f'}}$ [S1, unofficial].
3. Apply the likelihood-ratio identity $\frac{\partial p(f)}{\partial \alpha_{f'}} = p(f) \frac{\partial \ln p(f)}{\partial \alpha_{f'}}$ to the second term [S1, unofficial].
4. Combine into a single expectation: $\frac{\partial \hat{L}}{\partial \alpha_{f'}} = \mathbb{E}_{p(f)} \left[ \frac{\partial L(\hat{C})}{\partial \alpha_{f'}} + L(\hat{C}) \frac{\partial \ln p(f)}{\partial \alpha_{f'}} \right]$ [S1, unofficial].
5. Estimate via Monte Carlo sampling: average the term inside the expectation over $N$ independent samples $f_i \sim p(f)$ [G].

**Parameters:**
- Number of samples: Not given in the sources.

**Edge Cases:**
- If $p(f) = 0$, the log-probability is undefined; ensure support covers all relevant $f$ [G].
- High variance in $L(\hat{C})$ leads to noisy gradients [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def likelihood_ratio_gradient(loss_fn, dL_d_params_fn, log_prob_fn, samples):
    """Estimate gradient of E[L] w.r.t params using likelihood-ratio identity."""
    grad_estimate = 0.0
    for f in samples:
        L = loss_fn(f)
        dL = dL_d_params_fn(f)
        score = log_prob_fn(f)
        grad_estimate += dL + L * score
    return grad_estimate / len(samples)
```
## Subtopics

### [Perturbed Optimizer Gradient Estimation (Gaussian)](23617-perturbed-optimizer-gradient-estimation-gaussian.md)
This method estimates the gradient of a differentiable renderer's output with respect to its parameters $\theta$ by using noise drawn from a standard Gaussian distribution to perturb the optimizer's solution. It serves as the primary variant of the Likelihood-Ratio Gradient Estimator for continuous noise distributions, offering a specific variance profile compared to heavy-tailed alternatives like the Cauchy variant. It builds on [Likelihood-Ratio Gradient Estimator](23160-likelihood-ratio-gradient-estimator.md).

## Operating characteristics
Not given in the sources.
## Background
Applied in differentiable rendering for visibility and discrete primitive selection, as demonstrated in DiffSoup [S1, unofficial].
## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
