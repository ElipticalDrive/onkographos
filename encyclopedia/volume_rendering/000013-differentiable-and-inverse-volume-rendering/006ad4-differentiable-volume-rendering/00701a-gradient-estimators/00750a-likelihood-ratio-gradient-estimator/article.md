# Likelihood-Ratio Gradient Estimator
Also called: REINFORCE, Score Function Estimator
## Overview
An unbiased gradient estimator derived using the likelihood-ratio identity [S1]. It is applied in differentiable volume rendering to optimize parameters governing discrete stochastic choices, such as primitive selection or visibility, where standard backpropagation is intractable [S1]. In implementations like DiffSoup, it handles optimization across large sets of primitives (e.g., 15K primitives) [S1].
## How it works
**Inputs and Outputs:**
- Input: A set of primitives $F$, a loss function $L(\hat{C})$ dependent on the rendered image $\hat{C}$, and parameters $\alpha$ governing the probability distribution $p(f)$ of the primitives [S1].
- Output: An unbiased gradient estimate $\frac{\partial}{\partial \alpha_{f'}} E_{p(f)} [L(\hat{C})]$ [S1].

**Data Structures:**
- $F$: Set of primitives [S1].
- $p(f)$: Probability of primitive $f$ being active or selected [S1].
- $\alpha_{f'}$: Parameters governing the probability distribution $p(f)$ [G].

**Method:**
The estimator is derived from the likelihood-ratio identity [S1]. The expected value of the loss is expressed as a sum over the discrete set of primitives:
$$ E_{p(f)} [L(\hat{C})] = \sum_{f \in F} L(\hat{C}) p(f) $$
Differentiating with respect to a parameter $\alpha_{f'}$ yields two terms [S1]:
$$ \frac{\partial}{\partial \alpha_{f'}} E_{p(f)} [L(\hat{C})] = \sum_{f \in F} \frac{\partial L(\hat{C})}{\partial \alpha_{f'}} p(f) + \sum_{f \in F} L(\hat{C}) \frac{\partial p(f)}{\partial \alpha_{f'}} $$
The first term is the expected value of the gradient of the loss [S1]:
$$ E_{p(f)} \left[ \frac{\partial L(\hat{C})}{\partial \alpha_{f'}} \right] $$
The second term is rewritten using the identity $\frac{\partial p(f)}{\partial \alpha_{f'}} = p(f) \frac{\partial \log p(f)}{\partial \alpha_{f'}}$ [S1]:
$$ \sum_{f \in F} L(\hat{C}) p(f) \frac{\partial \log p(f)}{\partial \alpha_{f'}} = E_{p(f)} \left[ L(\hat{C}) \frac{\partial \log p(f)}{\partial \alpha_{f'}} \right] $$
Combining these, the unbiased gradient estimator is [S1]:
$$ \frac{\partial}{\partial \alpha_{f'}} E_{p(f)} [L(\hat{C})] = E_{p(f)} \left[ \frac{\partial L(\hat{C})}{\partial \alpha_{f'}} + L(\hat{C}) \frac{\partial \log p(f)}{\partial \alpha_{f'}} \right] $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def likelihood_ratio_gradient_estimator(loss_fn, log_prob_fn, grad_log_prob_fn, samples):
    gradients = []
    for sample in samples:
        loss = loss_fn(sample)
        grad_loss = gradient(loss, sample.alpha)  # [G]
        score = grad_log_prob_fn(sample)
        estimator_term = grad_loss + loss * score  # [G]
        gradients.append(estimator_term)
    return sum(gradients) / len(gradients)
```

**Parameters:**
- Number of samples: Not given in the sources. [S1]

**Edge Cases:**
- If $p(f) = 0$, $\log p(f)$ is undefined. Ensure sampling distribution has support over all relevant primitives [G].
- High variance is a common issue, especially if $L(\hat{C})$ varies significantly [G].

## Subtopics

### [Perturbed Optimizer Gradient Estimation (Gaussian)](23617-perturbed-optimizer-gradient-estimation-gaussian.md)
This method estimates the gradient of a perturbed optimizer's output with respect to its parameters $\theta$ and the smoothing parameter $\epsilon$ by applying the likelihood-ratio identity with Gaussian noise. It builds on [Likelihood-Ratio Gradient Estimator](23160-likelihood-ratio-gradient-estimator.md). It sets itself apart from sibling methods by using a Gaussian smoothing prior to derive closed-form Jacobian expectations for non-smooth optimization steps.

## Operating characteristics
- **Bias:** Unbiased [S1].
- **Variance:** Not given in the sources. [S1]
- **Computational Cost:** Not given in the sources. [S1]
- **Applicability:** Not given in the sources. [S1]

## Background
The likelihood-ratio identity is a classical result in statistics and probability theory [G]. It is widely used in reinforcement learning (as the REINFORCE algorithm) and in differentiable rendering for handling discrete choices [G]. In the context of DiffSoup, it is used to derive unbiased gradients for differentiable rasterization of triangle soups, allowing optimization of primitive parameters [S1].

## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30
