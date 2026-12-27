# Bayesian Posterior Update for Multiple New Data

Also called: ActiveNeRF posterior distribution derivation, Gaussian posterior update for radiance fields

## Overview
This method computes the posterior distribution of a scene point's color given a Gaussian prior and multiple new observed data points, enabling uncertainty-aware view selection in active reconstruction [S1]. It distinguishes itself from sibling methods by providing a closed-form analytical update for the mean and variance of the color distribution when incorporating multiple affine-transformed observations, rather than relying on predictive losses or surrogate uncertainty metrics [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Prior distribution of the scene point color $c(\mathbf{x})$: $\mathcal{N}(\bar{c}(\mathbf{x}), \beta_0^2)$, where $\bar{c}(\mathbf{x})$ is the prior mean and $\beta_0^2$ is the prior variance [S1].
    *   Two new observations $\mathbf{r}_1, \mathbf{r}_2$ (the source derives the method for $N=2$, noting that derivations for more inputs are similar) [S1].
    *   For each observation $i$, the observed color value $C(\mathbf{r}_i)$, the affine scale parameter $\alpha_i$, the affine bias parameter $b_i$, and the observation noise variance $\beta_i^2$ [S1].
*   **Outputs:**
    *   Posterior mean: $\mu_{\text{post}}$ [S1].
    *   Posterior variance: $\sigma_{\text{post}}^2$ [S1].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  **Define the Likelihoods:** For each new observation $i \in \{1, 2\}$, model the likelihood of the observation given the scene color variable $\mathbf{x}$ as a Gaussian distribution:
    $$ p(\mathbf{r}_i|\mathbf{x}) \sim \mathcal{N}(\alpha_i \mathbf{x} + b_i, \beta_i^2) $$
    [S1]

2.  **Compute Posterior Weights:** Calculate the weights $\gamma_1, \gamma_2, \gamma_3$ using the variance and affine scale parameters [S1]:
    $$ \gamma_1 = \frac{\alpha_1^2 \beta_0^2 \beta_2^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$
    $$ \gamma_2 = \frac{\alpha_2^2 \beta_0^2 \beta_1^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$
    $$ \gamma_3 = \frac{\beta_1^2 \beta_2^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$
    For $N > 2$, the derivation extends by analogous substitutions, but explicit formulas are not given in the sources [S1].

3.  **Calculate Posterior Mean:** The posterior mean is the weighted sum of the inverse-affine-transformed observations and the prior mean [S1]:
    $$ \mu_{\text{post}} = \gamma_1 \frac{C(\mathbf{r}_1) - b_1}{\alpha_1} + \gamma_2 \frac{C(\mathbf{r}_2) - b_2}{\alpha_2} + \gamma_3 \bar{c}(\mathbf{x}) $$

4.  **Calculate Posterior Variance:** The posterior variance is determined by the weight of the prior and the prior variance [S1]:
    $$ \sigma_{\text{post}}^2 = \gamma_3 \beta_0^2 $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bayesian_posterior_update(prior_mean, prior_var, observations):
    """
    Computes the posterior mean and variance for a scene point color
    given a Gaussian prior and multiple affine-transformed observations.
    
    Args:
        prior_mean (float): c_bar(x), the prior mean color.
        prior_var (float): beta_0^2, the prior variance.
        observations (list of tuples): Each tuple contains (obs_color, alpha, bias, obs_var)
                                       representing C(r_i), alpha_i, b_i, beta_i^2.
    
    Returns:
        tuple: (posterior_mean, posterior_var)
    """
    n = len(observations)
    
    if n == 0:
        return prior_mean, prior_var
        
    # Precompute product of all observation variances
    prod_all_obs_vars = 1.0
    for obs in observations:
        prod_all_obs_vars *= obs[3]
        
    denominator = 0.0
    
    # Calculate denominator: sum of observation terms + prior term
    for obs in observations:
        alpha_i = obs[1]
        beta_i_sq = obs[3]
        # Contribution of observation i: alpha_i^2 * prior_var * (prod_{j!=i} beta_j^2)
        term_i = (alpha_i ** 2) * prior_var * (prod_all_obs_vars / beta_i_sq)
        denominator += term_i
        
    # Add the prior term: product of all beta_i^2
    denominator += prod_all_obs_vars
    
    # Calculate weights
    weights = []
    for obs in observations:
        alpha_i = obs[1]
        beta_i_sq = obs[3]
        gamma_i = ((alpha_i ** 2) * prior_var * (prod_all_obs_vars / beta_i_sq)) / denominator
        weights.append(gamma_i)
        
    gamma_prior = prod_all_obs_vars / denominator
    
    # Calculate posterior mean
    posterior_mean = gamma_prior * prior_mean
    for i, obs in enumerate(observations):
        obs_color = obs[0]
        alpha_i = obs[1]
        bias_i = obs[2]
        # Inverse affine transform: (C(r_i) - b_i) / alpha_i
        inv_affine = (obs_color - bias_i) / alpha_i
        posterior_mean += weights[i] * inv_affine
        
    # Calculate posterior variance
    posterior_var = gamma_prior * prior_var
    
    return posterior_mean, posterior_var
```

**Parameters:**
*   $\alpha_i$: Affine scale parameter for observation $i$ [S1].
*   $b_i$: Affine bias parameter for observation $i$ [S1].
*   $\beta_i^2$: Observation noise variance [S1].
*   $\beta_0^2$: Prior variance [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Uncertainty Guided Policy with Region Clustering](17856-uncertainty-guided-policy-with-region-clustering.md)
This method is an active view selection policy for robotic 3D reconstruction using Neural Radiance Fields (NeRF). It selects the next best views by maximizing information gain, approximated via the mean entropy of a candidate view's uncertainty map. It distinguishes itself from global greedy selection by enforcing spatial diversity through region clustering, preventing the selection of redundant, similar viewpoints that cause overfitting, while avoiding the slow coverage of single-view-per-iteration strategies. Choose it when spatially diverse view sampling is required to prevent overfitting in active reconstruction pipelines.

### [Open-Set Semantic Fusion via Normal-Inverse-Gamma Conjugacy](21630-open-set-semantic-fusion-via-normal-inverse-gamma-conjugacy.md)
This method fuses continuous, open-set semantic feature vectors (e.g., from Vision-Language Models) into volumetric voxels by modeling each feature dimension as a Gaussian distribution with unknown mean and variance. It employs a Normal-Inverse-Gamma (NIG) conjugate prior to compute a closed-form posterior, enabling uncertainty-aware semantic mapping. Unlike closed-set fusion which uses Dirichlet-Categorical conjugacy for discrete classes, this approach models the full feature space, allowing for the representation of unseen or ambiguous semantic concepts. Choose it when integrating open-set semantic features with explicit uncertainty quantification into volumetric representations.

## Operating characteristics
Not given in the sources.

## Background
The method originates from the ActiveNeRF paper, which introduces uncertainty estimation for active view selection in 3D reconstruction [S1]. It builds on the principle of Bayesian inference, combining a prior belief about the scene color with new observations to update the belief [S1]. The specific derivation for multiple new data points is detailed in the supplementary material or extended sections of the ActiveNeRF paper [S1].

## Sources
[S1] ActiveNeRF: Learning Where to See with Uncertainty Estimation, https://link.springer.com/chapter/10.1007/978-3-031-19827-4_14, fetched 2026-10-28
