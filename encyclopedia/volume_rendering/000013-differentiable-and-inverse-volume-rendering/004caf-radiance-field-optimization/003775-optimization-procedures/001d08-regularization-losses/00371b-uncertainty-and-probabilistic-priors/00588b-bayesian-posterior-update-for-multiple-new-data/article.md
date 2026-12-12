# Bayesian Posterior Update for Multiple New Data

Also called: ActiveNeRF posterior distribution derivation, Gaussian posterior update for radiance fields

## Overview
This method computes the posterior distribution of a scene point's color given a Gaussian prior and multiple new observed data points, enabling uncertainty-aware view selection in active reconstruction [S1]. It distinguishes itself from sibling methods by providing a closed-form analytical update for the mean and variance of the color distribution when incorporating affine-transformed observations, rather than relying on heuristic uncertainty prediction losses or discrete class priors [S1, 2274-beta-distribution-prior-on-exit-opacity.md, 2961-uncertainty-prediction-loss.md].

## How it works
**Inputs:**
*   Prior distribution parameters: mean $\bar{c}(\mathbf{x})$ and variance $\beta_0^2$ for a scene point $\mathbf{x}$ [S1].
*   $N$ new observations (typically $N=2$ in the primary derivation, extendable to $N>2$) [S1]. For each observation $i \in \{1, \dots, N\}$:
    *   Observed color value $C(\mathbf{r}_i)$ [S1].
    *   Affine scale parameter $\alpha_i$ [S1].
    *   Affine bias parameter $b_i$ [S1].
    *   Observation noise variance $\beta_i^2$ [S1].

**Outputs:**
*   Posterior mean $\mu_{\text{post}}$ [S1].
*   Posterior variance $\sigma_{\text{post}}^2$ [S1].

**Data Structures:**
*   Scalars for prior parameters: $\bar{c}(\mathbf{x}) \in \mathbb{R}$, $\beta_0^2 \in \mathbb{R}^+$.
*   Arrays for observation parameters: $\alpha \in \mathbb{R}^N$, $b \in \mathbb{R}^N$, $\beta^2 \in \mathbb{R}^{N+}$, $C \in \mathbb{R}^N$.
*   Scalars for posterior parameters: $\mu_{\text{post}} \in \mathbb{R}$, $\sigma_{\text{post}}^2 \in \mathbb{R}^+$.
*   Weights $\gamma_i \in \mathbb{R}$ for $i=1 \dots N$ and $\gamma_{N+1}$ (for prior).

**Steps:**
1.  Define the prior distribution as a Gaussian:
    $$ P^{(\text{pri})} = P(c(\mathbf{x})|D_1) \sim \mathcal{N}(\bar{c}(\mathbf{x}), \beta_0^2) $$
    where $D_1$ represents previous data [S1].

2.  Define the likelihood for each new observation $i$ as a Gaussian dependent on the scene color $c(\mathbf{x})$ via an affine transformation:
    $$ p(\mathbf{r}_i|\mathbf{x}) \sim \mathcal{N}(\alpha_i c(\mathbf{x}) + b_i, \beta_i^2) $$
    Note: The source notation $p(\mathbf{r}_i|\mathbf{x}) \sim \mathcal{N}(\alpha_i \mathbf{x}+b_i, \beta_i^2)$ in the notes appears to be a typo for $\alpha_i c(\mathbf{x}) + b_i$, as the posterior mean formula explicitly uses $\frac{C(\mathbf{r}_i)-b_i}{\alpha_i}$, implying the observation model is $C(\mathbf{r}_i) \approx \alpha_i c(\mathbf{x}) + b_i + \epsilon$ [S1].

3.  Compute the posterior distribution $P^{(\text{post})} = P(c(\mathbf{x})|D_1, \mathbf{r}_1, \dots, \mathbf{r}_N)$ using Bayes' theorem. For $N=2$, the posterior is Gaussian:
    $$ P^{(\text{post})} \sim \mathcal{N}(\mu_{\text{post}}, \sigma_{\text{post}}^2) $$

4.  Calculate the posterior weights $\gamma_1, \gamma_2, \gamma_3$ (where $\gamma_3$ corresponds to the prior term) [S1]:
    $$ \gamma_1 = \frac{\alpha_1^2 \beta_0^2 \beta_2^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$
    $$ \gamma_2 = \frac{\alpha_2^2 \beta_0^2 \beta_1^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$
    $$ \gamma_3 = \frac{\beta_1^2 \beta_2^2}{\alpha_1^2 \beta_0^2 \beta_2^2 + \alpha_2^2 \beta_0^2 \beta_1^2 + \beta_1^2 \beta_2^2} $$

5.  Calculate the posterior mean $\mu_{\text{post}}$:
    $$ \mu_{\text{post}} = \gamma_1 \frac{C(\mathbf{r}_1) - b_1}{\alpha_1} + \gamma_2 \frac{C(\mathbf{r}_2) - b_2}{\alpha_2} + \gamma_3 \bar{c}(\mathbf{x}) $$

6.  Calculate the posterior variance $\sigma_{\text{post}}^2$:
    $$ \sigma_{\text{post}}^2 = \gamma_3 \beta_0^2 $$

7.  For $N > 2$, the derivation extends by analogous substitutions of the weights and terms [S1]. The general structure remains a weighted sum of normalized observations and the prior mean, with the posterior variance scaling the prior variance by the prior's corresponding weight.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_posterior_gaussian(prior_mean, prior_var, observations):
    """
    Computes the posterior mean and variance for a Gaussian prior
    given multiple affine-transformed Gaussian observations.
    
    Args:
        prior_mean (float): Mean of the prior distribution c(x).
        prior_var (float): Variance of the prior distribution beta_0^2.
        observations (list of dicts): List of observation data.
            Each dict contains:
            - 'C': Observed color value C(r_i).
            - 'alpha': Affine scale alpha_i.
            - 'b': Affine bias b_i.
            - 'beta2': Observation noise variance beta_i^2.
            
    Returns:
        tuple: (posterior_mean, posterior_var)
    """
    n = len(observations)
    
    # Calculate denominator for weights
    # Denom = sum over i of (alpha_i^2 * prior_var * product of all beta_j^2 for j != i)
    #        + product of all beta_i^2 for all i
    
    # To avoid overflow/underflow in large N, one might compute log-probabilities,
    # but for the standard 2-observation case derived in the source, direct computation is used.
    # The source formula for N=2 is explicit. For general N, the pattern is:
    # gamma_i = (alpha_i^2 * prior_var * Prod_{j!=i} beta_j^2) / Denom
    # gamma_prior = (Prod_{all i} beta_i^2) / Denom
    
    # Compute product of all beta^2
    prod_beta2 = 1.0
    for obs in observations:
        prod_beta2 *= obs['beta2']
        
    denom = prod_beta2
    for i, obs in enumerate(observations):
        # Product of beta^2 for all j != i
        prod_beta2_except_i = prod_beta2 / obs['beta2']
        term = (obs['alpha'] ** 2) * prior_var * prod_beta2_except_i
        denom += term
        
    # Calculate posterior mean and variance
    posterior_mean = 0.0
    posterior_var = 0.0
    
    # Contribution from observations
    for i, obs in enumerate(observations):
        prod_beta2_except_i = prod_beta2 / obs['beta2']
        gamma_i = ((obs['alpha'] ** 2) * prior_var * prod_beta2_except_i) / denom
        
        # Normalized observation value: (C - b) / alpha
        normalized_obs = (obs['C'] - obs['b']) / obs['alpha']
        posterior_mean += gamma_i * normalized_obs
        
    # Contribution from prior
    gamma_prior = prod_beta2 / denom
    posterior_mean += gamma_prior * prior_mean
    posterior_var = gamma_prior * prior_var
    
    return posterior_mean, posterior_var
```

**Parameters:**
*   $\alpha_i$: Affine scale. Typical values depend on the specific radiance field parameterization and lighting conditions [S1].
*   $\beta_i^2$: Observation noise variance. Must be positive [S1].
*   $\beta_0^2$: Prior variance. Must be positive [S1].

**Edge cases and pitfalls:**
*   If $\alpha_i = 0$, the observation provides no information about the color $c(\mathbf{x})$ via the affine model, leading to division by zero in the mean calculation. The source derivation assumes $\alpha_i \neq 0$ [S1].
*   If $\beta_i^2 = 0$, the observation is deterministic. The weights will favor this observation heavily. If all $\beta_i^2=0$, the posterior variance becomes 0 if $\alpha_i \neq 0$ [S1].
*   Numerical stability: For large $N$, the products of variances in the denominator can underflow or overflow. The source does not provide a numerically stable formulation for $N>2$, only stating the derivation extends by substitution [S1].

## Subtopics

### [Uncertainty Guided Policy with Region Clustering](17856-uncertainty-guided-policy-with-region-clustering.md)
This method is an active view selection policy for robotic 3D reconstruction using Neural Radiance Fields (NeRF). It selects the next best views by maximizing information gain, approximated via the mean entropy of a candidate view's uncertainty map. It distinguishes itself from global greedy selection by enforcing spatial diversity through region clustering, preventing the selection of redundant, similar viewpoints that cause overfitting, while avoiding the slow coverage of single-view-per-iteration strategies.

### [Open-Set Semantic Fusion via Normal-Inverse-Gamma Conjugacy](21630-open-set-semantic-fusion-via-normal-inverse-gamma-conjugacy.md)
This method fuses continuous, open-set semantic feature vectors (e.g., from Vision-Language Models) into volumetric voxels by modeling each feature dimension as a Gaussian distribution with unknown mean and variance. It employs a Normal-Inverse-Gamma (NIG) conjugate prior to compute a closed-form posterior, enabling uncertainty-aware semantic mapping. Unlike closed-set fusion which uses Dirichlet-Categorical conjugacy for discrete classes, this approach models the full feature space, allowing for the representation of unseen or ambiguous semantic concepts.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for computing weights and posterior statistics given $N$ observations, assuming constant-time arithmetic operations. The derivation for $N=2$ is constant time $O(1)$ [S1].
*   **Memory Complexity:** $O(N)$ to store observation parameters [S1].
*   **Strengths:** Provides an exact, closed-form posterior update for Gaussian priors and likelihoods, which is computationally efficient and differentiable, suitable for integration into gradient-based optimization pipelines for NeRFs [S1].
*   **Limitations:** Assumes Gaussianity of the prior and likelihoods, which may not hold for complex radiance field distributions or non-linear observation models beyond the affine approximation [S1]. The source does not provide performance benchmarks for $N>2$ [S1].
*   **When to use:** When active view selection requires efficient, analytical uncertainty updates for scene colors based on new observations [S1].
*   **When not to use:** When the observation model is highly non-linear or non-Gaussian, or when the prior is not well-approximated by a Gaussian [S1].

## Background
The method originates from the ActiveNeRF paper, which introduces uncertainty estimation for active view selection in 3D reconstruction [S1]. It builds on the principle of Bayesian inference for Gaussian distributions, specifically tailored to the affine observation model used in radiance field optimization [S1].

## Sources
[S1] ActiveNeRF: Learning Where to See with Uncertainty Estimation, https://link.springer.com/chapter/10.1007/978-3-031-19827-4_14, fetched 2026-10-28
