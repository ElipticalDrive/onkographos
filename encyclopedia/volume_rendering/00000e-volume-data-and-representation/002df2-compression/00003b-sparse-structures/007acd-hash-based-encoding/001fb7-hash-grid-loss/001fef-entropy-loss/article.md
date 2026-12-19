# Entropy Loss

Also called: Bit Estimator, Information Entropy

## Overview
Entropy Loss is a differentiable loss function used in sparse structure compression to minimize the bit consumption of anchor attributes by modeling their value distributions [S1, unofficial][S2]. It sets itself apart from sibling methods like [Gaussian Probability Modeling](2122-gaussian-probability-modeling.md) by providing a specific differentiable bit-estimation formula that allows the network to optimize rate-distortion trade-offs during training [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Quantized anchor attributes $\hat{\mathbf{f}}_i$ for $i=1 \dots N^{\text{at}}$, where $N^{\text{at}}$ is the number of anchors [S1, unofficial]. The attributes $\mathbf{f}$ belong to a set $\mathbf{A}$ (e.g., albedo, spherical harmonics coefficients, position deltas) [S1, unofficial].
*   **Input:** Modeled probabilities $p(\hat{\mathbf{f}}_i)$ derived from a context model outputting mean $\mu_i$ and variance $\sigma_i$ [S1, unofficial].
*   **Input:** Binary hash grid values $\theta_i \in \{+1, -1\}$ [S2].
*   **Output:** Scalar loss value $L_{\text{entropy}}$ representing the estimated total bit consumption [S1, unofficial].

**Data Structures:**
*   **Attributes:** Quantized feature vectors $\hat{\mathbf{f}}_i$ [S1, unofficial].
*   **Hash Grid:** Binary values $\theta_i$ [S2].
*   **Context Model:** Outputs mean $\mu_i$ and variance $\sigma_i$ for each attribute to define the probability distribution [S1, unofficial].

**Steps:**
1.  **Quantization:** During training, original anchor attributes are quantized, and the quantized value $\hat{\mathbf{f}}_i$ substitutes the original attribute for quantization-aware training [S1, unofficial].
2.  **Probability Modeling:** A context model outputs parameters $\mu_i$ and $\sigma_i$ to formulate a Gaussian distribution $\mathcal{N}(\mu_i, \sigma_i)$ for each attribute $\hat{\mathbf{f}}_i$ [S1, unofficial]. The probability $p(\hat{\mathbf{f}}_i)$ is computed from this distribution [S1, unofficial].
3.  **Bit Estimation:** Compute the bit consumption for each attribute using a differentiable estimator [S2]. Two variants exist:
    *   **Eq. 6 (Preferred):**
        $$ \text{bit}(p_i|\theta_i) = -\left(\frac{1+\theta_i}{2}\log_2(p_i) + \frac{1-\theta_i}{2}\log_2(1-p_i)\right) $$
        [S2]
    *   **Eq. 7 (Older/Deprecated):**
        $$ \text{bit}(p_i|\theta_i) = -\log_2\left(\frac{1-\theta_i}{2} + \theta_i p_i\right) $$
        [S2]
4.  **Loss Aggregation:** Sum the bit consumption over all attributes $\mathbf{f} \in \{\mathbf{A}\}$ and all anchors $i=1 \dots N^{\text{at}}$ [S1, unofficial]:
    $$ L_{\text{entropy}} = \sum_{\mathbf{f} \in \{\mathbf{A}\}} \sum_{i=1}^{N^{\text{at}}} \left( -\log_2 p(\hat{\mathbf{f}}_i) \right) $$
    [S1, unofficial]
    *Note: The sources define $L_{\text{entropy}}$ using $-\log_2 p(\hat{\mathbf{f}}_i)$ for anchor attributes, while the hash grid component uses the $\theta_i$-dependent estimator $\text{bit}(p_i|\theta_i)$ [S1, unofficial][S2].*

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.distributions as D

def compute_entropy_loss(attributes_quantized: torch.Tensor, context_model: torch.nn.Module) -> torch.Tensor:
    """
    Compute the entropy loss for compressed hash grid attributes.
    
    Args:
        attributes_quantized (Tensor): Quantized anchor attributes of shape (N_at, F).
        context_model (Module): Context model that outputs mean and variance tensors of shape (N_at, F).
        
    Returns:
        Tensor: Scalar entropy loss.
    """
    # Step 2: Probability Modeling
    mu, sigma = context_model(attributes_quantized)
    
    # Compute probability p(f_hat_i) using Gaussian PDF
    dist = D.Normal(mu, sigma)
    log_probs = dist.log_prob(attributes_quantized)  # Shape: (N_at, F), base e
    
    # Step 4: Loss Aggregation
    # L_entropy = sum_{f} sum_{i} (-log2(p(f_hat_i)))
    # -log2(p) = -log(p) / ln(2)
    bits = -log_probs / torch.log(torch.tensor(2.0))
    L_entropy = bits.sum()
    
    return L_entropy
```

**Parameters:**
*   $N^{\text{at}}$: Number of anchors [S1, unofficial].
*   $\mu_i, \sigma_i$: Mean and variance parameters output by the context model [S1, unofficial].
*   $\theta_i$: Binary hash grid value ($+1$ or $-1$) [S2].

**Edge Cases and Pitfalls:**
*   **Gradient Complexity:** Using Eq. 7 for bit estimation results in a more intricate gradient, slowing training speed significantly (to 68 minutes) and increasing BD-rate by +49.3%/+89.5% [S2]. Eq. 6 is preferred [S2].
*   **Gradients for Eq. 6:** $\frac{\partial \text{bit}}{\partial \theta_i} = \frac{1}{2}\log_2(\frac{1}{p_i}-1)$, $\frac{\partial \text{bit}}{\partial p_i} = -\frac{1}{p_i\ln 2}$ if $\theta_i = +1$, else $-\frac{1}{(p_i-1)\ln 2}$ [S2].
*   **Gradients for Eq. 7:** $\frac{\partial \text{bit}}{\partial \theta_i} = -\frac{p_i-0.5}{p_i\ln 2}$ if $\theta_i = +1$, else $-\frac{p_i-0.5}{(1-p_i)\ln 2}$, $\frac{\partial \text{bit}}{\partial p_i}$ same as Eq. 6 [S2].
*   **Precision:** Logarithms of probabilities near zero cause numerical instability; use stable log-prob implementations or add a small epsilon [G].
*   **Quantization:** Quantization-aware training is required; the quantized value $\hat{\mathbf{f}}_i$ must be used for probability modeling [S1, unofficial].

## Subtopics

### [Gaussian Probability Modeling](2122-gaussian-probability-modeling.md)
Estimates bit consumption by modeling anchor attributes as Gaussian distributions with context-dependent mean and variance. Sets itself apart by explicitly using a context model for per-attribute parameters, unlike static distributions. Choose when fine-grained probability modeling is needed for rate-distortion optimization.

### [Entropy Model for Rate Estimation](11663-entropy-model-for-rate-estimation.md)
Estimates entropy of feature grids using a constructed PMF (e.g., Laplace) to serve as a lower bound for bitrate. Sets itself apart by constructing a distribution to match actual data, often using trainable parameters, rather than relying on fixed distributions.

### [Entropy Constraint](24337-entropy-constraint.md)
A regularization technique that constrains parameter distributions to lower entropy during training. Sets itself apart by actively shaping statistical properties to improve compression, rather than just estimating probabilities.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Measured Performance:** Eq. 6 avoids the BD-rate increases (+49.3%/+89.5%) and training slowdowns (to 68 minutes) associated with Eq. 7 [S2].
*   **Strengths:** Differentiable, enables end-to-end rate-distortion optimization, handles Gaussian-like distributions [S1, unofficial][S2].
*   **Limitations:** Requires accurate probability modeling via a context model [S1, unofficial].
*   **When to Use:** Compressing sparse structures like hash grids in neural rendering [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial][S2].

## Background
Entropy Loss originated in the context of compressing neural radiance fields and Gaussian splats, specifically for optimizing hash grid representations [S1, unofficial][S2]. It was developed to enable differentiable rate-distortion optimization during training, allowing networks to learn compressible representations [S1, unofficial][S2]. The method is closely tied to the development of efficient compressive neural Gaussian splats and Instant-NGP-based NeRF compression [S1, unofficial][S2].

## Sources
[S1] ECoNGS: Efficient Compressive Neural Gaussian Splats for Volume Visualization, https://doi.org/10.48550/arxiv.2607.18466, fetched 2026-10-26 (unofficial)
[S2] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
