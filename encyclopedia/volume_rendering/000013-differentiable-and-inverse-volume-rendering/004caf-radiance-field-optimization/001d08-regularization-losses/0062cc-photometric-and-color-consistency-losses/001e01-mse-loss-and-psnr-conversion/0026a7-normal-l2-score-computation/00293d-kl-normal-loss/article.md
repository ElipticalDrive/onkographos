# KL Normal Loss
Also called: Gaussian KL Loss, KL Divergence Loss
## Overview
The KL Normal Loss computes the Kullback-Leibler divergence between a standard normal distribution and a diagonal Gaussian parameterized by the mean and variance of an output embedding tensor [S1, unofficial]. It is used in radiance-field optimization to constrain latent codes or edit embeddings to a well-defined Gaussian prior, facilitating effective sampling and controlling editing diversity [S2].
## How it works
**Inputs:**
- `output_embedding`: A tensor of shape $(N, D)$, where $N$ is the number of samples and $D$ is the latent dimension [S1, unofficial][S2].

**Outputs:**
- `kl_total`: A scalar tensor representing the total KL divergence loss [S1, unofficial].

**Data Structures:**
- The method operates on the `output_embedding` tensor, computing statistics along dimension 0 (the sample dimension) to derive per-dimension parameters [S1, unofficial]. Bit packing details are not given in the sources.

**Parameters:**
- $\epsilon$: A small constant for numerical stability, typically $10^{-8}$ [S1, unofficial].

**Steps:**
1. Compute the mean $\mu_d$ for each dimension $d$ by averaging `output_embedding` along dimension 0 [S1, unofficial].
2. Compute the standard deviation $\sigma_d$ for each dimension $d$ by calculating the standard deviation of `output_embedding` along dimension 0 [S1, unofficial].
3. Compute the variance $\sigma_d^2$ by squaring the standard deviation [S1, unofficial].
4. Compute the KL divergence per dimension $d$ using the formula for the KL divergence between a standard normal $\mathcal{N}(0,1)$ and a diagonal Gaussian $\mathcal{N}(\mu_d, \sigma_d^2)$ [S1, unofficial][S2].
5. Sum the per-dimension KL divergences to get the total loss [S1, unofficial].

**Formulas:**
$$ \mu_d = \text{torch.mean}(\text{output\_embedding}, \text{dim}=0)_d $$
$$ \sigma_d = \text{torch.std}(\text{output\_embedding}, \text{dim}=0)_d $$
$$ \sigma_d^2 = \sigma_d^2 $$
$$ \text{kl\_per\_dim}_d = 0.5 \left( \mu_d^2 + \sigma_d^2 - \ln(\sigma_d^2 + \epsilon) - 1 \right) $$
$$ \text{kl\_total} = \sum_{d=0}^{D-1} \text{kl\_per\_dim}_d $$
where $\mu_d$ is the mean along dimension 0 for dimension $d$, $\sigma_d^2$ is the variance, and $\epsilon = 10^{-8}$ for numerical stability [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def kl_normal_loss(output_embedding: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """
    Computes the KL divergence between a standard normal distribution and the
    distribution of the output_embedding tensor.
    
    Args:
        output_embedding: Tensor of shape (N, D).
        epsilon: Numerical stability constant.
        
    Returns:
        Scalar tensor representing the total KL loss.
    """
    # Step 1: Compute mean along dimension 0 (samples)
    mean = torch.mean(output_embedding, dim=0)
    
    # Step 2: Compute standard deviation along dimension 0
    std = torch.std(output_embedding, dim=0)
    
    # Step 3: Compute variance
    var = std ** 2
    
    # Step 4: Compute KL per dimension
    kl_per_dim = 0.5 * (mean**2 + var - torch.log(var + epsilon) - 1)
    
    # Step 5: Sum over all dimensions
    kl_total = torch.sum(kl_per_dim)
    
    return kl_total
```

**Edge Cases and Pitfalls:**
- **Zero Variance:** If $\sigma_d^2 = 0$, the term $\ln(\sigma_d^2 + \epsilon)$ prevents logarithm of zero, though the loss may become numerically unstable if the variance is extremely small [S1, unofficial].
- **Numerical Stability:** The term $\ln(\sigma_d^2 + \epsilon)$ requires $\epsilon$ to be small enough not to bias the log significantly for large variances, but large enough to prevent underflow [S1, unofficial].

## Subtopics

### KL Loss
A loss function designed to constrain edit codes to a well-defined Gaussian distribution to facilitate effective sampling and control editing diversity in NeRF-to-NeRF translation [S2]. It is defined as the expectation of the KL divergence between a standard Gaussian distribution $P(\mathbf{z}_{normal})$ in $\mathbb{R}^{64}$ and the distribution of extracted edit codes $P(\mathcal{D}(\mathbf{S}))$ [S2]. The formula is $\mathcal {L}_{\textrm {KL}} = \mathbb {E}_{\mathbf {S} \in \{\{ \mathbf {S}^j_i\}^{M-1}_{j=0} \}^{N-1}_{i=0}} [P(\mathbf {z}_{normal})\log(\frac {P(\mathbf {z}_{normal})}{P(\mathcal {D}(\mathbf {S}))})]$ [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Ensures latent codes follow a standard normal distribution, which is beneficial for sampling and generative modeling [S2]. Simple to implement and differentiable [S1, unofficial].
- **Limitations:** It is a regularizer on the latent space only [S2].
- **When to use:** When optimizing latent codes or embeddings that need to follow a Gaussian prior for downstream sampling or generation [S2].
- **When not to use:** Not given in the sources.

## Background
The KL Normal Loss is applied in volume rendering to regularize latent spaces [S1, unofficial][S2]. It was used in VC-SDFGen to regularize SDF embeddings [S1, unofficial] and in GenN2N to constrain edit codes for NeRF-to-NeRF translation [S2].

## Sources
[S1] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
[S2] GenN2N: Generative NeRF2NeRF Translation, https://doi.org/10.1109/CVPR52733.2024.00488, fetched 2026-10-29
