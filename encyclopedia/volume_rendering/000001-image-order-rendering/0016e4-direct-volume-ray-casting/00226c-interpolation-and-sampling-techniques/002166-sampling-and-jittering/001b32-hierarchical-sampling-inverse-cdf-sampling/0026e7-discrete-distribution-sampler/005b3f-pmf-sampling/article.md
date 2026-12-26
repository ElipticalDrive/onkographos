# PMF Sampling

Also called: Discrete Distribution Sampler with Replacement, Inverse CDF Sampling for Discrete PMF, Weighted Subset Random Sampler

## Overview
PMF Sampling draws indices from a discrete probability mass function (PMF) with replacement using inverse transform sampling via the cumulative distribution function (CDF) [G]. It differs from its sibling [Multinomial Sampling Fallback](16543-multinomial-sampling-fallback.md) by explicitly constructing the CDF and using search operations to map uniform random variables to indices, rather than relying on library-specific multinomial primitives or fallback logic [G]. It is chosen when deterministic CDF-based mapping is required for gradient flow or reproducibility in stochastic sampling pipelines [G].

## How it works
**Inputs:**
- `pmf`: Tensor of shape `[batch_size, *shape, K, 1]` representing the probability mass function, where `K` is the support size. The sum along dimension `-2` must equal 1.0 [G].
- `n_samples`: Integer specifying the number of samples to draw. If 0, defaults to `K` [G].

**Outputs:**
- `indices`: Tensor of sampled indices, reshaped to `[batch_size, *shape, n_samples]` [G].

**Data Structures:**
- `cdf`: Tensor of shape `[batch_size, *shape, K, 1]` containing the cumulative sum of `pmf` along dimension `-2` [G].

**Steps:**
1. **Filter Weights:** If the sampler is initialized with a subset of indices, filter the `pmf` weights to match these indices [G].
2. **Compute CDF:** Calculate the cumulative distribution function along the support dimension (`dim=-2`):
   $$ \text{CDF}_i = \sum_{j=0}^{i} \text{PMF}_j $$
   [G]
3. **Determine Sample Count:** If `n_samples` is 0, set it to `K`; otherwise, use the provided value [G].
4. **Generate Randoms:** Generate `n_samples` uniform random numbers $u \in [0, 1)$ for each sample [G].
5. **Search Sorted:** Use `searchsorted` to find the index $k$ in the CDF such that $\text{CDF}_{k-1} < u \leq \text{CDF}_k$ [G].
6. **Clamp and Reshape:** Clamp the resulting indices to the valid range $[0, K-1]$ to handle edge cases (e.g., $u=1.0$ due to floating point precision). Reshape the indices to the original batch and shape dimensions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def pmf_sampling(pmf: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    Samples indices from a discrete PMF with replacement using inverse CDF.
    
    Args:
        pmf: Tensor of shape [batch_size, *shape, K, 1]. Sum along dim=-2 must be 1.
        n_samples: Number of samples to draw. If 0, defaults to K.
        
    Returns:
        indices: Tensor of sampled indices.
    """
    # 1. Filter weights to match provided indices (if subset sampling is requested)
    # [G] Standard subset filtering step omitted; assume pmf is already filtered.
    
    # 2. Compute CDF along support dimension (dim=-2)
    cdf = torch.cumsum(pmf, dim=-2)
    
    # 3. Determine sample count
    K = pmf.shape[-2]
    if n_samples == 0:
        n_samples = K
        
    # 4. Generate uniform random numbers in [0, 1)
    batch_shape = pmf.shape[:-2]
    u = torch.rand((*batch_shape, n_samples, 1), device=pmf.device)
    
    # 5. Searchsorted to find indices in CDF
    # searchsorted finds the insertion point to maintain order, equivalent to smallest k where CDF[k] >= u
    indices = torch.searchsorted(cdf.squeeze(-1), u.squeeze(-1), side='right')
    
    # 6. Clamp indices to valid range [0, K-1] and reshape
    indices = torch.clamp(indices, 0, K - 1)
    return indices
```

**Parameters:**
- `pmf`: Input probability mass tensor. Shape `[batch_size, *shape, K, 1]`. Sum along dim=-2 must be 1. [G]
- `n_samples`: Number of samples to draw. [G]

**Edge Cases and Pitfalls:**
- **Summation Error:** If the PMF does not sum to 1, the CDF will not reach 1.0, leading to incorrect sampling. Normalization is required. [G]
- **Boundary Conditions:** Uniform random numbers can be exactly 1.0 due to floating-point representation. Clamping indices to `K-1` prevents out-of-bounds access. [G]
- **Zero Weights:** If some weights are zero, the CDF will have flat regions. `searchsorted` will return the first index in the flat region, which is a valid deterministic choice. [G]

## Operating characteristics
- **Time Complexity:** $O(N \log M)$ where $N$ is the number of samples and $M$ is the support size, due to `searchsorted`. CDF computation is $O(M)$ [G].
- **Memory Complexity:** $O(M)$ for storing the CDF [G].
- **Strengths:** Deterministic mapping from random seed to index (given fixed randoms), compatible with gradient-based optimization if using differentiable search approximations (though standard `searchsorted` is not differentiable) [G].
- **Limitations:** Not differentiable through the sampling step. Slower than library-specific multinomial samplers for large $M$ if $N$ is small [G].
- **When to use:** When inverse transform sampling is explicitly required, or when integrating with systems that expect CDF-based sampling [G].
- **When not to use:** When performance is critical and $M$ is very large, or when differentiability through the sampling step is required (consider Gumbel-Softmax or straight-through estimators) [G].

## Background
PMF Sampling is a standard technique in stochastic simulation and computer graphics for sampling from discrete distributions [G]. It is implemented in various 3D generation frameworks, such as `gsgen3d` and `guassian-diffusion`, often as part of a larger `Discrete Distribution Sampler` class [G].

## Sources
[S1] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S2] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
