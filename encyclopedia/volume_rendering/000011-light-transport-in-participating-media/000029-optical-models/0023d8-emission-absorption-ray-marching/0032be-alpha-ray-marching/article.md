# Alpha Ray Marching
## Overview
Alpha Ray Marching computes opacity, transmission, and blend weights for volume rendering without accumulating final color [S1, unofficial]. It is used for auxiliary losses or intermediate states [S1, unofficial]. Unlike its parent method, Emission-Absorption Ray Marching, which computes final composited images, Alpha Ray Marching produces the raw transparency metrics [S1, unofficial].

## How it works
**Inputs:**
- `ray_features`: Tensor containing ray features. The first channel (`[..., 0]`) represents the density $\sigma$ [S1, unofficial].
- `ray_dist`: Tensor representing the distance between consecutive samples along each ray [G].
- `ray_valid`: Boolean or float tensor indicating valid samples (1.0 for valid, 0.0 for invalid) [S1, unofficial].
- `blend_func`: A callable function that computes blend weights given opacity and transmission tensors [S1, unofficial].

**Outputs:**
- `opacity`: Tensor of absorption probability at each sample [S1, unofficial].
- `acc_transmission`: Tensor of cumulative transmission from the ray origin to each sample, padded to align with samples [S1, unofficial].
- `blend_weights`: Tensor of weights for compositing, derived from opacity and transmission [S1, unofficial].
- `background_blend_weight`: Weight for the background color [S1, unofficial].

**Data Structures:**
- Tensors are typically floating-point (float32) [G].
- `acc_transmission` is padded to align with samples [S1, unofficial].

**Steps:**
1. **Compute Density:** Calculate the effective density $\sigma$ by masking the first channel of `ray_features` with `ray_valid` [S1, unofficial].
   $$ \sigma = \text{ray\_features}[..., 0] \times \text{ray\_valid}.float() $$
2. **Compute Opacity:** Calculate the opacity for each sample using the exponential attenuation model [S1, unofficial].
   $$ \text{opacity} = 1 - e^{-\sigma \times \text{ray\_dist}} $$
3. **Compute Cumulative Transmission:** Calculate the cumulative product of $(1 - \text{opacity})$ with an epsilon value for numerical stability [S1, unofficial].
   $$ \text{acc\_transmission}_{raw}[i] = \prod_{j=0}^{i} (1 - \text{opacity}[j] + \epsilon) $$
4. **Extract Background Transmission:** The background transmission is the last element of the raw cumulative transmission array [S1, unofficial].
   $$ \text{background\_transmission} = \text{acc\_transmission}_{raw}[-1] $$
5. **Align Transmission:** Prepend $1.0$ to `acc_transmission` and remove the last element to align the transmission values with the sample indices [S1, unofficial].
   $$ \text{acc\_transmission} = [1.0, \text{acc\_transmission}_{raw}[0], \dots, \text{acc\_transmission}_{raw}[-2]] $$
6. **Compute Blend Weights:** Apply `blend_func` to `opacity` and `acc_transmission` to get per-sample blend weights [S1, unofficial].
   $$ \text{blend\_weights} = \text{blend\_func}(\text{opacity}, \text{acc\_transmission}) $$
7. **Compute Background Blend Weight:** Apply `blend_func` to $1$ and `background_transmission` [S1, unofficial].
   $$ \text{background\_blend\_weight} = \text{blend\_func}(1, \text{background\_transmission}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def alpha_ray_marching(ray_features, ray_dist, ray_valid, blend_func, epsilon=1e-6):
    """
    Computes opacity, transmission, and blend weights without final color accumulation.
    """
    # Step 1: Compute density sigma
    sigma = ray_features[..., 0] * ray_valid.float()
    
    # Step 2: Compute opacity
    opacity = 1.0 - torch.exp(-sigma * ray_dist)
    
    # Step 3: Compute cumulative transmission
    trans_per_sample = 1.0 - opacity + epsilon
    acc_transmission_raw = torch.cumprod(trans_per_sample, dim=1)
    
    # Step 4: Extract background transmission
    background_transmission = acc_transmission_raw[:, -1]
    
    # Step 5: Align transmission
    ones = torch.ones_like(acc_transmission_raw[:, :1])
    acc_transmission = torch.cat([ones, acc_transmission_raw[:, :-1]], dim=1)
    
    # Step 6: Compute blend weights
    blend_weights = blend_func(opacity, acc_transmission)
    
    # Step 7: Compute background blend weight
    background_blend_weight = blend_func(torch.ones_like(background_transmission), background_transmission)
    
    return opacity, acc_transmission, blend_weights, background_blend_weight
```

**Parameters:**
- `epsilon`: Small constant for numerical stability in cumulative product. Not given in the sources.

**Edge Cases:**
- **Invalid Samples:** `ray_valid` masks out invalid samples, setting $\sigma$ to 0 [S1, unofficial].
- **Numerical Stability:** Cumulative product of values close to 0 can underflow; epsilon addition prevents this [S1, unofficial].

## Subtopics

### [Opacity Accumulation](21799-opacity-accumulation.md)
Opacity Accumulation is a ray traversal scheme that accumulates opacity while compositing colors to make transparent layers visible. It builds on Alpha Ray Marching by computing the final composited image rather than intermediate states.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
