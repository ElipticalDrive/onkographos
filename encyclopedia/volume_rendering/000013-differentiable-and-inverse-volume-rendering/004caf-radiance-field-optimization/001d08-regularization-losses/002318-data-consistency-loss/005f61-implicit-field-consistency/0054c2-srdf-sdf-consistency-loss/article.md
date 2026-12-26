# SRDF-SDF Consistency Loss
## Overview
The SRDF-SDF Consistency Loss enforces sign consistency between a predicted Signed Ray Distance Function (SRDF) and a Signed Distance Function (SDF), ensuring both indicate the same spatial occupancy (positive outside, negative inside) [S1]. It addresses the issue where separate network branches predict SRDF and SDF without guaranteeing aligned signs [S1]. The method uses a sigmoid function to approximate the non-differentiable sign function, enabling gradient-based optimization of the geometric fields [S1].

## How it works
**Inputs and Outputs:**
- Inputs: Predicted SRDF values $\tilde{d}_{\Omega}$ and SDF values $d_{\Omega}$ for a set of sampled points $\mathbf{p}$ along rays $\mathbf{r}$ [S1].
- Output: A scalar loss value $\mathcal{L}_{con}$ [S1].

**Data Structures:**
- $\tilde{d}_{\Omega}$: SDF values at sampled points [S1].
- $d_{\Omega}$: SDF values at sampled points [S1].
- $M_{con}$: Binary mask where $M_{con} = 1$ if $\tilde{d}_{\Omega} \cdot d_{\Omega} < 0$, else $0$ [S1].
- $N_r$: Number of sampled points in a minibatch that satisfy $[\tilde{d}_{\Omega} \cdot d_{\Omega} < 0]$ [S1].

**Steps:**
1. Identify points with opposite signs between SRDF and SDF using the indicator function $M_{con} = [\tilde{d}_{\Omega} \cdot d_{\Omega} < 0]$ [S1].
2. Count the number of such points $N_r$ in the minibatch [S1].
3. Compute the differentiable sign approximation $\varsigma(d) = \text{Sigmoid}(k \cdot d)$ for both $\tilde{d}_{\Omega}$ and $d_{\Omega}$ [S1].
4. Calculate the $\ell_2$ norm of the difference between the approximated signs [S1].
5. Compute the loss by averaging the masked differences over $N_r$ [S1].

**Formulas:**
The consistency loss is defined as:
$$ \mathcal{L}_{con} = \frac{1}{N_r}\sum_{\mathbf{p}, \mathbf{r}} M_{con}||\varsigma (\tilde{d}_{\Omega })-\varsigma (d_{\Omega })||_2 $$
where $\varsigma (d) = \text{Sigmoid}(k \cdot d)$ and $M_{con} = [\tilde{d}_{\Omega } \cdot d_{\Omega } < 0]$ [S1].
The derivative with respect to the SDF $d_{\Omega}$ is:
$$ \frac{\partial \mathcal{L}_{con}}{\partial d_{\Omega }} = -\frac{2}{N_r}M_{con}||\varsigma (\tilde{d}_{\Omega })-\varsigma (d_{\Omega })||_1 \cdot \frac{\partial \varsigma (d_{\Omega })}{\partial d_{\Omega }} $$
[S1]

**Parameters:**
- $k$: Hyperparameter controlling the slope of the sigmoid function used to approximate the sign function [S1]. Typical values are not given in the sources [G].
- $N_r$: Number of sampled points in a minibatch that satisfy $[\tilde{d}_{\Omega } \cdot d_{\Omega } < 0]$ [S1].

**Pitfalls:**
- The sign function is non-differentiable, so the sigmoid approximation is necessary for back-propagation [S1].
- $N_r$ must be non-zero for the loss to be defined; the sources do not specify a fallback behavior when $N_r = 0$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def srdf_sdf_consistency_loss(tilde_d, d, k):
    """
    Compute SRDF-SDF consistency loss.
    
    Args:
        tilde_d: list/array of SRDF values.
        d: list/array of SDF values.
        k: hyperparameter controlling the slope of the sigmoid function.
        
    Returns:
        Scalar loss value.
    """
    # 1. Identify points with opposite signs
    opposite_sign_mask = [1.0 if (t * s) < 0 else 0.0 for t, s in zip(tilde_d, d)]
    
    # 2. Count points with opposite signs
    N_r = sum(opposite_sign_mask)
    
    # Handle edge case where no points have opposite signs
    if N_r == 0:
        return 0.0
    
    # 3. Compute differentiable sign approximation: sigmoid(k * d)
    sig_tilde = [1.0 / (1.0 + math.exp(-k * t)) for t in tilde_d]
    sig_d = [1.0 / (1.0 + math.exp(-k * s)) for s in d]
    
    # 4 & 5. Compute L2 norm of difference (scalar case reduces to absolute value)
    # and apply mask, then average over N_r
    diff = [abs(st - sd) for st, sd in zip(sig_tilde, sig_d)]
    loss = sum(m * d_val for m, d_val in zip(opposite_sign_mask, diff)) / N_r
    
    return loss
```

## Subtopics

### SRDF Consistency Energy
This variant enforces consistency across multiple cameras by minimizing an energy function $E$ based on SRDF values [S2]. It computes the energy at sample locations along viewing rays and back-propagates gradients to update depth maps [S2]. The SRDF for camera $j$ at point $X$ is defined as $SRDF_j(X) = D_j(X) - Z_j(X)$, where $D_j(X)$ is the depth in the depth map and $Z_j(X)$ is the distance from $X$ to camera $j$ [S2]. The energy is:
$$ E(\{X\}, D, I) = \prod_j \left( \exp \left( -\frac{SRDF_j(X)^2}{\sigma_d} \right) + \Gamma_{SRDF} \right) $$
[S2]
Parameters: $\sigma_d$ controls the decay rate of probabilities as SRDF deviates from zero; $\Gamma_{SRDF}$ prevents the product from canceling out due to occlusions, interpreted as the probability of occlusion [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Adjusts penalties according to the extent of sign discrepancy between SRDF and SDF, rather than assigning a uniform penalty [S1].
- **Limitations:** Relies on a sigmoid approximation for the non-differentiable sign function, which requires careful selection of the slope hyperparameter $k$ [S1].
- **When to use:** When SRDF and SDF are predicted by separate network branches and sign alignment is critical [S1].

## Background
The SRDF-SDF Consistency Loss was introduced in the context of Ray-Distance Volume Rendering for Neural Scene Reconstruction [S1]. It addresses the lack of guaranteed sign consistency when SDF and SRDF are predicted from separate network branches [S1]. The method uses a sigmoid function to approximate the non-differentiable sign function for back-propagation [S1].

## Sources
[S1] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
[S2] Multi-View Reconstruction Using Signed Ray Distance Functions (SRDF), https://doi.org/10.1109/cvpr52729.2023.01602, fetched 2026-10-26
