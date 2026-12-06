# Patch-based Depth Correlation Loss

Also called: Depth Pearson Correlation, Pearson depth loss

## Overview
A regularization loss that encourages rendered depth maps to align with monocular depth priors by maximizing the Pearson Correlation Coefficient (PCC) between corresponding image patches, thereby enforcing local structural consistency without requiring global scale/shift alignment [S1]. It differs from [Patch-level Scale-Shift Alignment](12336-patch-level-scale-shift-alignment.md) by avoiding explicit parameter estimation for scale and shift, which can introduce unwanted distortion if the transformation is not constant across pixels, and instead relies on comparing entire patches to learn local structures [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Rendered depth map $d_{softmax}$ (computed via softmax-scaling), monocular depth prior $d_{pt}$, patch size $S$, number of patches $N$ [S1].
- **Output:** Scalar loss value $L_{depth}$ [S1].

**Data Structures:**
- $d_{softmax}$: 2D array of shape $(H, W)$, containing depth values computed using softmax-weighted accumulation [S1].
- $d_{pt}$: 2D array of shape $(H, W)$, containing depth values from the monocular prior [S1].
- Patches: Sub-regions of size $S \times S$ extracted from $d_{softmax}$ and $d_{pt}$ [S1].

**Steps:**
1. **Render Depth:** Compute the rendered depth map $d_{softmax}$ using softmax-scaling [S1]. This technique biases depth accumulation toward Gaussians with higher weights, approximating the mode depth while propagating gradients to off-mode Gaussians [S1]. The softmax temperature parameter $\beta$ modulates this amplification [S1].
2. **Sample Patches:** Randomly sample $N$ non-overlapping patches from the image at each iteration [S1]. The patch size $S$ is a hyper-parameter for patch dimensions [S1], typically set to $1/100$ of the image resolution (e.g., $64 \times 64$ for MipNeRF360, $32 \times 32$ for other resolutions) [S1].
3. **Compute Local Loss:** For each sampled patch $i$, calculate the Pearson Correlation Coefficient (PCC) between the patch from the rendered depth $p^i_{softmax}$ and the corresponding patch from the depth prior $p^i_{d}$ [S1].
4. **Aggregate Loss:** Average the normalized correlation differences across all $N$ patches to compute the local loss [S1].
5. **Global Constraint:** Apply a global Pearson depth loss in addition to the patch-based loss to prevent depth discontinuities at patch edges [S1].

**Formula:**
The local patch-based loss is defined as [S1]:
$$
L_{depth} = \frac{1}{N} \sum_{i=1}^{N} \frac{1 - PCC(p^i_{softmax}, p^i_{d})}{2}
$$
Where:
- $N$ is the number of sampled patches [S1].
- $PCC(a, b)$ is the Pearson Correlation Coefficient between vectors $a$ and $b$ [G].
- $p^i_{softmax} \in \mathbb{R}^{S^2}$ is the $i$-th patch of $d_{softmax}$ [S1].
- $p^i_{d} \in \mathbb{R}^{S^2}$ is the $i$-th patch of $d_{pt}$ [S1].

The PCC between two vectors $u$ and $v$ of length $M$ is computed as [G]:
$$
PCC(u, v) = \frac{\sum_{j=1}^{M} (u_j - \bar{u})(v_j - \bar{v})}{\sqrt{\sum_{j=1}^{M} (u_j - \bar{u})^2} \sqrt{\sum_{j=1}^{M} (v_j - \bar{v})^2}}
$$
Where $\bar{u}$ and $\bar{v}$ are the means of $u$ and $v$ respectively [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def patch_based_depth_correlation_loss(d_softmax, d_pt, S, N):
    H, W = d_softmax.shape
    # Generate all valid top-left corners for non-overlapping patches
    valid_corners = [(y, x) for y in range(0, H - S + 1, S) for x in range(0, W - S + 1, S)]
    # Sample N non-overlapping patches randomly
    assert N <= len(valid_corners), "N exceeds number of non-overlapping patches"
    selected_corners = random.sample(valid_corners, N)
    
    total_loss = 0.0
    for y, x in selected_corners:
        p_softmax = d_softmax[y:y+S, x:x+S].flatten()
        p_pt = d_pt[y:y+S, x:x+S].flatten()
        
        mu_s, mu_p = p_softmax.mean(), p_pt.mean()
        num = ((p_softmax - mu_s) * (p_pt - mu_p)).sum()
        den = math.sqrt(((p_softmax - mu_s)**2).sum() * ((p_pt - mu_p)**2).sum())
        pcc = num / den if den > 0 else 0.0
        
        total_loss += (1.0 - pcc) / 2.0
    return total_loss / N
```

**Parameters:**
- **Patch Size ($S$):** Hyper-parameter for patch dimensions [S1]. Typical value: $1/100$ of image resolution (e.g., $64 \times 64$ for MipNeRF360, $32 \times 32$ for others) [S1].
- **Loss Weight:** Weight for the local Pearson loss [S1]. Typical value: $0.15$ [S1]. The global Pearson loss weight is also typically $0.15$ [S1].

**Pitfalls:**
- **Depth Distortion:** Using standard alpha-blending for depth supervision can distort actual depth by manipulating the opacity of floaters [S1]. Softmax-scaling mitigates this by ensuring depth variations align correctly, as the model consolidates low-weight Gaussians into a single Gaussian point at the correct depth by the end of training [S1].
- **Patch Edges:** Without a global constraint, depth discontinuities may appear at patch boundaries [S1]. A global Pearson depth loss must be applied alongside the local loss [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Avoids the need for explicit scale/shift alignment parameters, which can be inconsistent across pixels and introduce distortion [S1]. Encourages local structural consistency and relative depth ordering [S1].
- **Limitations:** Not given in the sources [S1].
- **When to use:** Not given in the sources [S1].
- **When not to use:** Not given in the sources [S1].

## Background
The Patch-based Depth Correlation Loss was introduced in the context of SparseGS, a method for sparse view synthesis using 3D Gaussian Splatting [S1]. It addresses the issue of floaters and depth inconsistencies in few-shot novel view synthesis by leveraging monocular depth priors [S1]. The method builds on the intuition that relative depth ordering is more robust than absolute values, similar to depth ranking losses, but extends this to entire patches for stronger local structural learning [S1].

## Sources
[S1] Sparsegs: Sparse View Synthesis Using 3D Gaussian Splatting, https://doi.org/10.1109/3dv66043.2025.00100, fetched 2026-10-26
