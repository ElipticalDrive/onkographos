# Scale Decay
## Overview
Scale Decay is a regularization technique used during the optimization of 3D Gaussian Splatting to balance rendering quality and computational speed by gradually reducing the scale of Gaussians [S1]. It addresses the problem of excessive Gaussian counts and large average scales, which degrade performance, by encouraging the pruning of occluded or out-of-view Gaussians and controlling final Gaussian sizes [S1].

## How it works
**Inputs and Outputs:**
- Input: The set of $N$ 3D Gaussians being optimized [S1].
- Output: The updated set of Gaussians with reduced scales, leading to a smaller final count and higher rendering FPS [S1].

**Data Structures:**
- Gaussian Scale Vector: $\mathbf{s}_i = [s_{i,x}, s_{i,y}, s_{i,z}]^T$. The decay is applied uniformly to all components of the scale vector [S1].

**Parameters:**
- Decay Factor ($\eta_{decay}$): The multiplicative factor applied to Gaussian scales at each iteration [S1].
  - Typical value: $0.999875$ [S1].
  - Tested values: $0.999875, 0.999900, 0.999925, 0.999950$, and disabled (NoDecay) [S1].

**Steps:**
1. **Initialization:** Initialize Gaussians with standard 3D Gaussian Splatting parameters [G].
2. **Iteration Loop:** For each training iteration $t$:
   a. Perform rasterization and loss computation [G].
   b. Update Gaussian parameters (position, rotation, opacity, scale) via gradient descent [G].
   c. **Apply Scale Decay:** Multiply the scale vector of every Gaussian by $\eta_{decay}$ [S1].
      $$ \mathbf{s}_i^{(t+1)} = \eta_{decay} \cdot \mathbf{s}_i^{(t)} $$
3. **Pruning:** Standard 3D Gaussian Splatting pruning steps (removing low-opacity or redundant Gaussians) are performed [G]. The reduced scales make Gaussians more susceptible to pruning if they do not contribute significantly to the image, further reducing the count [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The decay factor is very close to 1.0. Typical training runs 15k to 30k iterations [S1].
- **Degenerate Input:** If $\eta_{decay} \le 0$, the method is invalid [G]. If disabled (NoDecay), no decay occurs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_scale_decay(gaussians, eta_decay):
    """
    Applies scale decay to a list of Gaussians.
    
    Args:
        gaussians: List of Gaussian objects, each having a 'scale' attribute 
                   which is a tensor of shape (3,) representing [sx, sy, sz].
        eta_decay: Float, the decay factor (e.g., 0.999875).
    """
    for g in gaussians:
        # Multiply each component of the scale vector by the decay factor
        g.scale = g.scale * eta_decay
```

## Subtopics

### Scale-Opacity Classification
A post-training analysis method that classifies Gaussians into four groups based on scale and opacity to visualize their spatial distribution [S2]. It uses the 95th percentile (P95) of the mean-scale distribution to define "large" Gaussians and the median opacity to define "high" opacity [S2]. This method is used for evaluation and visualization, not for modifying the training process like Scale Decay [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time: Not given in the sources.
- Memory: Not given in the sources.

**Measured Performance:**
- Hardware/Scene: Not specified in sources, but results are from the GRay paper [S1].
- Resolution: Not specified.
- Metrics (from [S1]):
  - With Decay ($\eta_{decay}=0.999875$): PSNR 26.47, LPIPS 0.236, FPS 248, Final Gaussians 1.52M, Final Avg Scale 0.016.
  - Without Decay: PSNR 26.00 (Table 7) or 26.60 (Table 16), LPIPS 0.231, FPS 157, Final Gaussians 1.73M, Final Avg Scale 0.0211 [S1].
  - Scaling: Increasing $\eta_{decay}$ (closer to 1.0) consistently improves FPS but degrades quality metrics (PSNR/LPIPS) [S1].

**Strengths and Limitations:**
- Strengths: Significantly increases FPS (157 to 248 in [S1]) by reducing Gaussian count and average scale. Effective regularizer for controlling Gaussian sizes [S1].
- Limitations: Slightly degrades rendering quality (PSNR/LPIPS) [S1].

**When to use:**
- Use when rendering speed is a priority and a slight drop in quality is acceptable [S1].
- Use when the scene has many redundant or occluded Gaussians that can be pruned [S1].

**When not to use:**
- Use when maximum visual quality is required and performance is not a constraint [S1].

## Background
Origin: Introduced in the GRay paper (2024) [S1].
History: Scale Decay was proposed as a simple yet effective regularizer to encourage smaller Gaussians and improve pruning efficiency. It was found to be highly effective at balancing quality and speed [S1].
Usage: Used in 3D Gaussian Splatting training pipelines, particularly in variants like GRay, to optimize for real-time rendering performance [S1].

## Sources
[S1] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S2] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
