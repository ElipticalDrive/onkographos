# Selective Gaussian Densification

Also called: Non-steady state densification

## Overview
Selective Gaussian Densification is a training strategy for 3D Gaussian Splatting that classifies primitives into "steady" and "non-steady" states to prevent redundant densification [S1]. Unlike the vanilla 3DGS approach, which relies on the magnitude of the sum of view-space position gradients, this method uses a sum-of-norms metric to accurately identify Gaussians that require structural modification, thereby reducing the total Gaussian count and improving rendering quality [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The set of 3D Gaussians $\{g_k\}$, their accumulated positional gradients, and their current scales [S1].
*   **Output:** A modified set of Gaussians where non-steady primitives are split or cloned, while steady primitives are preserved [S1].

**Data Structures:**
*   **Gaussian State:** Each Gaussian $g_k$ maintains its position $\mathbf{p}_k$, scale $\mathbf{S}_k$, opacity $\alpha_k$, and an accumulated gradient metric [S1].
*   **Gradient Metric:** Instead of storing the raw vector sum, the method computes a scalar conflict magnitude $S_g$ for each Gaussian [S1].

**Step-by-Step Procedure:**

1.  **Gradient Accumulation:** During the differentiable rendering pass, for each Gaussian $g_k$ covering a set of pixels $M$, accumulate the norm of the view-space position gradient for each pixel $I \in M$ [S1].
2.  **Compute Conflict Magnitude ($S_g$):** Calculate the sum of these norms and normalize by the number of covered pixels to determine the internal conflict magnitude [S1]:
    $$
    S_g = \frac{1}{|M|} \sum_{I \in M} \left\| \nabla_{\mathbf{p}} I \right\|
    $$
    Where:
    *   $|M|$ is the number of pixels covered by the Gaussian [S1].
    *   $\nabla_{\mathbf{p}} I$ is the gradient of the pixel color with respect to the Gaussian's position [S1].
    *   $\left\| \cdot \right\|$ denotes the Euclidean norm [S1].
3.  **State Classification:** Compare $S_g$ against the steady-state threshold $\tau_s$ [S1]:
    *   If $S_g > \tau_s$, the Gaussian is classified as **non-steady** [S1].
    *   If $S_g \le \tau_s$, the Gaussian is classified as **steady** [S1].
4.  **Selective Densification:** Only process Gaussians classified as **non-steady** [S1]:
    *   **Split:** If the Gaussian's scale is large (above a predefined size threshold, consistent with vanilla 3DGS heuristics), split it into two smaller Gaussians to capture finer details [S1].
    *   **Clone:** If the Gaussian's scale is small (below the size threshold), clone it along the positional gradient direction to cover under-reconstructed areas [S1].
5.  **Preservation:** Gaussians classified as **steady** are not densified, preserving converged representations and avoiding the creation of redundant primitives [S1].

**Parameters:**
*   $\tau_s$: The threshold to divide steady and non-steady states. Typical value: $0.0007$ [S1].
*   Scale Thresholds: Identical to vanilla 3DGS (e.g., min/max scale limits for splitting vs. cloning) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def selective_densification(gaussians, tau_s=0.0007, scale_threshold=0.01):
    """
    Perform selective densification on a list of Gaussian primitives.
    gaussians: List of objects with attributes: covered_pixels (list), 
               grad_norms (list of floats), scale (float), position (vec3), opacity (float).
    """
    new_gaussians = []
    to_densify = []
    
    for g in gaussians:
        if len(g.covered_pixels) == 0:
            new_gaussians.append(g)
            continue
            
        # Step 1 & 2: Compute scalar conflict magnitude S_g
        sum_norms = sum(g.grad_norms)
        s_g = sum_norms / len(g.covered_pixels)
        
        # Step 3: State Classification
        if s_g > tau_s:
            to_densify.append(g)
        else:
            new_gaussians.append(g)
            
    # Step 4: Selective Densification
    for g in to_densify:
        if g.scale > scale_threshold:
            # Split: reduce scale, offset positions along random directions [G]
            new_scale = g.scale * 0.5
            v = normalize(random_vector())
            p1 = g.position + new_scale * v
            p2 = g.position - new_scale * v
            new_gaussians.append(Gaussian(p1, new_scale, g.opacity, g.grad_norms))
            new_gaussians.append(Gaussian(p2, new_scale, g.opacity, g.grad_norms))
        else:
            # Clone: copy scale, shift position along gradient direction [G]
            shift_dir = normalize(sum(g.grad_norms, axis=0))
            p_new = g.position + g.scale * 0.5 * shift_dir
            new_gaussians.append(Gaussian(p_new, g.scale, g.opacity, g.grad_norms))
            
    return new_gaussians

class Gaussian:
    def __init__(self, position, scale, opacity, grad_norms):
        self.position = position
        self.scale = scale
        self.opacity = opacity
        self.grad_norms = grad_norms
```

**Edge Cases and Pitfalls:**
*   **Vanilla 3DGS Failure Mode:** The vanilla method uses the magnitude of the *sum* of gradients ($\|\sum \nabla_{\mathbf{p}} I\|$) [S1]. This fails because a Gaussian can have a near-zero sum gradient (appearing steady due to cancellation) while having large individual pixel gradients (non-steady), leading to under-densification [S1]. Conversely, a low threshold can cause over-densification of steady Gaussians [S1].
*   **Redundancy in Splitting:** Even with selective densification, splitting generates new Gaussians via scaled random Gaussian distribution, which can still produce redundant primitives [S1]. This is typically addressed by combining this method with Gaussian Pruning [S1].

## Operating characteristics
*   **Performance:** Reduces total Gaussian count, which lowers peak GPU memory overhead, reduces storage size, and accelerates both training and rendering speeds [S1].
*   **Quality:** Improves rendering quality (SSIM, PSNR) by preventing the degradation caused by splitting already converged steady-state Gaussians [S1].
*   **Scalability:** More friendly to large-scale, high-resolution scene representation due to reduced computational pressure [S1].
*   **Limitations:** Requires accurate gradient accumulation per pixel; does not inherently solve redundancy from split position sampling without complementary pruning [S1].

## Background
Selective Gaussian Densification was introduced in **EfficientGS** (2025) as a core component of a method designed to streamline Gaussian Splatting for large-scale high-resolution scene representation [S1]. It addresses the inefficiencies of the original 3DGS densification heuristic by redefining the convergence criterion from a vector sum to a sum-of-norms metric [S1].

## Sources
[S1] EfficientGS: Streamlining Gaussian Splatting for Large-Scale High-Resolution Scene Representation, https://doi.org/10.1109/mmul.2025.3543224, fetched 2026-10-30
