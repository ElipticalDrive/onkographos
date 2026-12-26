# Contribution-Based Normalization

Also called: Average Contribution Normalization, contribution-weighted densification, mean contribution normalization

## Overview
Contribution-Based Normalization is a densification criterion for 3D Gaussian Splatting that normalizes the accumulated photometric gradient by the Gaussian's average rendering contribution across views, rather than by the raw number of visible views or pixels [S1, unofficial]. It solves the problem of occlusion-induced bias where standard view-count normalization stalls densification for Gaussians that are frequently occluded but still require refinement in visible regions [S1, unofficial]. Unlike its sibling [Screen-Space Gradient Densification Criterion](5303-screen-space-gradient-densification-criterion.md), this method scales the gradient signal by the mean blending weight $\bar{w}_i$, ensuring that the densification score reflects the actual influence of the Gaussian on the image rather than its geometric footprint or visibility count [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** For each Gaussian $i$, the accumulated gradient vector $\mathbf{g}_i$ over all training views, and the set of per-pixel contribution weights $w_{i,p}$ for all pixels $p$ where the Gaussian contributes to the final color [S1, unofficial].
*   **Output:** A scalar densification score $\gamma_i$. If $\gamma_i$ exceeds a threshold $\tau$, the Gaussian is split or cloned [S1, unofficial].

**Data Structures:**
*   **Accumulated Gradient $\mathbf{g}_i$:** A 2D vector $(g_{i,x}, g_{i,y})$ storing the sum of gradients with respect to the projected screen-space mean $\mu_i$ across all views [S1, unofficial].
*   **Contribution Weights $w_{i,p}$:** A scalar value per pixel $p$ in the view, defined as $w_{i,p} = \alpha_{i,p} T_{i,p}$, where $\alpha_{i,p}$ is the Gaussian's opacity at pixel $p$ and $T_{i,p}$ is the transmittance reaching the Gaussian [S1, unofficial].

**Formulas:**
1.  **Projected Footprint:** The unnormalized Gaussian kernel at pixel $p$ is:
    $$ G_{i,p} = \exp\left(-\frac{1}{2} (p - \mu_i)^T \Sigma_i^{-1} (p - \mu_i)\right) $$
    where $\mu_i$ is the projected screen-space mean and $\Sigma_i$ is the projected 2D covariance matrix [S1, unofficial].

2.  **Per-Pixel Gradient Component:** The gradient contribution for the x-component (y is analogous) at pixel $p$ in a specific view is:
    $$ g_{i,x,p} = \frac{\partial L_p}{\partial C_p} \cdot (c_i - A_{i,p}) \cdot w_{i,p} \cdot \frac{\partial \ln(G_{i,p})}{\partial \mu_{i,x}} $$
    where:
    *   $\frac{\partial L_p}{\partial C_p}$ is the photometric error gradient at pixel $p$ [S1, unofficial].
    *   $(c_i - A_{i,p})$ is the contrast term [S1, unofficial].
    *   $w_{i,p} = \alpha_{i,p} T_{i,p}$ is the contribution weight [S1, unofficial].
    *   $\frac{\partial \ln(G_{i,p})}{\partial \mu_{i,x}}$ is the geometric steering term, derived from the Gaussian's shape [S1, unofficial].

3.  **Accumulated Gradient:** The total gradient for Gaussian $i$ in a view is the sum over all pixels $p$:
    $$ \mathbf{g}_{i,v} = \sum_p \mathbf{g}_{i,p} $$
    The criterion uses the accumulated gradient magnitude $\|\mathbf{g}_i\|$ [S1, unofficial].

4.  **Mean Contribution:** The normalizer is the average contribution weight across all pixels $p$ that the Gaussian contributes to in a view:
    $$ \bar{w}_i = \frac{1}{N_i} \sum_p w_{i,p} $$
    where $N_i$ is the number of pixels $i$ contributes to in view $v$ [S1, unofficial].
    The full criterion accumulates these per-view means over all views and adds a $+1$ floor [S1, unofficial]. The per-view mean is footprint-free, avoiding the pixel-count dependence of the per-view total [S1, unofficial].

5.  **Densification Score:** The final criterion score $\gamma_i$ is:
    $$ \gamma_i = \frac{\|\mathbf{g}_i\|}{1 + \sum_v \bar{w}_i} $$
    The $+1$ in the denominator prevents division by zero and bounds the score for Gaussians with negligible contribution [S1, unofficial].

**Parameters:**
*   **Threshold $\tau$:** A scalar value used to trigger densification. Typical values are $0.002$ (default, improves metrics but increases count) and $0.003$ (reduces count while retaining gains). Values $> 0.004$ lead to under-densification [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_contribution_normalization_score(gaussian, views):
    """
    Computes the contribution-based normalization score for a single Gaussian.
    
    Args:
        gaussian: Object containing projected mean mu_i, covariance Sigma_i, 
                  base opacity, and color c_i.
        views: List of view objects, each containing camera projection info 
               and pre-computed transmittance T for the Gaussian.
               
    Returns:
        score: The densification criterion value.
    """
    accumulated_gradient = np.zeros(2) # [x, y] components
    total_mean_contribution = 0.0
    
    for view in views:
        # [G] Standard pinhole camera projection of 3D mean and covariance to 2D screen space
        mu_2d = view.project_mean(gaussian.mu_3d)
        J = view.jacobian(gaussian.mu_3d)
        Sigma_2d = J @ gaussian.Sigma_3d @ J.T
        
        # [G] Rasterizer returns pixels p where the Gaussian's footprint is non-negligible
        contributing_pixels = view.rasterize_footprint(gaussian, mu_2d, Sigma_2d)
        
        view_gradient = np.zeros(2)
        sum_weights = 0.0
        N_i = 0
        
        for p in contributing_pixels:
            # Compute Gaussian kernel value G_i,p
            diff = p - mu_2d
            exponent = -0.5 * diff.dot(np.linalg.inv(Sigma_2d).dot(diff))
            G_ip = np.exp(exponent)
            
            # [G] Standard 3DGS alpha calculation from footprint and base opacity
            alpha_ip = 1.0 - np.exp(-gaussian.opacity * G_ip)
            
            # [G] Transmittance reaching this Gaussian at pixel p
            T_ip = view.transmittance_at_pixel(p, gaussian)
            w_ip = alpha_ip * T_ip
            
            # Compute geometric steering term: d(ln(G))/d(mu) = Sigma^-1 (p - mu)
            steering = np.linalg.inv(Sigma_2d).dot(diff)
            
            # [G] Rasterization outputs: loss gradient w.r.t final pixel color, 
            # and accumulated color from previous Gaussians
            dL_dC = view.loss_gradient[p]
            A_ip = view.accumulated_color_before[p]
            
            contrast = gaussian.color - A_ip
            
            # Gradient component for this pixel: scalar * vector * scalar * vector
            pixel_grad = dL_dC * contrast * w_ip * steering
            
            view_gradient += pixel_grad
            
            sum_weights += w_ip
            N_i += 1
            
        # Compute mean contribution for this view
        if N_i > 0:
            mean_w_view = sum_weights / N_i
        else:
            mean_w_view = 0.0
            
        total_mean_contribution += mean_w_view
        accumulated_gradient += view_gradient
        
    # Compute final score
    grad_norm = np.linalg.norm(accumulated_gradient)
    score = grad_norm / (1.0 + total_mean_contribution)
    
    return score
```

**Edge Cases and Pitfalls:**
*   **Threshold $\tau$:** A scalar value used to trigger densification. Typical values are $0.002$ (default, improves metrics but increases count) and $0.003$ (reduces count while retaining gains). Values $> 0.004$ lead to under-densification [S1, unofficial].
*   **Cloning Over-densification:** The clone operation (creating a new Gaussian at the same position) can cause catastrophic over-densification and inflated counts without quality improvement. Mitigation: Disable cloning by overriding the scene extent or forcing split-only densification [S1, unofficial].
*   **Occlusion Bias:** Normalizing by raw view count $M$ (as in standard 3DGS) includes occluded views where the gradient is zero, dragging down the average and stalling densification. This method avoids that by using contribution [S1, unofficial].
*   **Footprint Bias:** Using the per-view total weight $\sum_p w_{i,p}$ as the normalizer reintroduces pixel-count dependence, as larger footprints accumulate more weight. The mean contribution $\bar{w}_i$ is footprint-free [S1, unofficial].

## Subtopics

### Per-view Normalizer
A variant that scales both the gradient sum and the weight sum by the number of rendered views $N_i$ to compute the densification score [S1, unofficial].
**Formula:**
$$ \gamma_i^{\text{per-view}} = \frac{\sum_v \|\mathbf{g}_{i,v}\|/N_i}{1 + \sum_v \bar{w}_{i,v}/N_i} $$
**Comparison:** Produces reconstruction quality similar to the baseline normalizer but requires approximately 1.4× more Gaussians to reach the same operating point [S1, unofficial].

### Sum-Allocation Normalizer
A variant that replaces the per-view mean with the per-view total weight $W_{i,v} = \sum_p w_{i,p}$ in the denominator [S1, unofficial].
**Formula:**
$$ \gamma_i^{\text{sum-alloc}} = \frac{\sum_v \|\mathbf{g}_{i,v}\|}{1 + \sum_v W_{i,v}} $$
**Comparison:** This places the denominator on a different scale and explicitly reintroduces footprint dependence, leading to instability or divergence on large scenes compared to the mean contribution variant [S1, unofficial].

## Operating characteristics
*   **Performance:** On occlusion-heavy scenes (e.g., Zip-NeRF), this method outperforms standard baselines (like StopThePop) on all image-quality metrics, reducing LPIPS by up to 12% [S1, unofficial]. It keeps the Gaussian count bounded under long training schedules where other criteria diverge [S1, unofficial].
*   **Scaling:** On smaller benchmarks (Mip-NeRF360), it improves metrics at the cost of increased Gaussian count (1.8× on 2DGS, 2.4× on 3DGS at threshold 0.002) [S1, unofficial]. Raising the threshold to 0.003 reduces the count closer to baseline levels while retaining gains [S1, unofficial].
*   **Strengths:** Robust to occlusion; prevents bias toward large footprints; generalizes to 2DGS and 3DGS renderers [S1, unofficial].
*   **Limitations:** Requires careful threshold tuning; prone to over-densification if cloning is not suppressed; higher Gaussian counts than some baseline methods at default thresholds [S1, unofficial].

## Background
Originated in the paper "Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting" [S1, unofficial]. The method was developed to address the limitations of view-count normalization in the presence of occlusions, which is common in complex scenes [S1, unofficial]. It builds on the observation that the gradient signal is intrinsically contribution-weighted, making the mean contribution a natural normalizer [S1, unofficial]. The method has been ported and validated on 2DGS and 3DGS frameworks, demonstrating its generalizability beyond the original StopThePop baseline [S1, unofficial].

## Sources
[S1] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
