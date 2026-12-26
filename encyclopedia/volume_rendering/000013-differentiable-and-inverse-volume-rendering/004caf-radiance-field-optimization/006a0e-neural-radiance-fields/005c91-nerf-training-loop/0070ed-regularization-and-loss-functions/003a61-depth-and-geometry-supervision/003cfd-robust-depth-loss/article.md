# Robust Depth Loss


## Overview
Robust Depth Loss is a geometry supervision function designed to mitigate the degradation of extrapolation performance caused by geometry errors in pseudo-depth maps [S1]. It addresses the problem of inaccurate dense depth priors by being less sensitive to outliers than standard L2 loss, encouraging the network to terminate rays near the pseudo-depth while retaining freedom for inaccurate geometry [S1].

## How it works
**Inputs and Outputs:**
*   Input: Rendered expected depth $\hat{D}(\mathbf{r})$ along ray $\mathbf{r}$, and a pseudo-depth value $D(\mathbf{r})$ from a geometry scaffold [S1].
*   Output: Scalar loss value $\mathcal{L}_{\text{robust}}(\mathbf{r})$ [S1].

**Data Structures:**
*   $\hat{D}(\mathbf{r})$: Float32, computed as $\sum_{i=1}^N w_i t_i$ [G].
*   $D(\mathbf{r})$: Float32, the target depth value [S1].
*   $\beta$: Float32, threshold parameter [S1].

**Numbered Steps:**
1.  Compute the rendered expected depth $\hat{D}(\mathbf{r})$ for the ray [G].
2.  Retrieve the pseudo-depth target $D(\mathbf{r})$ [S1].
3.  Calculate the absolute difference $\Delta D(\mathbf{r}) = |\hat{D}(\mathbf{r}) - D(\mathbf{r})|$ [S1].
4.  If $\Delta D(\mathbf{r}) < \beta$, return $0.5 \cdot \Delta D(\mathbf{r})^2$ [S1].
5.  Otherwise, return $\beta^2 \cdot (0.5 + \log(\Delta D(\mathbf{r}) / \beta))$ [S1].

**Formula:**
The loss is defined based on the absolute depth difference $\Delta D(\mathbf{r}) = |\hat{D}(\mathbf{r}) - D(\mathbf{r})|$ [S1].
$$
\mathcal{L}_{\text{robust}}(\mathbf{r}) = 
\begin{cases} 
0.5 \Delta D(\mathbf{r})^2, & \text{if } \Delta D(\mathbf{r}) < \beta \\
\beta^2 \left(0.5 + \log \left(\frac{\Delta D(\mathbf{r})}{\beta}\right)\right), & \text{otherwise}
\end{cases}
$$

**Parameters:**
*   $\beta$: Constant threshold for the robust loss, set to $0.1$ in experiments [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** When $\Delta D(\mathbf{r})$ is very large, the logarithmic term grows slowly, preventing gradient explosion [S1].
*   **Boundaries:** The transition at $\beta$ is continuous and $C^1$ differentiable [G].
*   **Degenerate Input:** If $D(\mathbf{r})$ is invalid (e.g., infinity or NaN), the loss becomes undefined; implementations should guard against invalid pseudo-depths [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def robust_depth_loss(rendered_depth: float, pseudo_depth: float, beta: float = 0.1) -> float:
    """
    Computes the Robust Depth Loss between rendered and pseudo depth.
    
    Args:
        rendered_depth: The expected depth along the ray, sum(w_i * t_i).
        pseudo_depth: The target depth value from the geometry scaffold.
        beta: The threshold parameter, default 0.1.
        
    Returns:
        The scalar loss value.
    """
    delta_d = abs(rendered_depth - pseudo_depth)
    if delta_d < beta:
        return 0.5 * (delta_d ** 2)
    else:
        return (beta ** 2) * (0.5 + math.log(delta_d / beta))
```

## Subtopics

### Depth Noise Robustness and Supervision
This variant, associated with S-NeRF, evaluates the method's resilience to noisy depth inputs [S2, unofficial]. It involves adding random Gaussian noise to original depth map inputs and computing outlier rates using a threshold of 1 compared to original depth inputs [S2, unofficial]. The method uses a confidence strategy to locate and measure depth outliers accurately to avoid their negative influence during training [S2, unofficial]. Training with strong depth noise causes PSNR and SSIM to drop slightly by 0.05–0.5%, demonstrating robustness [S2, unofficial]. Using only sparse depth improves PSNR by 5% over RGB-only baselines but is 2% worse in PSNR and 8% worse in LPIPS than dense depth with confidence [S2, unofficial]. The method does not rely on the quality of the depth completion network (e.g., replacing NLSPN with Ku et al. or Van Gansbeke et al. yields similar rendering quality) [S2, unofficial].

## Operating characteristics
*   **Performance:** Reduces geometry error degradation in extrapolation performance compared to L2 loss when using inaccurate dense depth maps [S1].
*   **Strengths:** Less sensitive to outliers than L2 loss; gradient gradually decreases to zero for large errors, preventing the network from being pulled too far by incorrect geometry [S1].
*   **Limitations:** Requires a threshold parameter $\beta$ (typically 0.1) [S1].
*   **When to use:** When training with dense but inaccurate pseudo-depth maps (e.g., from geometry scaffolds or completion networks) [S1].

## Background
Robust Depth Loss was proposed in the context of NeRFVS (Neural Radiance Fields for Free View Synthesis via Geometry Scaffolds) [S1]. It was introduced to address the issue where optimizing NeRF with dense but inaccurate depth maps leads to geometry error degradation, which negatively impacts extrapolation performance [S1]. The method is inspired by previous works combining NeRF and geometry [S1].

## Sources
[S1] NeRFVS: Neural Radiance Fields for Free View Synthesis via Geometry Scaffolds, https://doi.org/10.1109/cvpr52729.2023.01588, fetched 2026-10-26
[S2] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
