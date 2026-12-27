# 3D Difference-of-Gaussians (3D-DoG)

Also called: 3D Difference-of-Gaussians (3D-DoG) primitive, 3D-DoG

## Overview
3D Difference-of-Gaussians (3D-DoG) is a volumetric primitive variant designed to enhance the representation of fine geometric details and edges in compact 3D Gaussian Splatting models [S1]. It solves the limitation of standard smooth Gaussian kernels, which struggle to capture high-frequency details when the number of primitives is aggressively reduced [S1]. Unlike standard 3D Gaussians that only contribute positive density, the 3D-DoG models both positive and negative spatial responses, allowing it to implement color subtraction in $\alpha$-blending to sharpen boundaries [S1].

## How it works
The 3D-DoG primitive is defined as the difference between a primary Gaussian $G(\mathbf{x})$ and a pseudo-Gaussian $G_p(\mathbf{x})$ [S1]. The primary Gaussian retains standard parameters, while the pseudo-Gaussian shares the same center coordinates but has modified opacity and scale parameters [S1].

### Inputs and Outputs
*   **Input:** The parameters of the primary 3D Gaussian $\mathbf{G}$ (center $\mathbf{c}$, scale $\mathbf{s}$, opacity $\alpha$, color $\mathbf{c}_{color}$) and four new learnable parameters for the pseudo-Gaussian [S1].
*   **Output:** A composite primitive that renders with a positive-density lobe and a negative-density ring, effectively subtracting color from overlapping regions to enhance contrast [S1].

### Data Structures
The 3D-DoG primitive extends the standard 3D Gaussian parameter set with four additional learnable parameters per primitive [S1]:
1.  Opacity factor: $f_\alpha$
2.  Scaling factors: $f_{xs}, f_{ys}, f_{zs}$
These parameters are typically initialized to values less than 1.0 [S1].

### Formulas
The 3D-DoG primitive $\text{DoG}(\mathbf{x})$ is calculated as [S1]:

$$
\text{DoG}(\mathbf{x}) = G(\mathbf{x}) - G_p(\mathbf{x})
$$

Where $G(\mathbf{x})$ is the primary Gaussian and $G_p(\mathbf{x})$ is the pseudo-Gaussian [S1].

The pseudo-Gaussian $G_p(\mathbf{x})$ shares the same center coordinates as $G(\mathbf{x})$ and all other parameters except for opacity and scales [S1].

The scaling matrix $\mathbf{S}_p$ is calculated by multiplying the primary Gaussian's scaling matrix by the transpose of the pseudo-Gaussian's scaling factors matrix [S1]:

$$
\mathbf{S}_p = \begin{bmatrix} s_x & 0 & 0 \\ 0 & s_y & 0 \\ 0 & 0 & s_z \end{bmatrix} \cdot \begin{bmatrix} f_{xs} & 0 & 0 \\ 0 & f_{ys} & 0 \\ 0 & 0 & f_{zs} \end{bmatrix}^T
$$

Since the scaling factors matrix is diagonal, the transpose operation does not change the matrix structure, but the formula explicitly denotes the element-wise product of the primary scales and the factors [S1].

The opacity $\alpha_p$ of the pseudo-Gaussian is calculated as [S1]:

$$
\alpha_p = f_\alpha \cdot \alpha
$$

Where $\alpha$ is the opacity of the primary Gaussian [S1].

### Parameters
*   $f_\alpha$: Opacity factor for the pseudo-Gaussian. Set to values less than 1.0 [S1].
*   $f_{xs}, f_{ys}, f_{zs}$: Scaling factors for the pseudo-Gaussian. Set to values less than 1.0 [S1].
*   These four parameters are learnable during optimization [S1].

### Steps
1.  **Pruning Phase:** Perform standard 3D Gaussian densification and pruning. The 3D-DoG is not introduced during initial densification [S1].
2.  **Activation:** After the pruning process finishes, activate 3D-DoG primitives in the compact model [S1]. This is done by enabling the parameters $[f_{xs}, f_{ys}, f_{zs}]$ and $\alpha_p$ for all primitives [S1].
3.  **Optimization:** Continue training with the same loss functions. The primary Gaussian and pseudo-Gaussian parameters are jointly optimized [S1].
4.  **Density Control:** Evaluate $\alpha_p$ across all primitives to identify those with the lowest values, which indicate marginal impact of the pseudo-Gaussian representation [S1].
5.  **Degeneration:** If $\alpha_p$ falls below a predefined threshold (or reaches 0), the 3D-DoG degenerates into a standard 3D Gaussian, as the negative component vanishes [S1].
6.  **Proportion Optimization:** Optimize the overall proportion of 3D-DoG primitives in the point cloud after pruning [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Gaussian3DDoG:
    def __init__(self, center, rotation, scale, opacity, color, f_alpha, f_xs, f_ys, f_zs):
        self.center = center
        self.rotation = rotation
        self.scale = scale
        self.opacity = opacity
        self.color = color
        self.f_alpha = f_alpha
        self.f_xs = f_xs
        self.f_ys = f_ys
        self.f_zs = f_zs
        # Pseudo-Gaussian shares center and rotation with primary
        self.pseudo_center = center
        self.pseudo_rotation = rotation
        # Sp = diag(sx, sy, sz) * diag(fxs, fys, fzs)^T
        self.pseudo_scale = (scale[0] * f_xs, scale[1] * f_ys, scale[2] * f_zs)
        # alpha_p = f_alpha * alpha
        self.pseudo_opacity = f_alpha * opacity

    def evaluate(self, x):
        """Evaluate the 3D-DoG primitive at point x. DoG(x) = G(x) - Gp(x) [S1]."""
        # Evaluate primary Gaussian G(x) using standard 3DGS rasterization math [G]
        g_primary_alpha, g_primary_color = self._standard_gaussian_eval(
            x, self.center, self.rotation, self.scale, self.opacity, self.color
        )
        # Evaluate pseudo-Gaussian Gp(x) with modified scale and opacity [S1]
        g_pseudo_alpha, g_pseudo_color = self._standard_gaussian_eval(
            x, self.pseudo_center, self.pseudo_rotation, self.pseudo_scale, self.pseudo_opacity, self.color
        )
        # Subtract pseudo-Gaussian contribution to implement color subtraction in alpha-blending [S1]
        return (g_primary_alpha - g_pseudo_alpha, g_primary_color - g_pseudo_color)

    def _standard_gaussian_eval(self, x, center, rotation, scale, opacity, color):
        """Compute standard 3D Gaussian density and color contribution at x [G]."""
        # Covariance transformation, Mahalanobis distance, and alpha blending [G]
        # Returns (alpha, color_contribution)
        # Standard implementation details omitted [G]
        return 0.0, color
```

### Edge Cases and Pitfalls
*   **Degeneration:** When $\alpha_p = 0$, the 3D-DoG becomes equivalent to a standard 3D Gaussian [S1]. The renderer should skip negative component computation for this state [G].
*   **Negative Density:** The negative-density component implements color subtraction in $\alpha$-blending [S1]. The rendering pipeline must support negative opacity contributions or subtract colors during compositing [G].
*   **Activation Timing:** 3D-DoG is only introduced after the pruning phase, not during initial densification [S1]. Activating it too early may destabilize training [G].
*   **Computational Overhead:** 3D-DoG introduces additional computational overhead compared to standard Gaussians [S1]. It is recommended for compact models where sharper details outweigh the cost [G].

## Operating characteristics
*   **Time Complexity:** Increases per-primitive rendering cost due to the evaluation of two Gaussians (primary and pseudo) and their subtraction [S1].
*   **Memory Complexity:** Adds 4 learnable parameters ($f_\alpha, f_{xs}, f_{ys}, f_{zs}$) per primitive [S1].
*   **Performance:** Improves reconstruction quality for fine details and edges in compact models [S1]. It allows sharper structures to be preserved under aggressive pruning [S1].
*   **Strengths:** Enhances boundary and texture representation; more responsive to fine geometric details than standard Gaussians [S1].
*   **Limitations:** Higher computational cost; not beneficial for smooth regions where standard Gaussians suffice; requires careful tuning of the pruning schedule to activate at the right time [S1].
*   **When to use:** In compact 3D Gaussian Splatting models where memory is constrained but high-frequency detail preservation is critical [S1].
*   **When not to use:** Only introduced in compact models after the pruning phase, as it is not designed for initial training or non-pruned configurations [S1].

## Background
The 3D Difference-of-Gaussians (3D-DoG) primitive was introduced in the paper "Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives" [S1]. It addresses the limitations of compact 3D Gaussian Splatting, where standard smooth Gaussian kernels fail to capture fine details after aggressive pruning [S1]. The method is part of a broader framework that includes a Reconstruction-aware Pruning Scheduler (RPS) and Spatio-spectral Pruning Score (SPS) [S1].

## Sources
[S1] Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives, https://doi.org/10.48550/arXiv.2602.24136, fetched 2026-10-29
