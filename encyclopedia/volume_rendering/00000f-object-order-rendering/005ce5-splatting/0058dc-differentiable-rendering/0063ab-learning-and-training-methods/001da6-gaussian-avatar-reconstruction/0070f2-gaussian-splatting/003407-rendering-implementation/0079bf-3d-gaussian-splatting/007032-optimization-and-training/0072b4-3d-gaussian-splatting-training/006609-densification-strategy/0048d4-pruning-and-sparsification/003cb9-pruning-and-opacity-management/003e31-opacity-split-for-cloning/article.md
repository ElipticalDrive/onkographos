# Opacity Split for Cloning

Also called: Cloning Strategy for Gaussian Splatting, Revising Densification Opacity Initialization

## Overview
Opacity Split for Cloning is a method to initialize the opacity of cloned 3D Gaussians during densification to maintain transmittance consistency, ensuring that the rasterization outcome remains unchanged before and after the split [S1, S2]. It solves the problem where standard cloning (where children inherit the parent's opacity) artificially increases the total transmittance attenuation, causing subsequent Gaussians in the alpha-compositing order to have reduced impact [S2]. It sets itself apart from simple inheritance by analytically deriving opacity values that preserve the integrated intensity and transmittance of the primitive [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A selected parent Gaussian $g_{old}$ with current opacity $o_{old}$, covariance $\Sigma_{old}$, and central color $C_{old}$ [S1, S2]. The target total number of Gaussians after splitting, $N$ [S1, S2].
*   **Output:** A new set of $N$ Gaussian primitives $\mathcal{G}_{new}$ replacing the parent, with updated opacities $o_{new}$, covariances $\Sigma_{new}$, and colors $C_{new}$ [S1, S2].

**Data Structures:**
The implementation operates on the standard 3D Gaussian Splatting primitive structure [G]:
*   `mean`: 3D vector $\mu \in \mathbb{R}^3$.
*   `covariance`: 3x3 symmetric matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (or its Cholesky factorization/rotation/scale representation) [G].
*   `opacity`: Scalar $\alpha \in [0, 1]$ [G].
*   `color`: 3D vector $\mathbf{C} \in \mathbb{R}^3$ (or spherical harmonic coefficients) [G].

**Steps:**
1.  **Clone Geometry and Color:** For each parent Gaussian $g_{old}$ with mean $\mu_{old}$, covariance $\Sigma_{old}$, and color $C_{old}$, create $N$ new Gaussians [S1].
    *   Set the mean of each clone identical to the parent: $\mu_{new} = \mu_{old}$ [S1].
    *   Set the color of each clone identical to the parent: $C_{new}(\mu) = C_{old}(\mu)$ [S1].
    *   Set the covariance of each clone equal to the parent's $\Sigma_{old}$ initially [S1].

2.  **Calculate New Opacity:** Determine the new opacity $o_{new}$ for the parent and all $N$ clones [S1, S2].
    *   **Strategy A (Equal Split):** Used when splitting into a parent and one child ($N=2$) to keep transmittance $t_k$ approximately constant [S2].
        $$ o_{new} = 1 - \sqrt{1 - o_{old}} $$
        Here, $o_{old}$ is the parent's opacity before cloning, and $o_{new}$ is the opacity assigned to both the parent and the single clone child [S2].
    *   **Strategy B (N-Clone Generalization):** Used when cloning into $N$ copies to preserve rasterization intensity at the center $\mu$ [S1].
        $$ (1 - o_{new})^N = 1 - o_{old} $$
        Solving for $o_{new}$:
        $$ o_{new} = 1 - (1 - o_{old})^{1/N} $$
        Here, $o_{new}$ is the opacity of each of the $N$ cloned Gaussians, and $o_{old}$ is the opacity of the original Gaussian [S1].

3.  **Assign Opacity:** Set the opacity of the original parent Gaussian and all $N$ new clone Gaussians to $o_{new}$ [S1, S2].

4.  **Covariance Adjustment (Optional/Advanced):** If strict preservation of rasterization is required beyond the center point, the covariance $\Sigma$ must be altered because Gaussians are not point sources [S1]. The objective is to minimize the error of integrated 1D slices passing through the Gaussian centers:
    $$ \text{minimize } \left\| \int_{-\infty}^{\infty} \mathbf{C}^{new}(x) dx - \int_{-\infty}^{\infty} \mathbf{C}^{old}(x) dx \right\|_2^2, \quad \forall \mathcal{S} $$
    where $\mathcal{S}$ represents arbitrary slices and $x = S(x)$ denotes points along the slice [S1]. This avoids the complex analytical form of minimizing the full 3D mean squared error integral [S1]. In many practical implementations, simply splitting opacity is sufficient for densification stability, and covariance scaling is handled by the standard densification scale reduction [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Gaussian:
    """Minimal primitive structure for 3D Gaussian Splatting."""
    def __init__(self, mean, covariance, color, opacity):
        self.mean = mean
        self.covariance = covariance
        self.color = color
        self.opacity = opacity

def clone_gaussian_with_opacity_split(gaussian, num_total):
    """
    Clones a 3D Gaussian, splitting its opacity to maintain transmittance consistency.
    
    Args:
        gaussian: Gaussian object with attributes .opacity (float), .mean (vec3), 
                  .covariance (mat3), .color (vec3).
        num_total: Integer N, the total number of Gaussians after splitting 
                   (parent + children).
    
    Returns:
        list: A list of N new Gaussian objects replacing the original.
    """
    o_old = gaussian.opacity
    
    # Calculate new opacity using Strategy B (General N-clone)
    # Formula: o_new = 1 - (1 - o_old)^(1/N)
    # If using Strategy A (N=2), this formula yields o_new = 1 - sqrt(1 - o_old)
    o_new = 1.0 - (1.0 - o_old) ** (1.0 / num_total)
    
    new_gaussians = []
    
    for _ in range(num_total):
        new_g = Gaussian(
            mean=gaussian.mean.copy(),
            covariance=gaussian.covariance.copy(),
            color=gaussian.color.copy(),
            opacity=o_new
        )
        new_gaussians.append(new_g)
        
    return new_gaussians
```

**Parameters:**
*   $N$: Total number of Gaussians after splitting. $N=2$ corresponds to splitting a Gaussian into a parent and one child [S2].
*   $o_{old}$: Current opacity of the parent Gaussian.

**Edge Cases and Pitfalls:**
*   **Point Source Assumption:** Equation $(1 - o^{new})^N = 1 - o^{old}$ preserves rasterization *only* at the center $\mu$ [S1]. It does not preserve the full 3D integral [S1]. Since Gaussians are not point sources, the covariance $\Sigma$ must also be altered to guarantee minimal impact on the full rasterization outcome [S1].
*   **Transmittance Bias:** If the cloned child inherits the parent's opacity without splitting (standard 3DGS behavior), the combined transmittance of the parent and child becomes lower than the parent's original transmittance. This biases the alpha-compositing process, reducing the impact of any subsequent Gaussians in the blending order [S2].
*   **Precision:** For very small $o_{old}$, $(1 - o_{old})^{1/N}$ may suffer from floating-point precision issues. Ensure stable computation of the root [G].

**Subtopics:**
*   [GES Optimization Strategy](4697-ges-optimization-strategy.md): Modifies densification criteria based on pixel influence. Not given in the sources.
*   [Temporal Sensitivity Pruning](6350-temporal-sensitivity-pruning.md): Prunes Gaussians based on temporal instability in dynamic scenes. Not given in the sources.
*   [GRay Optimization Settings](10037-gray-optimization-settings.md): Adjusts optimization hyperparameters for ray-based rendering contexts. Not given in the sources.
*   [Opacity Reset & Densification Trigger](10759-opacity-reset-densification-trigger.md): Resets opacity to a default value upon densification rather than splitting. Not given in the sources.
*   [Spatially Constrained Optimization](13691-spatially-constrained-optimization.md): Constrains optimization of positions and scales to specific spatial regions. Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Prevents the artificial attenuation of transmittance during densification, leading to more stable training and better reconstruction quality in high-gradient regions [S2].
*   **Limitations:** Does not fully preserve the 3D rasterization integral without additional covariance adjustments [S1].
*   **When to use:** During the densification phase of 3D Gaussian Splatting training when splitting Gaussians to increase detail [S1, S2].
*   **When not to use:** During final inference or post-processing where the scene is static and no further densification is needed [G].

## Background
The method originates from the need to improve the stability of 3D Gaussian Splatting densification [S1, S2]. Standard 3D Gaussian Splatting inherits opacity, which causes transmittance bias [S2]. Bulo et al. (2024) proposed the equal split opacity initialization ($N=2$) to counteract this bias [S2]. Later, the MCMC-based formulation (3D Gaussian Splatting as Markov Chain Monte Carlo) generalized this to $N$ clones, deriving the opacity relationship $(1 - o^{new})^N = 1 - o^{old}$ to minimize rasterization difference [S1].

## Sources
[S1] 3D Gaussian Splatting as Markov Chain Monte Carlo, https://ubc-vision.github.io/3dgs-mcmc/, fetched 2026-10-26
[S2] Improving Adaptive Density Control for 3D Gaussian Splatting, https://doi.org/10.5220/0013308500003912, fetched 2026-10-30
