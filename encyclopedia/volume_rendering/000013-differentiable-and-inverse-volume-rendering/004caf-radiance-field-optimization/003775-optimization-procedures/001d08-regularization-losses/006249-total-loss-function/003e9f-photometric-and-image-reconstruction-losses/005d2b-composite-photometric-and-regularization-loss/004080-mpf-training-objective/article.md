# MPF Training Objective

Also called: MPF Loss, Metric-Phase Field Training Loss

## Overview
The MPF Training Objective is a composite loss function combining photometric supervision with MPF-specific geometric regularizers (near-surface, free-space, and optional silhouette) to optimize network parameters and the sharpness parameter $s$ [S1, unofficial]. It distinguishes itself from its parent, the [Composite Photometric and Regularization Loss](9355-composite-photometric-and-regularization-loss.md), by explicitly enforcing metric-phase decomposition constraints (gradient alignment, anchor, and free-space Eikonal) required for stable signed distance field learning in light field networks [S1, unofficial]. Unlike the original MPF framework designed for point cloud reconstruction, it uses rendering weights as soft indicators for multi-view image reconstruction where ground truth 3D is unavailable [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Set of camera rays $\mathcal{R}$ sampled from training images; ground truth colors $C^*(\mathbf{r})$; optional ground truth masks $A^*(\mathbf{r})$; network parameters including phase branch $\theta$, metric branch $r$, and composite field $\phi$; rendering weights $w_i$ and accumulated opacity $\widehat{A}(\mathbf{r})$; sharpness parameter $s$ [S1, unofficial].
*   **Outputs:** Scalar loss value $\mathcal{L}$ used for backpropagation [S1, unofficial].

**Data Structures:**
*   **Rays:** Each ray $\mathbf{r}$ is defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, unofficial].
*   **Samples:** Along each ray, $n$ samples are taken at depths $t_i$ [S1, unofficial].
*   **Fields:** $\phi(\mathbf{x})$ (composite), $\theta(\mathbf{x})$ (phase), $r(\mathbf{x})$ (metric) [S1, unofficial].
*   **Weights:** $w_i$ are the standard volume rendering weights for sample $i$ on ray $\mathbf{r}$ [S1, unofficial].

**Initialization [G]:**
The phase branch $\theta$ (and thus $\phi$) is initialized to approximate the signed distance of a coarse sphere enclosing the scene. The metric branch $r$ is initialized as a nonnegative, distance-like field (e.g., proportional to $|\theta|$) to ensure stable zero crossings at the start of training [S1, unofficial].

**Step-by-Step Method:**

1.  **Compute Rendering Weights:** For each ray $\mathbf{r} \in \mathcal{R}$ and sample $i \in \{1, \dots, n\}$, compute the rendering weight $w_i$ using the standard volume rendering accumulation with sharpness parameter $s$ [S1, unofficial].
2.  **Compute Free-Space Weights:** For each sample, compute the free-space weight indicator:
    $$ w_i^{\text{free}} = 1 - \exp(-100 |r(\mathbf{r}(t_i))|) $$
    This accounts for occluded surfaces by assigning higher weight to samples with low metric field values [S1, unofficial].
3.  **Compute Photometric Loss:** Calculate the $\ell_1$ difference between rendered color $\widehat{C}(\mathbf{r})$ and ground truth $C^*(\mathbf{r})$:
    $$ \mathcal{L}_{\text{rgb}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\widehat{C}(\mathbf{r}) - C^*(\mathbf{r})\|_1 $$ [S1, unofficial].
4.  **Compute Near-Surface Regularizers:** Apply the following losses weighted by $w_i$ to samples near the surface:
    *   **Surface Eikonal Loss:** Encourages unit gradients for $\phi$ and $\theta$:
        $$ \mathcal{L}_{\text{surf}} = \frac{1}{|\mathcal{R}| n} \sum_{\mathbf{r} \in \mathcal{R}} \sum_{i=1}^n w_i \left( (\|\nabla \phi(\mathbf{r}(t_i))\|_2 - 1)^2 + (\|\nabla \theta(\mathbf{r}(t_i))\|_2 - 1)^2 \right) $$ [S1, unofficial].
    *   **Gradient Alignment Loss:** Aligns normalized gradients of $r$ and $\theta$ to prevent degenerate decompositions:
        $$ \mathcal{L}_{\text{align}} = \frac{1}{|\mathcal{R}| n} \sum_{\mathbf{r} \in \mathcal{R}} \sum_{i=1}^n w_i \left( 1 - \langle \widehat{\nabla} r_i, \widehat{\nabla} \theta_i \rangle^2 \right) $$
        where $\widehat{\nabla} r_i = \frac{\nabla r(\mathbf{r}(t_i))}{\|\nabla r(\mathbf{r}(t_i))\|_2 + \epsilon}$ and $\widehat{\nabla} \theta_i = \frac{\nabla \theta(\mathbf{r}(t_i))}{\|\nabla \theta(\mathbf{r}(t_i))\|_2 + \epsilon}$ [S1, unofficial].
    *   **Anchor Loss:** Encourages $\phi$ and $r$ to be small at near-surface samples:
        $$ \mathcal{L}_{\text{anchor}} = \frac{1}{|\mathcal{R}| n} \sum_{\mathbf{r} \in \mathcal{R}} \sum_{i=1}^n w_i \left( |\phi(\mathbf{r}(t_i))| + r(\mathbf{r}(t_i)) \right) $$ [S1, unofficial].
5.  **Compute Free-Space Regularizers:** Apply the following losses weighted by $w_i^{\text{free}}$ to samples away from the surface:
    *   **Free-Space Eikonal Loss:** Encourages $r$ to behave like an unsigned distance field:
        $$ \mathcal{L}_{\text{eik}} = \frac{1}{|\mathcal{R}| n} \sum_{\mathbf{r} \in \mathcal{R}} \sum_{i=1}^n w_i^{\text{free}} (\|\nabla r(\mathbf{r}(t_i))\|_2 - 1)^2 $$ [S1, unofficial].
    *   **Free-Space Far Loss:** Prevents large regions with near-zero UDF values using a barrier function with sharpness $\alpha_f = 50$:
        $$ \mathcal{L}_{\text{far}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \sum_{i=1}^n w_i^{\text{free}} \exp(-\alpha_f (r(\mathbf{r}(t_i)) + |\phi(\mathbf{r}(t_i))|)) $$ [S1, unofficial].
6.  **Compute Optional Silhouette Loss:** If foreground masks $A^*(\mathbf{r})$ are available, compute the $\ell_1$ loss on accumulated opacity $\widehat{A}(\mathbf{r})$:
    $$ \mathcal{L}_{\text{mask}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\widehat{A}(\mathbf{r}) - A^*(\mathbf{r})\|_1 $$ [S1, unofficial].
7.  **Compute Total Loss:** Combine all terms with weights $\lambda$:
    $$ \mathcal{L} = \mathcal{L}_{\text{rgb}} + \lambda_{\text{anchor}} \mathcal{L}_{\text{anchor}} + \lambda_{\text{surf}} \mathcal{L}_{\text{surf}} + \lambda_{\text{align}} \mathcal{L}_{\text{align}} + \lambda_{\text{eik}} \mathcal{L}_{\text{eik}} + \lambda_{\text{far}} \mathcal{L}_{\text{far}} + \lambda_{\text{mask}} \mathcal{L}_{\text{mask}} $$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mpf_training_objective(rays, gt_colors, gt_masks, network, s, alpha_f=50, 
                           lambda_anchor=1.0, lambda_surf=1.0, lambda_align=0.0, 
                           lambda_eik=1.0, lambda_far=0.0, lambda_mask=0.0, 
                           use_mask=False, stop_grad_weights=False):
    """
    Computes the MPF Training Objective.
    
    Args:
        rays: List of Ray objects, each with origin, direction, and samples (t_i).
        gt_colors: Ground truth colors for each ray.
        gt_masks: Ground truth masks for each ray (optional).
        network: Neural network returning phi, theta, r for given points.
        s: Sharpness parameter for volume rendering.
        alpha_f: Sharpness parameter for far loss.
        lambda_*: Weights for each loss component.
        use_mask: Whether to include silhouette loss.
        stop_grad_weights: Whether to stop gradients through rendering weights in regularizers.
        
    Returns:
        Total loss scalar.
    """
    l_rgb = 0.0
    l_anchor = 0.0
    l_surf = 0.0
    l_align = 0.0
    l_eik = 0.0
    l_far = 0.0
    l_mask = 0.0
    num_rays = len(rays)
    n_samples = len(rays[0].samples) if rays else 0
    eps = 1e-8

    for ray in rays:
        # 1. Compute rendering weights and accumulated opacity [G]
        weights, acc_opacity = compute_rendering_weights(ray, network, s)

        # 2. Compute free-space weights: w_free_i = 1 - exp(-100 * |r|)
        _, _, r_vals = network(ray.points)
        w_free = [1.0 - math.exp(-100.0 * abs(rv)) for rv in r_vals]

        # 3. Photometric Loss
        rendered_color = compute_rendered_color(ray, network, s)
        l_rgb += sum(abs(rendered_color[j] - ray.gt_color[j]) for j in range(3)) / 3.0

        # 4. Near-Surface Regularizers
        # Use weights as soft indicators. Stop gradients if specified.
        w_reg = weights if not stop_grad_weights else [0.0] * len(weights)

        phi_vals, theta_vals, r_vals = network(ray.points)
        grad_phi, grad_theta, grad_r = compute_gradients(phi_vals, theta_vals, r_vals, ray.points)

        # Surface Eikonal Loss
        grad_phi_norm = [math.sqrt(sum(g**2 for g in gp)) for gp in grad_phi]
        grad_theta_norm = [math.sqrt(sum(g**2 for g in gt)) for gt in grad_theta]
        for i in range(n_samples):
            l_surf += w_reg[i] * ((grad_phi_norm[i] - 1.0)**2 + (grad_theta_norm[i] - 1.0)**2)

        # Gradient Alignment Loss
        grad_phi_hat = [tuple(g / (math.sqrt(sum(x**2 for x in gp)) + eps) for x in gp) for gp in grad_phi]
        grad_theta_hat = [tuple(g / (math.sqrt(sum(x**2 for x in gt)) + eps) for x in gt) for gt in grad_theta]
        for i in range(n_samples):
            inner_prod = sum(grad_phi_hat[i][j] * grad_theta_hat[i][j] for j in range(3))
            l_align += w_reg[i] * (1.0 - inner_prod**2)

        # Anchor Loss
        for i in range(n_samples):
            l_anchor += w_reg[i] * (abs(phi_vals[i]) + r_vals[i])

        # 5. Free-Space Regularizers
        grad_r_norm = [math.sqrt(sum(g**2 for g in gr)) for gr in grad_r]
        for i in range(n_samples):
            l_eik += w_free[i] * (grad_r_norm[i] - 1.0)**2
            l_far += w_free[i] * math.exp(-alpha_f * (r_vals[i] + abs(phi_vals[i])))

        # 6. Optional Silhouette Loss
        if use_mask and ray.gt_mask is not None:
            l_mask += sum(abs(acc_opacity - ray.gt_mask))

    # Normalize losses according to formulas
    l_rgb /= num_rays
    l_surf /= (num_rays * n_samples)
    l_align /= (num_rays * n_samples)
    l_anchor /= (num_rays * n_samples)
    l_eik /= (num_rays * n_samples)
    l_far /= num_rays
    if use_mask:
        l_mask /= num_rays

    total_loss = (l_rgb + 
                  lambda_anchor * l_anchor + 
                  lambda_surf * l_surf + 
                  lambda_align * l_align + 
                  lambda_eik * l_eik + 
                  lambda_far * l_far + 
                  lambda_mask * l_mask)
                  
    return total_loss

def compute_rendering_weights(ray, network, s):
    """Standard volume rendering accumulation with sharpness parameter s [G]."""
    weights = []
    acc_opacity = 0.0
    T = 1.0
    for i, t in enumerate(ray.samples):
        phi, _, _ = network(ray.origin + t * ray.direction)
        # [G] Standard NeuS-style sigma formulation
        sigma = s * (1.0 - phi)
        alpha = 1.0 - math.exp(-sigma * ray.step_size)
        w = T * alpha
        weights.append(w)
        acc_opacity += w
        T *= (1.0 - alpha)
    return weights, acc_opacity

def compute_rendered_color(ray, network, s):
    """Standard volume rendering color accumulation [G]."""
    color = [0.0, 0.0, 0.0]
    T = 1.0
    for i, t in enumerate(ray.samples):
        phi, _, _ = network(ray.origin + t * ray.direction)
        sigma = s * (1.0 - phi)
        alpha = 1.0 - math.exp(-sigma * ray.step_size)
        c = network.color(ray.origin + t * ray.direction)
        color = [color[j] + T * alpha * c[j] for j in range(3)]
        T *= (1.0 - alpha)
    return color

def compute_gradients(phi_vals, theta_vals, r_vals, points):
    """Compute spatial gradients via central finite differences [G]."""
    eps = 1e-4
    grad_phi, grad_theta, grad_r = [], [], []
    for i, p in enumerate(points):
        gp, gt, gr = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for d in range(3):
            p_plus = p[:]
            p_plus[d] += eps
            p_minus = p[:]
            p_minus[d] -= eps
            # Approximate gradients using network evaluations at perturbed points
            gp[d] = (network(p_plus)[0] - network(p_minus)[0]) / (2 * eps)
            gt[d] = (network(p_plus)[1] - network(p_minus)[1]) / (2 * eps)
            gr[d] = (network(p_plus)[2] - network(p_minus)[2]) / (2 * eps)
        grad_phi.append(gp)
        grad_theta.append(gt)
        grad_r.append(gr)
    return grad_phi, grad_theta, grad_r
```

**Parameters:**
*   $\alpha_f$: Sharpness parameter for the far loss barrier. Value: 50 [S1, unofficial].
*   $T_{\text{warm}}$: Warm-up iteration count. Value: 50,000 [S1, unofficial].
*   $\lambda_{\text{align}}, \lambda_{\text{far}}$: Start at 0 and ramp to target values after $T_{\text{warm}}$ iterations [S1, unofficial].
*   $\lambda_{\text{anchor}}, \lambda_{\text{surf}}, \lambda_{\text{eik}}$: Set such that the four groups in the total loss contribute comparable gradient magnitudes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Trivial Solutions:** The network may reshape the weight distribution $w_i$ to reduce regularization penalties. Mitigation: Stop gradients through rendering weights $w_i$ when they are used inside regularization losses [S1, unofficial].
*   **Degenerate Decompositions:** Without gradient alignment, the metric and phase fields may collapse or dominate each other. The squared inner product in $\mathcal{L}_{\text{align}}$ ensures orientation invariance, which is critical in sign-ambiguous regions [S1, unofficial].
*   **Surface Interference:** $\mathcal{L}_{\text{far}}$ is not applied exactly on the surface (where $w_i$ is high) to prevent disrupting the actual surface geometry [S1, unofficial].

## Subtopics

### [Total Training Objective](15181-total-training-objective.md)
The Total Training Objective is a composite loss function minimized during optimization to jointly reconstruct explicit meshes and Gaussian splats for robust scene-level surface reconstruction. It produces geometrically consistent 3D structures by combining photometric reconstruction with geometric regularization. It is distinguished from its parent, the [MPF Training Objective](10247-mpf-training-objective.md), by its specific inclusion of Laplacian smooth, normal consistency, and monocular normal losses rather than near-surface or free-space regularizers.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Provides stable signed distance field learning without ground truth 3D points. The metric-phase decomposition allows handling of sign-ambiguous geometry and thin structures. The warm-up schedule prevents early collapse of the decomposition [S1, unofficial].
*   **Limitations:** Requires careful tuning of loss weights ($\lambda$) to balance photometric and geometric terms. The free-space regularization depends on the accuracy of the rendering weights as surface indicators, which can be noisy in early training [S1, unofficial].
*   **When to Use:** Multi-view reconstruction of scenes with thin structures or sign-ambiguous geometry where ground truth 3D is unavailable [S1, unofficial].
*   **When Not to Use:** When explicit surface points are available (use original MPF point cloud losses) or when physical light transport is required (use inverse rendering losses) [S1, unofficial].

## Background
The MPF Training Objective originates from the work on "Volume Rendering with Metric--Phase Fields for Thin Structures and Sign-Ambiguous Geometry" [S1, unofficial]. It adapts the original MPF framework, which was designed for surface reconstruction from known point clouds, to the multi-view image reconstruction setting where ground truth 3D is unavailable. The key innovation is the use of rendering weights as soft indicators for near-surface and free-space samples, replacing the explicit point cloud priors used in the original formulation [S1, unofficial].

## Sources
[S1] Volume Rendering with Metric--Phase Fields for Thin Structures and Sign-Ambiguous Geometry, https://doi.org/10.48550/arxiv.2610.13088, fetched 2026-10-26 (unofficial)
