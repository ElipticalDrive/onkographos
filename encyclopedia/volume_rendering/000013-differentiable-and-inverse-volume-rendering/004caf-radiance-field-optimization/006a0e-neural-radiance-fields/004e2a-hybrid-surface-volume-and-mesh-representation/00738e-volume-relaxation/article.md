# Volume Relaxation

Also called: Heuristic-based generalization, relaxed variant, relaxed volumetric version

## Overview
Volume Relaxation is a heuristic optimization strategy that relaxes the opaque surface assumption in challenging regions (e.g., sub-pixel structures, directional materials) to enable volumetric alpha blending, while retaining surface-like properties elsewhere [S1]. It differs from its siblings, such as [Neural Surfel Radiance Fields](7358-neural-surfel-radiance-fields.md) and [Unified Neural Implicit Surface and Radiance Field Rendering](9732-unified-neural-implicit-surface-and-radiance-field-rendering.md), by dynamically switching the loss supervision mode per sample based on a local heuristic, rather than using a fixed hybrid representation or separate surface/volume branches [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained surface representation (e.g., from [Hybrid Surface-Volume and Mesh Representation](13663-hybrid-surface-volume-and-mesh-representation.md)), a set of rays, and target pixel colors $L_{\text{target}}$ [S1].
*   **Output:** Gradients for the surface representation parameters, updated to minimize the relaxed loss [S1].

**Data Structures:**
The method operates on standard ray-marching buffers [S1]. For each ray, a sequence of samples $i=1 \dots m$ is evaluated [S1]. Each sample $i$ yields opacity $\alpha_i$, radiance $L_i$, and transmittance $T_{\text{prev}} = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S1].

**Numbered Steps:**
1.  **Initial Surface Training:** Train the surface representation for 20,000 iterations using the standard radiance field loss, which enforces the surface assumption [S1].
2.  **Identify Challenging Regions:** During subsequent training steps, evaluate the local loss for each sample to identify regions where the surface assumption fails [S1].
3.  **Relax Surface Assumption:** In identified regions, allow volumetric alpha blending during rendering, treating surface regions as fully opaque volumes that saturate transmittance with few samples [S1].
4.  **Compute Modified Target Color:** For each sample $i$, calculate $L_{\text{goal}}$ to adjust for prior color contributions and transmittance [S1]:
    $$
    L_{\text{goal}} = \frac{L_{\text{target}} - L_{\text{prev}}}{T_{\text{prev}}} = \frac{L_{\text{target}} - \sum_{j=1}^{i-1} \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \right) \alpha_j L_j}{\prod_{j=1}^{i-1} (1 - \alpha_j)}
    $$
    where $L_{\text{prev}}$ is the accumulated color from prior samples [S1].
5.  **Heuristic Comparison:** Compare the local loss without blending against the local loss with blending [S1]:
    *   **Unblended Loss:** $\ell(L_i, L_{\text{goal}})$ [S1].
    *   **Blended Loss:** $\ell \left( \alpha_i L_i + (1 - \alpha_i) \mathbb{E}_{t > t_i}[L_t], L_{\text{goal}} \right)$ [S1].
    *   If $\ell(L_i, L_{\text{goal}}) \leq \ell \left( \alpha_i L_i + (1 - \alpha_i) \mathbb{E}_{t > t_i}[L_t], L_{\text{goal}} \right)$, use the unblended loss term for sample $i$ [S1].
    *   Otherwise, use the blended loss term [S1].
6.  **Accumulate Ray Loss:** Sum the weighted local losses for all samples along the ray [S1]:
    $$
    \mathcal{L}_{\text{ray}}^{\text{vol}} = \sum_{i=1}^m \left[ \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) \ell_{\text{local}}(i) \right]
    $$
    where $\ell_{\text{local}}(i)$ is the chosen loss term and gradients flow through $\alpha_i$ and $L_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_relaxation_loss(rays, model, L_target, error_metric, num_samples=256):
    """
    Computes the volume relaxation loss for a batch of rays.
    
    Args:
        rays: List of ray objects with origin and direction.
        model: The surface radiance field model.
        L_target: Target pixel colors for the rays.
        error_metric: Function l(a, b) computing the error between prediction a and target b.
        num_samples: Number of samples per ray [G].
        
    Returns:
        Total loss scalar.
    """
    total_loss = 0.0
    
    for ray, target_color in zip(rays, L_target):
        ray_loss = 0.0
        accumulated_color = 0.0
        transmittance = 1.0
        t_current = 0.0  # Parametric distance along ray [G]
        
        for _ in range(num_samples):
            alpha_i, L_i = model.evaluate(ray, t_current)
            
            T_prev = transmittance
            L_prev = accumulated_color
            
            # Guard against division by zero when transmittance is near zero [G]
            if T_prev < 1e-6:
                local_loss = 0.0
            else:
                L_goal = (target_color - L_prev) / T_prev
                
                # Expected radiance of subsequent samples [G]
                E_L_subsequent = 0.0  
                
                # Unblended loss: sample matches L_goal directly
                loss_unblended = error_metric(L_i, L_goal)
                
                # Blended loss: sample contributes to a blended color
                blended_color = alpha_i * L_i + (1 - alpha_i) * E_L_subsequent
                loss_blended = error_metric(blended_color, L_goal)
                
                # Heuristic: choose the smaller loss
                local_loss = loss_unblended if loss_unblended <= loss_blended else loss_blended
            
            # Weight by transmittance (matches product term in formula)
            ray_loss += T_prev * local_loss
            
            # Update accumulated color and transmittance for next sample
            accumulated_color += T_prev * alpha_i * L_i
            transmittance *= (1 - alpha_i)
            
            t_current += 0.01  # Fixed step size [G]
            
        total_loss += ray_loss
        
    return total_loss
```

**Parameters:**
*   **Initial Training Iterations:** 20,000 iterations for the initial surface-only phase [S1].
*   **Overhead:** The heuristic comparison introduces no additional computational overhead, as all necessary values ($\alpha_i, L_i, T_{\text{prev}}, L_{\text{prev}}$) are computed during the standard ray marching pass [S1].

**Edge Cases and Pitfalls:**
*   **Over-Relaxation:** When applied to refine a converged surface scene, the relaxed loss often converts the entire scene into a volumetric representation, even in visually adequate regions. This occurs because fitting colors in a volume (with more degrees of freedom) reduces the loss more easily than fitting colors on a surface [S1].
*   **Division by Zero:** If transmittance $T_{\text{prev}}$ becomes very small (near zero), $L_{\text{goal}}$ becomes numerically unstable. A guard condition is required [G].
*   **Expected Radiance:** The term $\mathbb{E}_{t > t_i}[L_t]$ requires a model for subsequent samples [S1]. If the scene is treated as opaque surfaces, subsequent samples are transparent, making the blended term effectively just $\alpha_i L_i$ [G]. In relaxed regions, this term allows for volumetric blending [S1]. The exact implementation depends on the background model or further sampling [G].
*   **Memory Complexity:** Not given in the sources [S1].

## Operating characteristics
*   **Time Complexity:** Comparable to standard NeRF or surface-based training, as the heuristic adds no extra passes [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Convergence rate is comparable to NeRF in the Instant NGP codebase, though it may exhibit a longer tail in the loss curve due to spawning more rays per iteration [S1].
*   **Strengths:** Handles sub-pixel structures and directional materials better than pure surface methods; retains sharp surface details in well-constrained regions [S1].
*   **Limitations:** Risk of over-relaxation; the heuristic is optional and not a fundamental part of the method [S1].
*   **When to Use:** When refining a surface representation in regions with complex geometry or material properties that violate the opaque surface assumption [S1].
*   **When Not to Use:** When the scene is well-constrained and purely surface-based [S1].

## Background
*   **Origin:** Proposed in "Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss" [S1].
*   **History:** Developed as an optional, heuristic-based generalization to the core Radiance Surfaces method to handle limitations of the opaque surface assumption [S1].
*   **Usage:** Implemented in the Instant NGP and ZipNeRF codebases for novel view synthesis and geometry reconstruction experiments [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
