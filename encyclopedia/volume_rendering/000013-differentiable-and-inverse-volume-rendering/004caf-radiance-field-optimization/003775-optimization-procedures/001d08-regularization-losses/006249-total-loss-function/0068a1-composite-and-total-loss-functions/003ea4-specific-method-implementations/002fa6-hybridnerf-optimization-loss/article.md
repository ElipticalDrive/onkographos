# HybridNeRF Optimization Loss

Also called: HybridNeRF Loss

## Overview
The HybridNeRF Optimization Loss is a composite objective function used to train the proposal network in HybridNeRF, guiding the density field toward a surface-like representation for efficient neural rendering [S1]. It differs from standard volumetric losses by explicitly weighting an Eikonal regularization term alongside photometric and interlevel proposal consistency terms [S1].

## How it works
The loss function $\mathcal{L}(\mathbf{r})$ is computed per ray $\mathbf{r}$ and aggregated over the training set [S1]. It consists of three components: the photometric loss $\mathcal{L}_{\text{photo}}$, the Eikonal loss $\mathcal{L}_{\text{Eik}}$, and the interlevel proposal loss $\mathcal{L}_{\text{prop}}$ [S1].

**Inputs:**
- Ray $\mathbf{r}$ defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Ground truth image color $\mathbf{C}^*$ at the camera pose associated with $\mathbf{r}$ [G].
- Proposal network outputs: density $\sigma$ and color $\mathbf{c}$ at sampled points along $\mathbf{r}$ [S1].
- Gradient of the density field $\nabla \sigma$ with respect to spatial coordinates [G].

**Outputs:**
- Scalar loss value $\mathcal{L}(\mathbf{r})$ [S1].

**Data Structures:**
- The proposal network typically outputs a signed distance field (SDF) or density $\sigma$ [S1]. The Eikonal loss requires the gradient of this output with respect to input coordinates [G].

**Formulas:**
The total loss is defined as [S1]:
$$
\mathcal{L}(\mathbf{r}) := \mathcal{L}_{\text{photo}}(\mathbf{r}) + \lambda_{\text{Eik}} \mathcal{L}_{\text{Eik}}(\mathbf{r}) + \mathcal{L}_{\text{prop}}(\mathbf{r})
$$

1.  **Photometric Loss ($\mathcal{L}_{\text{photo}}$):** Measures the difference between the rendered color $\mathbf{C}$ and the ground truth $\mathbf{C}^*$ [G]. Typically implemented as an $L_1$ or $L_2$ norm [G].
    $$
    \mathcal{L}_{\text{photo}}(\mathbf{r}) = \| \mathbf{C} - \mathbf{C}^* \|
    $$
    Where $\mathbf{C}$ is computed via volume rendering integration of $\sigma$ and $\mathbf{c}$ along $\mathbf{r}$ [G].

2.  **Eikonal Loss ($\mathcal{L}_{\text{Eik}}$):** Enforces the Eikonal equation $|\nabla \phi(\mathbf{x})| = 1$ to ensure the density field represents a sharp surface [S1].
    $$
    \mathcal{L}_{\text{Eik}}(\mathbf{r}) = \left( \| \nabla \sigma(\mathbf{x}) \|_2 - 1 \right)^2
    $$
    Evaluated at sampled points $\mathbf{x}$ along the ray [S1].

3.  **Interlevel Proposal Loss ($\mathcal{L}_{\text{prop}}$):** A consistency term between the current proposal network and a previous or target level, ensuring stable training of the hierarchical sampling strategy [S1].

**Parameters:**
- $\lambda_{\text{Eik}}$: Weight for the Eikonal loss. Typical value: $0.01$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybridnerf_loss(ray_origin, ray_direction, sample_points, gt_color, proposal_network, lambda_eik=0.01):
    # 1. Forward pass through proposal network to get density and color
    sigma, color = proposal_network(sample_points)

    # 2. Volume rendering integration (standard alpha compositing)
    # Compute distances between consecutive samples
    deltas = [max(1e-10, sample_points[i+1] - sample_points[i]) for i in range(len(sample_points)-1)]
    deltas.append(1e-10)
    # Compute alpha and transmittance
    alpha = 1.0 - exp(-sigma * deltas)
    transmittance = [1.0]
    for a in alpha[:-1]:
        transmittance.append(transmittance[-1] * (1.0 - a))
    weights = [t * a for t, a in zip(transmittance, alpha)]
    rendered_color = sum(w * c for w, c in zip(weights, color))

    # 3. Photometric loss (L1 norm)
    l_photo = sum(abs(rendered_color - gt_color)) / len(gt_color)

    # 4. Eikonal loss
    # Gradient of density w.r.t. spatial coordinates (via automatic differentiation)
    grad_sigma = compute_gradient(sigma, sample_points)
    grad_norm = sqrt(sum(g**2 for g in grad_sigma))
    l_eik = sum((grad_norm - 1.0)**2) / len(grad_norm)

    # 5. Interlevel proposal loss
    # Consistency term between proposal levels; exact formulation not provided in sources [S1]
    l_prop = 0.0

    # 6. Combine losses
    total_loss = l_photo + lambda_eik * l_eik + l_prop
    return total_loss
```

## Subtopics

### NeRF-based Pose Regression Loss
A composite loss function used in LATITUDE for robotic global localization, balancing real-world pose estimation error and synthetic image rendering quality [S2]. It uses scale factors to equalize expected errors and balance data sources [S2].

**Definition:**
The loss combines a real-world pose regression loss $L_{\text{real}}$ and a synthetic pose regression loss $L_{\text{syn}}$ [S2].

**Formulas:**
$$
L_{\text{real}} = \| \hat{\mathbf{x}}_{\text{real}} - \mathbf{x}_{\text{real}} \|_2^2 + \gamma \| \hat{\mathbf{q}}_{\text{real}} - \mathbf{q}_{\text{real}} \|_q^2
$$
$$
L_{\text{syn}} = \| \hat{\mathbf{x}}_{\text{syn}} - \mathbf{x}_{\text{syn}} \|_2^2 + \gamma \| \hat{\mathbf{q}}_{\text{syn}} - \mathbf{q}_{\text{syn}} \|_q^2
$$
$$
L = L_{\text{real}} + \beta L_{\text{syn}}
$$

**Parameters:**
- $\gamma$: Scale factor keeping the expected value of position and orientation error equally. Typical value: $250$ [S2].
- $\beta$: Scale factor ensuring the quality of rendered images (balancing real and synthetic images). Typical value: $0.8$ [S2].
- $\mathbf{x}$: Position vector [S2].
- $\mathbf{q}$: Orientation quaternion/vector [S2].
- $\hat{\mathbf{x}}, \hat{\mathbf{q}}$: Estimated pose parameters [S2].
- $\mathbf{x}, \mathbf{q}$: Ground truth pose parameters [S2].

**Context:**
This loss is used in a network built on VGG16 to learn pose information from image sequences, optimizing pose on the tangent plane for smoother convergence [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** The Eikonal loss enforces geometric consistency, leading to sharper surfaces [S1]. The adaptive surfaceness approach further improves efficiency by reducing samples in free space [S1].
- **Limitations:** Not given in the sources.
- **When to use:** Suitable for training proposal networks in hierarchical NeRF variants where surface-like density is desired for efficient rendering [S1].

## Background
HybridNeRF uses this loss to train a proposal network that adapts the volumetric representation to be surface-like, reducing the number of samples needed per ray [S1]. The optimization loss combines photometric, Eikonal, and interlevel proposal losses to train the proposal network effectively [S1]. The Eikonal loss weight $\lambda_{\text{Eik}} = 0.01$ was determined empirically [S1].

## Sources
[S1] HybridNeRF: Efficient Neural Rendering via Adaptive Volumetric Surfaces, https://doi.org/10.1109/cvpr52733.2024.01858, fetched 2026-10-26
[S2] LATITUDE: Robotic Global Localization with Truncated Dynamic Low-pass Filter in City-scale NeRF, https://doi.org/10.1109/icra48891.2023.10161570, fetched 2026-10-29
