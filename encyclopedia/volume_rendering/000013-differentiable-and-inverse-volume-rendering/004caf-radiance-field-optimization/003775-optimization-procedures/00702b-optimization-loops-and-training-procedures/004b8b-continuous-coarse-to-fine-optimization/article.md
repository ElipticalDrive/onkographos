# Continuous Coarse-To-Fine Optimization

Also called: Continuous LOD scheduling, Progressive Optimization, Texture MIP Pyramid Optimization

## Overview
Continuous Coarse-To-Fine Optimization is a progressive training strategy that mitigates shape-radiance ambiguity [S1, unofficial] and avoids low-quality local optima [S2] by restricting the Level of Detail (LOD) of the scene representation to coarse levels initially, then gradually relaxing this regularization [S1, unofficial][S2]. It distinguishes itself from discrete multi-resolution approaches by operating continuously in LOD space, allowing for a smooth transition from global geometry to fine details without leaving decoder latent space dimensions unsupervised [S1, unofficial].

## How it works
The method employs a linear scheduler to control the maximum accessible LOD during training [S1, unofficial], combined with a staged introduction of optimization variables [S2].

**Inputs and Outputs**
*   **Inputs:** Scene parameters $\theta$ (emission, roughness, specular, albedo textures), current epoch $n$, hyperparameters $L_0$ (initial LOD/grids), $n_{ctf}$ (scheduler speed), and maximum resolution constraints [S1, unofficial][S2].
*   **Outputs:** Optimized scene parameters $\theta$ [S1, unofficial][S2].

**Data Structures**
*   **LOD Grids:** Hierarchical grid structures where each level $l$ corresponds to a specific spatial resolution [S1, unofficial].
*   **Scheduler State:** A scalar value $L$ representing the current maximum allowed LOD [S1, unofficial].

**Numbered Steps**
1.  **Initialization:** Initialize scene parameters $\theta$ (emission, roughness, specular, albedo) [S2]. Set the initial maximum LOD $L$ to $L_0$ [S1, unofficial].
2.  **LOD Scheduling:** At the start of each epoch $n$, update the maximum allowed LOD $L$ using the linear scheduler [S1, unofficial]:
    $$ L = L_0 + \frac{n}{n_{ctf}} $$
    where $L \in \mathbb{R}^+$ [S1, unofficial].
3.  **Rendering with LOD Clamping:** During the forward pass (e.g., cone casting), clamp the samples' LOD to the current maximum $L$ [S1, unofficial]. Any grid levels $l > L$ are set to zero and excluded from optimization [S1, unofficial].
4.  **Variable Introduction (Staged Optimization):** Gradually introduce optimization variables to avoid local optima [S2].
    *   **Stage 1:** Optimize emission parameters only [S2].
    *   **Stage 2:** Optimize roughness and specular coefficients [S2].
    *   **Stage 3:** Optimize spatially-varying albedo [S2].
5.  **Albedo Refinement:** Albedo is first optimized as a $1024 \times 1024$ RGB texture, then refined in two stages to reach the final $4096 \times 4096$ resolution [S2].
6.  **Sparsity Pruning:** After the first albedo refinement stage, emitters contributing a small fraction of the total scene radiance are rounded to zero [S2].
7.  **Parameter Update:** Compute gradients and update parameters using the Adam optimizer [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def continuous_coarse_to_fine_optimization(scene_params, epochs, L0, n_ctf, max_lod):
    current_lod = L0
    # Stage 1: Emission
    for epoch in range(epochs):
        current_lod = min(L0 + epoch / n_ctf, max_lod)
        rendered_image = render_cone_casting(scene_params, max_lod_limit=current_lod)
        loss = mean_squared_error(rendered_image, ground_truth)
        gradients = compute_gradients(loss, scene_params)
        gradients = clip(gradients, -1e-8, 1e-8)
        scene_params.emission = adam_step(scene_params.emission, gradients, lr=1.0)
    # Stage 2: Roughness and Specular
    for epoch in range(epochs):
        current_lod = min(L0 + epoch / n_ctf, max_lod)
        rendered_image = render_cone_casting(scene_params, max_lod_limit=current_lod)
        loss = mean_squared_error(rendered_image, ground_truth)
        gradients = compute_gradients(loss, scene_params)
        gradients = clip(gradients, -1e-8, 1e-8)
        scene_params.roughness = adam_step(scene_params.roughness, gradients, lr=0.005)
        scene_params.specular = adam_step(scene_params.specular, gradients, lr=0.005)
    # Stage 3: Albedo (Multi-resolution)
    albedo_resolutions = [1024, 2048, 4096]
    for res in albedo_resolutions:
        scene_params.albedo.resize(res)
        for epoch in range(epochs):
            current_lod = min(L0 + epoch / n_ctf, max_lod)
            rendered_image = render_cone_casting(scene_params, max_lod_limit=current_lod)
            loss = mean_squared_error(rendered_image, ground_truth)
            gradients = compute_gradients(loss, scene_params)
            gradients = clip(gradients, -1e-8, 1e-8)
            scene_params.albedo = adam_step(scene_params.albedo, gradients, lr=0.1)
        if res == 2048:
            scene_params = prune_low_radiance_emitters(scene_params)
    return scene_params

def render_cone_casting(params, max_lod_limit):
    # During cone casting, clamp samples' LOD up to max_lod_limit.
    # Grids of level > max_lod_limit are set to zero and excluded from optimization.
    return sample_and_render(params, max_lod_limit)

def mean_squared_error(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

def compute_gradients(loss, params):
    # Standard reverse-mode automatic differentiation through the rendering pipeline
    return gradient_of(loss, params)

def clip(tensor, min_val, max_val):
    return max(min(tensor, max_val), min_val)

def adam_step(params, gradients, lr):
    # Simplified Adam update with given learning rates
    return params - lr * gradients

def prune_low_radiance_emitters(params):
    # After first refinement stage, emitters contributing a small fraction of total radiance are rounded to zero
    total_radiance = sum(params.emission)
    threshold = 1e-6  # Exact threshold not specified in sources [G]
    for i in range(len(params.emission)):
        if params.emission[i] / total_radiance < threshold:
            params.emission[i] = 0.0
    return params
```

**Parameters**
*   $L_0$: Number of grids used at initialization [S1, unofficial].
*   $n_{ctf}$: Hyperparameter describing the speed of the coarse-to-fine process [S1, unofficial].
*   Initial Albedo Resolution: $1024 \times 1024$ [S2].
*   Final Albedo Resolution: $4096 \times 4096$ [S2].
*   Learning Rates (Adam): 1.0 for emission, 0.005 for roughness/specular, 0.1 for diffuse albedo [S2].
*   Gradient Clamping: $\pm 10^{-8}$ before Adam rescaling [S2].

**Edge Cases and Pitfalls**
*   **Unsupervised Latent Dimensions:** In architectures that concatenate features (e.g., I-NGP), zeroing out grids can leave decoder latent space dimensions unsupervised, causing global weight refinement issues when new grids are activated [S1, unofficial]. This method avoids this by using architectures where new grids only add degrees of freedom without modifying decoder weights [S1, unofficial].
*   **Monte Carlo Outliers:** Path-traced samples may contain extreme outliers from improbable light paths [S2]. Clamping gradients to $\pm 10^{-8}$ is necessary to prevent instability [S2].

## Operating characteristics
*   **Complexity:** Time complexity increases with the number of epochs and the final LOD level [S1, unofficial]. Memory complexity is determined by the maximum LOD grid size. Not given in the sources.
*   **Strengths:** Avoids shape-radiance ambiguity [S1, unofficial]; prevents convergence to low-quality local optima [S2]; maintains supervision of all decoder latent dimensions [S1, unofficial]; allows dynamic resolution extension [S1, unofficial].
*   **When to use:** Suitable for challenging setups with few images or surface-based models where ambiguity is high [S1, unofficial].

## Background
The method was introduced in the context of RING-NeRF and texture-space differentiable rendering [S1, unofficial][S2]. It builds on the concept of coarse-to-fine schemes shown to help in similar inverse rendering cases [S2]. The continuous LOD scheduling approach was specifically designed to address limitations in I-NGP-based architectures regarding latent space supervision [S1, unofficial].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
