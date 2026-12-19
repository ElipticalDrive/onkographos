# Continuous Coarse-To-Fine Optimization

Also called: Continuous LOD scheduling, Progressive Optimization, Texture MIP Pyramid Optimization

## Overview
Continuous Coarse-To-Fine Optimization is a progressive training strategy for differentiable volume rendering and inverse rendering that avoids shape-radiance ambiguity and low-quality local optima by restricting the Level of Detail (LOD) to coarse levels initially, then relaxing this regularization to recover scene details [S1, unofficial][S2]. It operates continuously in LOD space rather than discretely, ensuring that all decoder latent space dimensions remain supervised throughout the process, unlike I-NGP-based architectures where zeroing out grid values leaves dimensions unsupervised [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry/radiance representation (e.g., multi-resolution hash grids or texture maps), camera poses, input images, and hyperparameters ($L_0$, $n_{ctf}$, max LOD) [S1, unofficial][S2].
*   **Outputs:** Optimized scene representation (emission, roughness, specular, albedo) at final resolution [S2].

**Data Structures:**
*   **LOD Grids:** Hierarchical grid structures where each level $l$ has a specific resolution, supporting continuous LOD scheduling [S1, unofficial].
*   **Albedo Texture:** Initially $1024 \times 1024$ RGB, refined to $4096 \times 4096$ [S2].
*   **Emission/Roughness/Specular Parameters:** Optimized sequentially [S2].

**Numbered Steps:**
1.  **Initialization:** Start optimization with emission parameters only [S2]. Set the initial maximal LOD $L$ to $L_0$ [S1, unofficial].
2.  **Sequential Variable Introduction:** Gradually introduce optimization variables in the following order: emission [S2], roughness and specular coefficients [S2], and finally spatially-varying albedo [S2].
3.  **LOD Scheduling:** During cone casting, clamp the samples' LOD up to a maximal LOD $L$ [S1, unofficial]. Grids of level $L + 1$ and above are set to zero and not optimized [S1, unofficial].
4.  **LOD Update:** Update the maximal LOD $L$ per epoch using a linear scheduler [S1, unofficial]:
    $$ L = L_0 + \frac{n}{n_{ctf}} \in \mathbb{R}^+ $$
    where $n$ is the current epoch, $n_{ctf}$ is a hyperparameter describing the speed of the process, and $L_0$ defines the number of used grids at initialization [S1, unofficial].
5.  **Albedo Refinement:** Optimize albedo first as a $1024 \times 1024$ RGB texture, then refine in two stages to reach the final $4096 \times 4096$ resolution [S2].
6.  **Emitter Pruning:** After the first albedo refinement stage, emitters contributing a small fraction of the total scene radiance are rounded to zero [S2].
7.  **Convergence:** A single run through this sequence yields good convergence; repeating steps is unnecessary [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def continuous_coarse_to_fine_optimization(scene, images, poses, L0, n_ctf, max_lod, total_epochs):
    """
    Implements continuous coarse-to-fine optimization.
    
    Args:
        scene: Scene representation with LOD grids and parameters.
        images: List of input images.
        poses: List of camera poses.
        L0: Initial number of used grids (initial maximal LOD).
        n_ctf: Hyperparameter for scheduling speed.
        max_lod: Maximum allowed LOD level.
        total_epochs: Total number of training epochs.
        
    Returns:
        Optimized scene representation.
    """
    # Initialize parameters: start with emission only [S2]
    scene.zero_all_parameters()
    scene.initialize_emission()
    
    for epoch in range(total_epochs):
        # Update maximal LOD continuously using linear scheduler [S1, unofficial]
        current_lod = min(max_lod, L0 + epoch / n_ctf)
        render_lod = int(current_lod)
        
        # Zero out grids of level render_lod + 1 and above [S1, unofficial]
        for level in range(render_lod + 1, max_lod + 1):
            scene.zero_out_grids(level)
            
        # Forward pass: render scene at current LOD [G]
        rendered_images = render_scene(scene, poses, lod=render_lod)
        # Compute pixel-wise mean squared loss [S2]
        loss = sum((rendered_images - images) ** 2) / len(images)
        
        # Backward pass: optimize active variables based on epoch [S2]
        # Epoch boundaries for phase transitions are not specified in sources [G]
        if epoch < phase_emission_end:
            scene.update_emission(loss, lr=1.0)
        elif epoch < phase_rough_spec_end:
            scene.update_roughness_specular(loss, lr=0.005)
        else:
            if epoch < phase_albedo_coarse_end:
                scene.update_albedo(loss, lr=0.1, resolution=(1024, 1024))
            elif epoch < phase_albedo_refine1_end:
                scene.update_albedo(loss, lr=0.1, resolution=(2048, 2048))
            else:
                scene.update_albedo(loss, lr=0.1, resolution=(4096, 4096))
                
        # Clamp gradients to prevent outliers from noisy Monte Carlo estimates [S2]
        scene.clamp_gradients(-1e-8, 1e-8)
        
        # Prune emitters after first refinement stage [S2]
        if epoch == phase_albedo_refine1_end:
            scene.zero_low_contributing_emitters()
            
    return scene
```

**Parameters:**
*   $L_0$: Initial number of used grids at initialization [S1, unofficial].
*   $n_{ctf}$: Hyperparameter describing the speed of the coarse-to-fine process [S1, unofficial].
*   Initial albedo resolution: $1024 \times 1024$ [S2].
*   Final albedo resolution: $4096 \times 4096$ [S2].
*   Learning rates (Adam): 1 for emission, 0.005 for roughness & specular, 0.1 for diffuse albedo [S2].
*   Gradient clamping: $\pm 10^{-8}$ (before Adam rescaling) to prevent outliers from noisy Monte Carlo estimates [S2].

**Edge Cases and Pitfalls:**
*   **I-NGP Incompatibility:** This method is specifically designed for architectures like RING-NeRF [S1, unofficial]. In I-NGP-based architectures, keeping grid values to zero leaves some decoder latent space dimensions unsupervised, causing global weight refinement issues when new grids are optimized [S1, unofficial].
*   **Noisy Gradients:** Path-traced samples can include extremely high-valued outliers [S2]. Clamping gradients is essential to prevent these from contaminating the optimization [S2].
*   **Uneven Convergence:** Unstructured capture can lead to uneven density of observations, causing uneven convergence [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Avoids shape-radiance ambiguity; ensures all decoder dimensions are supervised; allows dynamic addition of grid levels without modifying decoder weights [S1, unofficial].
*   **Limitations:** Requires careful tuning of $L_0$ and $n_{ctf}$; may not converge as quickly as full-resolution optimization if $n_{ctf}$ is too large [S1, unofficial][S2].
*   **When to Use:** When facing challenging setups with few images or surface-based models; when using architectures that support continuous LOD and supervised latent spaces (e.g., RING-NeRF) [S1, unofficial].
*   **When Not to Use:** With I-NGP-based architectures where zeroing grids leads to unsupervised latent dimensions [S1, unofficial].

## Background
*   **Origin:** Introduced in the context of RING-NeRF to address shape-radiance ambiguity and improve reconstruction quality in challenging setups [S1, unofficial].
*   **History:** Inspired by texture MIP pyramids and previous coarse-to-fine schemes in inverse rendering [S2].
*   **Usage:** Used in neural radiance field optimization for comprehensive 3D scene understanding, particularly for material and lighting reconstruction [S1, unofficial][S2].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
