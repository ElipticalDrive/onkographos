# Texel Size Adaptation and Primitive Management

Also called: Adaptive Texture Allocation, Primitive Management via Quantile Error

## Overview
Texel Size Adaptation and Primitive Management is a content-aware optimization routine that dynamically adjusts the resolution of per-primitive texture maps and the number of 3D Gaussian primitives during training [S1]. It solves the problem of balancing model capacity against appearance quality by allocating texels and primitives only where necessary, preventing overfitting and managing memory usage [S1]. Unlike static texture allocation, this method uses quantile-based error thresholds to trigger splitting, upscaling, or downscaling operations periodically, ensuring that high-frequency details are captured without wasting resources on smooth regions [S1].

## How it works
The routine operates within the differentiable rendering training loop, executing at fixed intervals to modify the structural state of the Gaussian primitives and their associated texture grids [S1].

**Inputs and Outputs:**
*   **Input:** Current iteration count $iter$, list of all active 3D Gaussian primitives $\{g_k\}$, current texture resolution for each primitive, current error metrics $E_i$ for each primitive, and hyperparameters $\tau_{tr}$, $\tau_{ds}$, $\lambda_{texture}$ [S1].
*   **Output:** Updated list of primitives (with potential splits), updated texture grid resolutions (upscaled or downscaled), and optimized texture values [S1].

**Data Structures:**
*   **Primitive:** Contains position, covariance, opacity, view-dependent coefficients, and a reference to its texture grid [S1].
*   **Texture Grid:** A 2D array of texels associated with a primitive. The dimensions are defined by $t2pr$ (texture size per primitive) [S1].
*   **Error Metric ($E_i$):** A scalar value representing the rendering error for primitive $i$, computed from the difference between rendered and ground-truth images [S1].

**Parameters:**
*   $\tau_{tr}$ (Texture Resolution Threshold): Controls the aggressiveness of primitive splitting. Starts at 64 and is progressively reduced to 32 within the first 7,000 iterations [S1]. Lower values lead to more primitives [S1].
*   $\tau_{ds}$ (Downscale Threshold): Controls the ease of downscaling texture maps. Higher values make downscaling easier, resulting in simpler appearances and fewer texels [S1].
*   $\lambda_{texture}$: Controls the variance of the texture maps. Higher values lead to smoother results; lower values result in fewer texels per primitive [S1].
*   $t2pr$ (Texture Size Per Primitive): The number of texels along the smallest axis of the texture grid. Initialized at iteration 500 to the closest power of two such that the smallest axis is 8 texels wide [S1].

**Algorithm Steps:**
1.  **Initialization (Iteration 500):** Initialize texture grids with zero values for all channels. Set $t2pr$ for each primitive to the closest power of two such that the smallest axis is 8 texels wide [S1].
2.  **Periodic Execution:** Every 250 iterations, starting from iteration 250 and continuing until iteration 25,000, perform the following for all primitives [S1]:
    a.  Compute the error $E_i$ for each primitive [S1].
    b.  Determine the rank of $E_i$ relative to all primitives. Identify if $E_i$ is in the top 90% of errors [S1].
    c.  **Primitive Splitting:** If the current texture resolution exceeds $\tau_{tr}$ AND $E_i$ is in the top 90% of errors, split the primitive along its overflowing axes [S1].
    d.  **Texture Upscaling:** If $t2pr > 1$ AND $E_i$ is in the top 90% of errors, decrease the texel size (upscale the texture grid) by a factor of 2 [S1].
    e.  **Texture Downscaling:** Else if the downscale metric $E_d < \tau_{ds}$, increase the texel size (downscale the texture grid) by a factor of 2 [S1]. Note: The condition "Else if" implies downscaling only occurs if upscaling did not trigger [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def texel_size_adaptation_and_primitive_management(iteration, primitives, tau_tr, tau_ds, lambda_texture):
    # Initialization phase
    if iteration == 500:
        for primitive in primitives:
            primitive.texture_grid = [[0.0] * primitive.t2pr for _ in range(primitive.t2pr)]
            primitive.t2pr = 2 ** round(math.log2(8))
        return

    # Periodic execution phase
    if iteration % 250 == 0 and iteration <= 25000:
        # Compute errors for all primitives
        errors = [compute_error(p) for p in primitives]
        
        # Determine threshold for top 90%
        sorted_errors = sorted(errors)
        error_threshold = sorted_errors[int(len(sorted_errors) * 0.90)]
        
        # Update tau_tr schedule
        if iteration <= 7000:
            tau_tr = 64 - (32 * (iteration / 7000))
        
        for i, primitive in enumerate(primitives):
            e_i = errors[i]
            
            # Check if primitive is in top 90% error
            is_high_error = e_i >= error_threshold
            
            # Primitive Splitting
            if primitive.texture_resolution > tau_tr and is_high_error:
                split_primitive(primitive)
            
            # Texture Upscaling / Downscaling
            if primitive.t2pr > 1 and is_high_error:
                primitive.texture_grid = interpolate_grid(primitive.texture_grid, scale_factor=2.0)
                primitive.t2pr *= 2
            elif compute_downscale_metric(primitive) < tau_ds:
                primitive.texture_grid = interpolate_grid(primitive.texture_grid, scale_factor=0.5)
                primitive.t2pr = max(1, primitive.t2pr // 2)

def compute_error(primitive):
    # Computes rendering error (e.g., MSE or L1) between rendered and ground-truth images [G]
    return 0.0

def split_primitive(primitive):
    # Clones the primitive and adjusts its covariance/scale along the axis with the largest variance [G]
    pass

def compute_downscale_metric(primitive):
    # Metric to determine downscaling eligibility; exact formula not given in the sources [G]
    return 0.0

def interpolate_grid(grid, scale_factor):
    # Performs bilinear interpolation to resize the texture grid by scale_factor [G]
    return grid
```

**Edge Cases and Pitfalls:**
*   **Hyperparameter Interdependence:** Changing $\tau_{tr}$ to encourage more primitives can indirectly lead to fewer texels per primitive, as each primitive represents a more localized and simpler part of the scene [S1].
*   **Memory Constraints:** Initialization at iteration 500 and aggressive upscaling can lead to out-of-memory errors if not managed carefully [S1].
*   **Early Overfitting:** Delaying texture optimization until iteration 500 helps avoid early overfitting [S1].

## Operating characteristics
*   **Time Complexity:** The routine runs every 250 iterations [S1].
*   **Memory Complexity:** Memory usage scales with the total number of texels [S1].
*   **Performance:** On the 'drjohnson' scene (DeepBlending dataset), the default configuration uses 293K points, 20.8M texels, 79.7M parameters, achieving 77 FPS and 318MB memory [S1]. On the 'bonsai' scene (Tanks&Temples dataset), it uses 291K points, 9.0M texels, 44.1M parameters, achieving 35 FPS and 176MB memory [S1].
*   **Strengths:** Automatically adjusts model capacity, balances appearance quality and memory usage, robust to different ratios of primitive and texel budgets [S1].
*   **Limitations:** Requires careful tuning of $\tau_{tr}$ and $\tau_{ds}$; indirect effects between hyperparameters can make prediction of final model size difficult [S1].

## Background
The method was introduced by Panagiotis Papantonakis, Georgios Kopanas, Frédo Durand, and George Drettakis in "Content-Aware Texturing for Gaussian Splatting" [S1]. It builds on the principles of differentiable rendering and Gaussian Splatting, specifically addressing the need for efficient texture management in 3D Gaussian Avatar Reconstruction [S1]. The approach is part of a broader family of densification strategies that aim to optimize the representation of 3D scenes using Gaussian primitives [S1].

## Sources
[S1] Content-Aware Texturing for Gaussian Splatting, https://doi.org/10.2312/sr.20251190, fetched 2026-10-26
