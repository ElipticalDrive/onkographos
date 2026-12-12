# Texel Size Adaptation and Primitive Management

Also called: Adaptive Texture Allocation, Primitive Management via Quantile Error

## Overview
Texel Size Adaptation and Primitive Management is a periodic training routine that dynamically adjusts the resolution of per-primitive texture maps and the number of 3D Gaussian primitives based on quantile error thresholds [S1]. It balances model capacity and appearance quality by splitting primitives or upscaling textures in high-error regions and downscaling textures in low-error regions [S1]. The method automatically adjusts the allocation of model capacity between primitives and texels to converge to good results across different budget ratios [S1].

## How it works
The routine operates by evaluating a reconstruction error metric for each Gaussian primitive and applying adaptive changes to the primitive's geometry or its associated texture map resolution [S1].

### Inputs and Outputs
*   **Inputs:** Current iteration count $iter$, set of all active 3D Gaussian primitives $\mathcal{G}$, current texture resolution for each primitive, and accumulated error metrics $E_i$ for each primitive $i$ [S1].
*   **Outputs:** Updated set of primitives $\mathcal{G}'$ (with potential splits) and updated texture resolutions for each primitive [S1].

### Data Structures
*   **Primitive:** Contains position, covariance, opacity, view-dependent coefficients, and a 2D texture grid [S1].
*   **Texture Grid:** A 2D array of values associated with each primitive [S1]. The dimensions are defined by $t2pr$ (texture size per primitive in texels) [S1].
*   **Error Metric $E_i$:** A scalar value representing the reconstruction error for primitive $i$ [S1]. The exact formula for $E_i$ is not provided in the sources [G].

### Parameters
*   $\tau_{tr}$: Texture resolution threshold that controls the aggressiveness of primitive splitting [S1]. A lower value leads to more primitives because it is easier for primitives to exceed the threshold [S1]. It starts at 64 and is progressively reduced to 32 within the first 7,000 iterations [S1].
*   $\tau_{ds}$: Downscale threshold that controls how easily a texture map gets downscaled [S1]. A higher value makes downscaling easier, leading to a simpler appearance and fewer texels [S1].
*   $\lambda_{texture}$: Controls the variance of the texture maps [S1]. Higher values lead to smoother results, while a low value results in fewer texels per primitive [S1].
*   $t2pr$: Texture size per primitive in texels [S1]. It is initialized at iteration 500 to the closest power of two such that the smallest axis is 8 texels wide [S1]. The minimum value is 1 [S1].
*   Quantile: The routine uses the top 90% of errors to trigger splitting and upscaling [S1].

### Steps
1.  **Check Interval:** If $iter \pmod{250} \neq 0$ or $iter > 25,000$, skip the routine [S1].
2.  **Iterate Primitives:** For each primitive $i$ in $\mathcal{G}$:
    a.  **Compute Error:** Calculate the error metric $E_i$ for the primitive [S1].
    b.  **Determine Quantile:** Identify if $E_i$ falls within the top 90% of all error values in the current set of primitives [S1].
    c.  **Primitive Splitting:** If the current texture resolution of the primitive is greater than $\tau_{tr}$ AND $E_i$ is in the top 90%:
        *   Split the primitive along its overflowing axes [S1].
    d.  **Texture Upscaling:** If $t2pr > 1$ AND $E_i$ is in the top 90%:
        *   Decrease texel size (Upscale) by doubling the texture grid resolution using interpolation [S1].
    e.  **Texture Downscaling:** Else if the downscale error metric $E_d$ is less than $\tau_{ds}$:
        *   Increase texel size (Downscale) by halving the texture grid resolution using interpolation [S1].
        *   The `else if` condition ensures downscaling only occurs if the primitive was not split or upscaled in the current step [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texel_size_adaptation_and_primitive_management(iteration, primitives, tau_tr, tau_ds):
    """
    Periodic routine to adapt texture resolution and manage primitives.
    
    Args:
        iteration (int): Current training iteration.
        primitives (list): List of primitive objects with attributes:
            - error: float, current error metric E_i.
            - error_d: float, error metric for downscaling condition.
            - texture_resolution: int, current texture resolution.
            - t2pr: int, texture size per primitive.
        tau_tr (float): Texture resolution threshold for splitting.
        tau_ds (float): Downscale threshold for error.
        
    Returns:
        list: Updated list of primitives.
    """
    # Run every 250 iterations until 25,000
    if iteration % 250 != 0 or iteration > 25000:
        return primitives

    # Collect errors to determine the top 90% threshold
    errors = [p.error for p in primitives]
    sorted_errors = sorted(errors)
    # Top 90% means errors >= 10th percentile
    threshold_index = len(sorted_errors) // 10
    error_threshold = sorted_errors[threshold_index]

    new_primitives = []
    for p in primitives:
        # Primitive Splitting
        if p.texture_resolution > tau_tr and p.error >= error_threshold:
            # Split primitive along overflowing axes
            # [G] Standard split duplicates the primitive and halves its scale along axes
            p.scale *= 0.5
            new_primitives.append(p)
            # [G] Additional split primitive would be appended here in a full implementation
            continue
            
        # Texture Upscaling
        if p.t2pr > 1 and p.error >= error_threshold:
            # Decrease texel size (Upscale) by doubling resolution
            p.t2pr *= 2
            p.texture_resolution *= 2
            # [G] Interpolate texture grid values to new 2x resolution
            p.texture_grid = interpolate_2d(p.texture_grid, scale_factor=2)
            new_primitives.append(p)
            continue
            
        # Texture Downscaling
        if p.error_d < tau_ds:
            # Increase texel size (Downscale) by halving resolution
            p.t2pr = max(1, p.t2pr // 2)
            p.texture_resolution = max(1, p.texture_resolution // 2)
            # [G] Interpolate texture grid values to new 0.5x resolution
            p.texture_grid = interpolate_2d(p.texture_grid, scale_factor=0.5)
            new_primitives.append(p)
            continue
            
        new_primitives.append(p)
        
    return new_primitives

def interpolate_2d(grid, scale_factor):
    """Standard bilinear interpolation for texture grid resizing."""
    # [G] Placeholder for standard 2D interpolation logic
    # In practice, this calls a standard resampling routine
    return grid  # Simplified for pseudocode completeness
```

### Edge Cases and Pitfalls
*   **Hyperparameter Interdependence:** Changes in one hyperparameter can have secondary, indirect effects [S1]. Encouraging more primitives via a lower $\tau_{tr}$ can lead to fewer texels because each primitive represents a more localized and simpler part of the scene [S1].
*   **Early Overfitting:** Texture grids are initialized to zero and start optimizing after 500 iterations to avoid running out of memory and early overfitting [S1].
*   **Precision:** The upscaling and downscaling are implemented using PyTorch’s `interpolate` function with a scale factor of 2 [S1].

## Operating characteristics
*   **Time Complexity:** The routine runs every 250 iterations and iterates over all primitives, resulting in linear time complexity with respect to the number of primitives [S1].
*   **Memory Complexity:** The memory usage is determined by the number of primitives and the total number of texels, which the routine dynamically adjusts to fit the scene complexity [S1].
*   **Measured Performance:** On the 'drjohnson' scene (DeepBlending dataset), the default configuration uses 293K points, 20.8M texels, 79.7M parameters, achieving 77 FPS and 318MB memory [S1]. On the 'bonsai' scene (Tanks&Temples dataset), the default configuration uses 291K points, 9.0M texels, 44.1M parameters, achieving 35 FPS and 176MB memory [S1].
*   **Strengths:** Automatically adjusts the allocation of model capacity between primitives and texels, converging to good results with different ratios of primitive and texel budgets [S1].
*   **Limitations:** The effectiveness depends on the choice of hyperparameters ($\tau_{tr}$, $\tau_{ds}$, $\lambda_{texture}$) [S1].

## Background
The method was introduced by Panagiotis Papantonakis, Georgios Kopanas, Frédo Durand, and George Drettakis in their paper "Content-Aware Texturing for Gaussian Splatting" [S1]. It is part of the optimization and training pipeline for 3D Gaussian Splatting, specifically addressing the need for efficient texture management in differentiable rendering [S1].

## Sources
[S1] Content-Aware Texturing for Gaussian Splatting, https://doi.org/10.2312/sr.20251190, fetched 2026-10-26
