# Triquadratic Reconstruction with Analytic Derivatives

Also called: Fast GPU evaluation of triquadratic reconstruction, Fast Triquadratic B-Spline, Fast triquadratic volume-resampling, Triquadratic B-spline, Triquadratic B-spline Reconstruction with Analytic Derivatives, Triquadratic B-spline filtering, Triquadratic reconstruction

## Overview
Triquadratic Reconstruction with Analytic Derivatives is a volume resampling technique that reconstructs a $C^1$ continuous function and its analytic partial derivatives using exactly eight trilinear texture samples [S1]. It improves image quality over [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md) by providing higher-order continuity and consistent gradients, while requiring only one additional texture fetch compared to trilinear interpolation with central differencing, and reducing fetches by a factor of four compared to tricubic B-spline methods [S1].

## How it works
The method evaluates a triquadratic B-spline filter and its analytic gradient by leveraging the separable tensor-product structure of quadratic filters [S1]. It relies on the fact that the analytic derivative of the triquadratic reconstruction can be computed using the same linear samples required for the function value, eliminating the need for extra texture fetches [S1].

### Inputs and Outputs
- **Input**: `position` (vec3): The continuous 3D coordinate in the volume space. `size` (vec3): The uniform resolution of the volume grid (e.g., $N_x, N_y, N_z$) [S1].
- **Output**: `vec4`: A vector where the first three components are the normalized analytic gradient $(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})$, and the fourth component is the reconstructed scalar density value $f(x,y,z)$ [S1].

### Data Structures
No persistent data structures are required [S1]. The method operates on temporary vectors holding the results of trilinear texture fetches [S1]. The texture sampler provides trilinear interpolation internally; the method controls *where* these trilinear samples are taken to approximate the higher-order reconstruction [S1].

### Algorithm Steps

1.  **Calculate Scaled Position and Fractional Offset**:
    Compute the position in grid units and the fractional offset $\beta$ within the cell. The index $j$ is defined as the closest integer to the position, which differs from the standard floor operation used in some other splines [S1].
    $$ \text{scaled\_position} = \text{position} \times \text{size} - 0.5 $$
    $$ \beta = \text{scaled\_position} - \text{round}(\text{scaled\_position}) $$
    Here, $\beta \in [-0.5, 0.5]$ [S1].

2.  **Calculate Weights and Offsets**:
    Compute the interpolation weight $g_0$ and the offset $\delta_0$ for the first set of samples. The offset for the second set, $\delta_1$, is derived from the property $\delta_0 + \delta_1 = 0.5$ [S1].
    $$ g_0 = 0.5 - \beta $$
    $$ \delta_0 = (0.5 + \beta) \times 0.5 $$
    $$ \delta_1 = 0.5 - \delta_0 $$
    Note: In the source code, `position1` is calculated as `position0 + 0.5 / size`, which corresponds to the offset difference between the two trilinear sample positions [S1].

3.  **Calculate Sample Positions**:
    Determine the two continuous positions along each axis where trilinear texture fetches will occur. These positions correspond to $x - \delta_0$ and $x + \delta_1$ in the 1D case [S1].
    $$ \text{position}_0 = \text{position} - \frac{\delta_0}{\text{size}} $$
    $$ \text{position}_1 = \text{position}_0 + \frac{0.5}{\text{size}} $$

4.  **Fetch Trilinear Samples**:
    Perform 8 trilinear texture fetches. The samples are grouped into two sets, `s0` and `s1`, corresponding to the $x$-coordinates $\text{position}_0.x$ and $\text{position}_1.x$ respectively. Each set contains 4 samples covering the $y$ and $z$ combinations of $\text{position}_0$ and $\text{position}_1$ [S1].
    
    Let $T(p)$ denote a trilinear texture fetch at position $p$ [S1].
    $$ s0 = [ T(\text{position}_0.x, \text{position}_0.y, \text{position}_0.z), \quad T(\text{position}_0.x, \text{position}_1.y, \text{position}_0.z), \quad T(\text{position}_0.x, \text{position}_0.y, \text{position}_1.z), \quad T(\text{position}_0.x, \text{position}_1.y, \text{position}_1.z) ] $$
    $$ s1 = [ T(\text{position}_1.x, \text{position}_0.y, \text{position}_0.z), \quad T(\text{position}_1.x, \text{position}_1.y, \text{position}_0.z), \quad T(\text{position}_1.x, \text{position}_0.y, \text{position}_1.z), \quad T(\text{position}_1.x, \text{position}_1.y, \text{position}_1.z) ] $$
    
    The vectors `s0` and `s1` are stored as `vec4` where the components correspond to the $(y,z)$ indices $(0,0), (1,0), (0,1), (1,1)$ respectively [S1].

5.  **Interpolate along X-axis**:
    Compute the interpolated values and the differences along the X-axis using the weight $g_0.x$ [S1].
    $$ \text{val}_{xy} = \text{mix}(s1, s0, g_0.x) $$
    $$ \text{diff}_{xy} = s1 - s0 $$
    Here, `val_xy` contains the interpolated values at the X-midpoints, and `diff_xy` contains the differences needed for the derivative [S1].

6.  **Interpolate along Y-axis**:
    Combine the X-interpolated values and differences along the Y-axis using $g_0.y$ [S1]. The components of the `vec4` must be reordered to align the corresponding $z$-levels [S1].
    $$ \text{val}_{xyz} = \text{mix}( \text{vec4}(\text{val}_{xy}.y, \text{val}_{xy}.w, \text{diff}_{xy}.y, \text{diff}_{xy}.w), \text{vec4}(\text{val}_{xy}.x, \text{val}_{xy}.z, \text{diff}_{xy}.x, \text{diff}_{xy}.z), g_0.y ) $$
    The resulting `vec4` `val_xyz` has components:
    - Index 0: Value at $(y_0, z_0)$
    - Index 1: Value at $(y_1, z_1)$
    - Index 2: Difference at $(y_0, z_0)$
    - Index 3: Difference at $(y_1, z_1)$
    
    Additionally, calculate the difference between the $z$-levels for the Y-derivative component:
    $$ \text{diff}_{yz} = \text{val}_{xy}.yw - \text{val}_{xy}.xz $$
    (Note: `yw` refers to components 1 and 3, `xz` to 0 and 2) [S1].

7.  **Interpolate along Z-axis**:
    Combine the Y-interpolated values and differences along the Z-axis using $g_0.z$ [S1].
    $$ \text{result} = \text{mix}( \text{vec3}(\text{val}_{xyz}.y, \text{val}_{xyz}.w, \text{diff}_{yz}.y), \text{vec3}(\text{val}_{xyz}.x, \text{val}_{xyz}.z, \text{diff}_{yz}.x), g_0.z ) $$
    The resulting `vec3` `result` has components:
    - Index 0: Final reconstructed value $f(x,y,z)$ [S1]
    - Index 1: Y-component of the gradient numerator [S1]
    - Index 2: X-component of the gradient numerator (derived from the Z-difference of the Y-differences) [S1]
    
    Calculate the final X-derivative numerator component:
    $$ \text{num}_x = \text{val}_{xyz}.y - \text{val}_{xyz}.x $$
    (This corresponds to the difference between the high Y-level and low Y-level values in the Z-interpolated result) [S1].

8.  **Return Results**:
    The gradient components are extracted from the intermediate results [S1]. The density is the value component.
    $$ \text{grad}_y = \text{result}.y $$
    $$ \text{grad}_x = \text{num}_x $$
    $$ \text{grad}_z = \text{result}.z $$
    $$ \text{density} = \text{result}.x $$
    
    Return `vec4(normalize(vec3(grad_x, grad_y, grad_z)), density)` [S1].

### Formulas
The 1D quadratic B-spline weights for position $x = j + \beta$ are [S1]:
$$ w_0(\beta) = \frac{1}{2} \left( \beta - \frac{1}{2} \right)^2 $$
$$ w_1(\beta) = \frac{3}{4} - \beta^2 $$
$$ w_2(\beta) = \frac{1}{2} \left( \beta + \frac{1}{2} \right)^2 $$

The fast evaluation uses two linear samples $f_{\text{lin}}(x - \delta_0)$ and $f_{\text{lin}}(x + \delta_1)$ where [S1]:
$$ \delta_0(\beta) = \frac{1}{4} + \frac{1}{2}\beta $$
$$ \delta_1(\beta) = \frac{1}{4} - \frac{1}{2}\beta $$
$$ g_0(\beta) = \frac{1}{2} - \beta $$
$$ g_1(\beta) = \frac{1}{2} + \beta $$

The function value is:
$$ f_{\text{quad}}(x) = g_0(\beta) f_{\text{lin}}(x - \delta_0(\beta)) + g_1(\beta) f_{\text{lin}}(x + \delta_1(\beta)) $$

The analytic derivative is:
$$ f'_{\text{quad}}(x) = 2 \left[ f_{\text{lin}}(x + \delta_1(\beta)) - f_{\text{lin}}(x - \delta_0(\beta)) \right] $$

### Parameters
- `size`: vec3, the resolution of the volume grid [S1].
- `beta`: vec3, the fractional offset $\beta \in [-0.5, 0.5]$ [S1].

### Edge Cases and Pitfalls
- **Index Calculation**: The index $j$ is calculated as the closest integer to $x$ ($j = \lfloor x + 0.5 \rfloor$), not the floor of $x$. Using the wrong index calculation produces incorrect weights and offsets [S1].
- **Precision**: The method relies on the property $\delta_0 + \delta_1 = 0.5$. Floating-point precision errors in calculating `position1` from `position0` should be minimized by using the exact offset addition `position0 + 0.5/size` as suggested in the source [S1].
- **Boundary Conditions**: The method assumes the texture sampler handles boundary conditions (e.g., clamp, repeat) appropriately for the trilinear fetches. The analytic derivative formula assumes the underlying linear samples are valid [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mix(a, b, t):
    """Linear interpolation: a * (1 - t) + b * t"""
    return a * (1.0 - t) + b * t

def triquadratic_reconstruction_with_analytic_derivatives(position, size, texture_sampler):
    """
    Reconstructs density and analytic gradient using triquadratic B-spline.
    
    Args:
        position (vec3): Continuous 3D position in volume space.
        size (vec3): Volume resolution (N_x, N_y, N_z).
        texture_sampler (function): Function that performs trilinear texture fetch.
        
    Returns:
        vec4: (normalized_gradient_x, normalized_gradient_y, normalized_gradient_z, density)
    """
    # 1. Calculate scaled position and fractional offset beta
    scaled_position = position * size - 0.5
    beta = scaled_position - round(scaled_position)
    
    # 2. Calculate weight g0 and offset delta0
    g0 = 0.5 - beta
    delta0 = (0.5 + beta) * 0.5
    
    # 3. Calculate sample positions
    position0 = position - delta0 / size
    position1 = position0 + 0.5 / size
    
    # 4. Fetch 8 trilinear samples
    # s0 components: (x0,y0,z0), (x0,y1,z0), (x0,y0,z1), (x0,y1,z1)
    s0 = vec4(
        texture_sampler(vec3(position0.x, position0.y, position0.z)),
        texture_sampler(vec3(position0.x, position1.y, position0.z)),
        texture_sampler(vec3(position0.x, position0.y, position1.z)),
        texture_sampler(vec3(position0.x, position1.y, position1.z))
    )
    
    # s1 components: (x1,y0,z0), (x1,y1,z0), (x1,y0,z1), (x1,y1,z1)
    s1 = vec4(
        texture_sampler(vec3(position1.x, position0.y, position0.z)),
        texture_sampler(vec3(position1.x, position1.y, position0.z)),
        texture_sampler(vec3(position1.x, position0.y, position1.z)),
        texture_sampler(vec3(position1.x, position1.y, position1.z))
    )
    
    # 5. Interpolate along X-axis
    s_xy0z0_xy1z0_xy0z1_xy1z1 = mix(s1, s0, g0.x)
    s_dxy0z0_dxy1z0_dxy0z1_dxy1z1 = s1 - s0
    
    # 6. Interpolate along Y-axis
    # Reorder components to align y-levels for mix
    # s_xy0z0_xy1z0_xy0z1_xy1z1 indices: 0:(y0,z0), 1:(y1,z0), 2:(y0,z1), 3:(y1,z1)
    # We want to mix (y0,z0) with (y0,z1) -> indices 0 and 2
    # And (y1,z0) with (y1,z1) -> indices 1 and 3
    # The source code uses a specific reordering:
    # vec4(val.yw, diff.yw) and vec4(val.xz, diff.xz)
    # This implies:
    # Component 0: mix(val.y, val.x) -> y1,z0 vs y0,z0? No, let's follow source exactly.
    # Source: mix(vec4(s_xy...y, s_xy...w, s_d...y, s_d...w), vec4(s_xy...x, s_xy...z, s_d...x, s_d...z), g0.y)
    # This mixes the 'high y' components (indices 1 and 3) with 'low y' components (indices 0 and 2).
    
    high_y = vec4(s_xy0z0_xy1z0_xy0z1_xy1z1.y, s_xy0z0_xy1z0_xy0z1_xy1z1.w,
                  s_dxy0z0_dxy1z0_dxy0z1_dxy1z1.y, s_dxy0z0_dxy1z0_dxy0z1_dxy1z1.w)
    low_y = vec4(s_xy0z0_xy1z0_xy0z1_xy1z1.x, s_xy0z0_xy1z0_xy0z1_xy1z1.z,
                 s_dxy0z0_dxy1z0_dxy0z1_dxy1z1.x, s_dxy0z0_dxy1z0_dxy0z1_dxy1z1.z)
    s_xyz0_xyz1_dxyz0_dxyz1 = mix(high_y, low_y, g0.y)
    
    # Calculate difference for Z-interpolation (Y-difference)
    # s_xdyz0_xdyz1 = val.yw - val.xz
    s_xdyz0_xdyz1 = s_xy0z0_xy1z0_xy0z1_xy1z1.yw - s_xy0z0_xy1z0_xy0z1_xy1z1.xz
    
    # 7. Interpolate along Z-axis
    # s_xyz0_xyz1_dxyz0_dxyz1 indices: 0:(z0), 1:(z1), 2:(z0_diff), 3:(z1_diff)
    # We mix z1 (indices 1,3) with z0 (indices 0,2)
    high_z = vec3(s_xyz0_xyz1_dxyz0_dxyz1.y, s_xyz0_xyz1_dxyz0_dxyz1.w, s_xdyz0_xdyz1.y)
    low_z = vec3(s_xyz0_xyz1_dxyz0_dxyz1.x, s_xyz0_xyz1_dxyz0_dxyz1.z, s_xdyz0_xdyz1.x)
    s_xyz_dxyz_xdyz = mix(high_z, low_z, g0.z)
    
    # 8. Calculate final X-derivative component
    s_xydz = s_xyz0_xyz1_dxyz0_dxyz1.y - s_xyz0_xyz1_dxyz0_dxyz1.x
    
    # 9. Return normalized gradient and density
    gradient = vec3(s_xyz_dxyz_xdyz.y, s_xyz_dxyz_xdyz.z, s_xydz)
    density = s_xyz_dxyz_xdyz.x
    
    return vec4(normalize(gradient), density)
```

## Subtopics

### [Trilinear Interpolation (Compressed/Linked)](2629-trilinear-interpolation-compressed-linked.md)
A variant of trilinear interpolation optimized for memory bandwidth. Choose when memory is the primary bottleneck and gradient continuity is not required.

### [Trilinear Gradient Interpolation](3470-trilinear-gradient-interpolation.md)
Estimates gradients using trilinear interpolation of precomputed gradient fields. Choose when gradients are stored explicitly and higher-order continuity is not needed.

### [Cubic Volume Interpolation](4278-cubic-volume-interpolation.md)
Uses cubic B-splines for higher-order continuity ($C^2$). Choose when maximum smoothness is required and texture fetch budget allows for more samples (e.g., 32 for analytic gradients).

### [Analytic Derivative of Tri-linear Interpolation](6919-analytic-derivative-of-tri-linear-interpolation.md)
Computes analytic derivatives of the trilinear function itself. Choose when only first-order continuity is acceptable and minimal computational cost is critical.

## Operating characteristics
- **Time Complexity**: Constant time per sample, dominated by 8 trilinear texture fetches and a fixed number of arithmetic operations [S1].
- **Memory Complexity**: Constant, no additional storage required beyond the volume texture [S1].
- **Performance**: On an nVidia GeForce GT 720M, prefiltered triquadratic B-spline interpolation achieved 11.87 fps for a 60x60x60 volume and 12.01 fps for an 80x80x80 volume, compared to 13.73 fps and 13.88 fps for trilinear interpolation [S1].
- **Strengths**: Provides $C^1$ continuous reconstruction and analytic gradients for free (same 8 samples). Significantly higher image quality than trilinear interpolation with central differencing [S1]. Less postaliasing artifacts than Nonseparable Catmull-Rom Spline Interpolation (NCRSI) [S1].
- **Limitations**: Slightly slower than trilinear interpolation. Lower continuity ($C^1$) and approximation order than tricubic B-splines [S1].
- **When to use**: Semitransparent volume rendering where gradients are needed for shading and higher-order continuity improves visual quality without prohibitive performance cost [S1].
- **When not to use**: When maximum smoothness ($C^2$) is required (use tricubic), or when texture fetches are extremely limited and trilinear is sufficient [S1].

## Background
The method was proposed in the paper "One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch" [S1]. It builds on the fast evaluation scheme for cubic B-splines by Sigg and Hadwiger [SH05], adapting it for quadratic B-splines to allow analytic gradient computation without extra texture fetches [S1]. The technique is especially suitable for semitransparent volume rendering where gradients are needed for shading computations for each sample along the rays [S1].

## Sources
[S1] One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch, https://doi.org/10.1111/cgf.14753, fetched 2026-11-05
