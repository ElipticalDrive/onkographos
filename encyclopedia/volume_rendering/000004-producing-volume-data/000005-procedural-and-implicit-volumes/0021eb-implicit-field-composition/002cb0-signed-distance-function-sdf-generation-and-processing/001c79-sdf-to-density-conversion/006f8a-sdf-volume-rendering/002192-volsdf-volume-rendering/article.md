# VolSDF Volume Rendering

Also called: VolSDF Density Transformation, VolumeSDFRenderer

## Overview
VolSDF is a volume rendering technique that converts Signed Distance Function (SDF) values into volumetric densities using learned scaling and shrinking coefficients, enabling surface reconstruction from multi-view images [S4]. It differs from its sibling [NeuS](3821-neudf.md) by explicitly learning parameters to transform the SDF into density, whereas NeuS constrains the cumulative distribution function (CDF) of the volume rendering to match a sigmoid shape [S4]. This method solves the problem of geometric bias inherent in standard volume rendering formulations when applied to SDFs, ensuring that the rendered surface aligns with the geometric zero-crossing [S1, unofficial].

## How it works
VolSDF performs volume rendering by sampling points along rays, querying an implicit function for distance and color, converting the distance to density, and aggregating colors using standard alpha compositing [S3, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Ray bundle (containing sample points and depths), implicit function $f(\mathbf{x})$ returning distance and color, configuration parameters $\alpha$ (alpha) and $\beta$ (beta) [S3, unofficial].
*   **Outputs:** Rendered color image of shape $(B, 3)$ where $B$ is the batch size, and optionally geometry information [S2, unofficial].

**Data Structures:**
*   **Sample Points:** A tensor of shape $(N \times ppr, 3)$ representing 3D coordinates along $N$ rays with $ppr$ points per ray [S3, unofficial].
*   **Field Outputs:** Contains `DENSITY` (shape $(N \times ppr, 1)$) and `COLOR` (shape $(N \times ppr, 3)$) [S1, S3, unofficial].
*   **Deltas:** Inter-sample distances along the ray, shape $(N, ppr, 1)$ [S3, unofficial].
*   **Transmittance:** Cumulative transmission along the ray, shape $(N, ppr, 1)$ [S3, unofficial].
*   **Weights:** Rendering weights for each sample, shape $(N, ppr, 1)$ [S3, unofficial].

**Parameters:**
*   $\alpha$ (alpha): Scaling parameter for SDF to density conversion. Defined in config as `cfg.alpha` [S2, S3, unofficial].
*   $\beta$ (beta): Sharpness parameter for SDF to density conversion. Defined in config as `cfg.beta` [S2, S3, unofficial].
*   `white_background`: Boolean flag for background color, default `False` if not in config [S3, unofficial].

**Steps:**
1.  **Ray Sampling:** Sample points along rays using a stratified sampler. Get the number of points per ray $ppr$ from the sampler [S3, unofficial].
2.  **Implicit Query:** Query the implicit function for distance and color at the sample points:
    $$ \text{distance}, \text{color} = f_{\text{implicit}}(\text{sample\_points}) $$
    Shapes: distance $(N \times ppr, 1)$, color $(N \times ppr, 3)$ [S3, unofficial].
3.  **SDF to Density Conversion:** Convert signed distance values to density using the $\alpha$ and $\beta$ parameters:
    $$ \text{density} = \text{sdf\_to\_density}(\text{distance}, \alpha, \beta) $$
    Shape: $(N \times ppr, 1)$ [S3, unofficial].
4.  **Depth and Delta Calculation:**
    *   Extract depth from `ray_bundle.sample_lengths[..., 0]` [S3, unofficial].
    *   Compute deltas from depth using `get_deltas_from_depth(depth)` [S3, unofficial]. Shape: $(N, ppr, 1)$ [S3, unofficial].
5.  **Reshaping:** Reshape density and color to $(N, ppr, 1)$ and $(N, ppr, C)$ respectively, where $C$ is the color channel count [S3, unofficial].
6.  **Transmittance Computation:** Compute transmittance $T$ from deltas and density:
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \text{density}_j \cdot \text{deltas}_j\right) $$
    Shape: $(N, ppr, 1)$ [S3, unofficial].
7.  **Weight Computation:** Compute rendering weights $W$:
    $$ W_i = T_i \times (1.0 - \exp(-\text{density}_i \times \text{deltas}_i + 10^{-10})) $$
    Shape: $(N, ppr, 1)$ [S3, unofficial].
8.  **Color Aggregation:** Aggregate colors using weights:
    $$ \text{final\_color} = \sum_{i=1}^{ppr} W_i \times \text{color}_i $$
    Shape: $(N, 3)$ [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def volsdf_render(ray_bundle, implicit_fn, alpha, beta):
    """
    Render images using VolSDF method.
    
    Args:
        ray_bundle: Object containing sample_points (N*ppr, 3) and sample_lengths (N, ppr, 2).
        implicit_fn: Function returning distance and color for given points.
        alpha: Scaling parameter for SDF to density.
        beta: Sharpness parameter for SDF to density.
        
    Returns:
        color: Rendered color image (N, 3).
    """
    N = ray_bundle.sample_lengths.shape[0]
    ppr = ray_bundle.sample_lengths.shape[1]
    color_agg = [[0.0, 0.0, 0.0] for _ in range(N)]

    # 1. Query implicit function for distance and color
    distances = []
    colors = []
    for pt in ray_bundle.sample_points:
        d, c = implicit_fn.get_distance_color(pt)
        distances.append(d)
        colors.append(c)

    # 2. Convert SDF to density
    # sdf_to_density formula not provided in sources [G]
    densities = [alpha * math.exp(-beta * abs(d)) for d in distances]

    # 3. Compute deltas from depth
    depths = ray_bundle.sample_lengths[:, :, 0]  # (N, ppr)
    deltas = [[0.0] + [depths[i][j] - depths[i][j-1] for j in range(1, ppr)] for i in range(N)]

    # 4. Compute transmittance and weights per ray
    for i in range(N):
        T = 1.0
        ray_color = [0.0, 0.0, 0.0]
        for j in range(ppr):
            d = densities[i * ppr + j]
            delta = deltas[i][j]
            density_delta = d * delta
            # T_i is transmittance before sample j
            weight = T * (1.0 - math.exp(-density_delta + 1e-10))
            ray_color[0] += weight * colors[i * ppr + j][0]
            ray_color[1] += weight * colors[i * ppr + j][1]
            ray_color[2] += weight * colors[i * ppr + j][2]
            # Update T for next sample
            T = T * math.exp(-density_delta)
        color_agg[i] = ray_color

    return color_agg
```

**Edge Cases and Pitfalls:**
*   **Precision:** A small epsilon ($10^{-10}$) is added to the exponent in weight computation to prevent numerical instability [S3, unofficial].
*   **Boundaries:** The handling of the first sample's delta and the background color (white vs. black) must be consistent with the training setup [S3, unofficial].
*   **Degenerate Input:** If the SDF distance is very large, the density becomes very small, potentially leading to underflow in transmittance calculations [G].

## Subtopics

### [NeuS Weight Function](3238-neus-weight-function.md)
The NeuS weight function is a volume rendering technique that derives an unbiased and occlusion-aware weight function $w(t)$ from a Signed Distance Function (SDF) $f(\mathbf{x})$ to reconstruct surfaces from multi-view images without explicit 3D supervision. It solves the problem of geometric bias inherent in standard volume rendering formulations when applied to SDFs, ensuring that the volume-rendered surface aligns precisely with the geometric SDF zero-crossing. Unlike its sibling [U-density Function](3695-u-density-function.md), which focuses on Unsigned Distance Fields, this method specifically addresses the asymmetry of SDFs to prevent the weight function from peaking before the actual surface intersection.

### [U-density Function](3695-u-density-function.md)
The U-density function is a rendering weight function designed for Unsigned Distance Fields (UDF) to ensure globally unbiased volume rendering. It solves the volume-surface gap inherent in naive extensions of Signed Distance Field (SDF) techniques to UDFs, specifically preventing redundant floating faces and irregular noises caused by improper weight distribution. Unlike the NeuS weight function, which violates the unbiased property for UDFs by allowing weight leakage to invisible surfaces, the U-density function concentrates rendering weight near the first surface intersection, ensuring the final color is derived solely from the visible surface geometry.

### [SDF-based Voxel Rendering](3728-sdf-based-voxel-rendering.md)
SDF-based Voxel Rendering determines voxel visibility by evaluating a Signed Distance Function (SDF) at each voxel center and drawing the voxel if the result is less than or equal to zero. It differs from ray-marching volume rendering by using a discrete grid traversal with a binary occupancy test based on the implicit field, rather than continuous integration of density along rays.

### [Adaptive Surfaceness Finetuning](4844-adaptive-surfaceness-finetuning.md)
Adaptive Surfaceness Finetuning refines density representation in Signed Distance Function (SDF) volume rendering by making the sharpness parameter $\beta$ spatially adaptive. It solves the degradation of rendering quality near fine-grained or transparent structures caused by a uniform $\beta$ by using the Eikonal loss as an indicator to increase surfaceness only where the SDF constraint is violated, preventing arbitrary density predictions. Unlike methods that optimize $\beta$ directly or use fixed functions, this approach relies on accumulated per-sample triplets to update a $512^3$ voxel grid.

### [Distance-Adjusted Eikonal Loss](5827-distance-adjusted-eikonal-loss.md)
Distance-Adjusted Eikonal Loss is a regularization technique used in Signed Distance Function (SDF) based neural rendering to enforce the geometric validity of the SDF while preventing the regularization from degrading background reconstruction quality. It modifies the standard Eikonal loss by applying per-sample weights inversely proportional to the square of the sample's distance from the camera, thereby downweighting the constraint in far-field regions. This approach allows the model to maintain well-defined surfaces in the foreground while behaving like a standard volume renderer in the background, avoiding the artifacts associated with uniform Eikonal regularization.

### [Stochastic Signed Distance Processes (SSDP)](24499-stochastic-signed-distance-processes-ssdp.md)
Stochastic Signed Distance Processes (SSDP) reformulate SDF-based volume rendering as probabilistic surface rendering by modeling the Signed Distance Field (SDF) along each ray as a stochastic process. Unlike VolSDF and NeuS, which map SDF values to local attenuation coefficients assuming independent particle transport, SSDP derives first-passage probabilities directly, handling spatially correlated geometry where the hazard rate depends on past survival history. It sets itself apart by replacing the deterministic SDF value with a first-passage-time distribution $f_{H_r}$ derived from a time-inhomogeneous Ornstein–Uhlenbeck process, enabling uncertainty quantification and robust surface reconstruction.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray and the number of rays, $O(N \times ppr)$, due to the sequential computation of transmittance and aggregation [S3, unofficial].
*   **Memory Complexity:** Linear with respect to the number of samples per ray and the number of rays, $O(N \times ppr)$, to store density, color, transmittance, and weights [S3, unofficial].
*   **Measured Performance:** Not given in the sources [S3, unofficial].
*   **Scaling:** Performance scales with the resolution of the implicit function and the number of samples per ray [S3, unofficial].
*   **Strengths:** It is alpha-invariant by default, tying the magnitude of the volume density function to its sharpness [S4].
*   **Limitations:** Requires careful tuning of $\alpha$ and $\beta$ parameters [S2, S3, unofficial]. The exact formula for SDF to density conversion is not explicitly provided in the sources, which may lead to implementation variations [S3, unofficial].

## Background
VolSDF was introduced as a method to perform volume rendering from Signed Distance Functions (SDFs) by learning scaling and shrinking coefficients on distance-transformed volume densities [S4]. It is part of the broader family of neural surface reconstruction techniques that use volume rendering to optimize implicit surfaces [S2, unofficial]. The method is often compared to NeuS, with both being alpha-invariant by default but differing in their approach to transforming SDFs into densities [S4].

## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S3] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S4] Alpha Invariance: On Inverse Scaling Between Distance and Volume Density in Neural Radiance Fields, https://www.youtube.com/watch?v=YQhBEXC464w, fetched 2026-10-31
