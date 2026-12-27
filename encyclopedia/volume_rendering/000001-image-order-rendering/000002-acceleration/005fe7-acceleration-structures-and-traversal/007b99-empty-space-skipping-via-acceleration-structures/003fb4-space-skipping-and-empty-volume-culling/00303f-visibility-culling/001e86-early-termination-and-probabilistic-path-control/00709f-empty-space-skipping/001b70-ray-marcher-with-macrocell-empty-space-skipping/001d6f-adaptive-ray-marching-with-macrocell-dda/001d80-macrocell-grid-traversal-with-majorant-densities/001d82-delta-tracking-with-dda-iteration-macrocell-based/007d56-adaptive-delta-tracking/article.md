# Adaptive Delta Tracking

Also called: Adaptive Delta Tracking with Macrocells

## Overview
Adaptive Delta Tracking is a volume rendering method that replaces standard fixed-step Delta Tracking within macrocells with adaptive step-size control to improve sampling efficiency in heterogeneous unstructured grids [S1, unofficial]. It builds on [Delta Tracking with DDA Iteration (Macrocell-based)](1534-delta-tracking-with-dda-iteration-macrocell-based.md) by using macrocell traversal for coarse acceleration while refining ray marching inside the active macrocell to adapt to local density variations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Unstructured volume data (tetrahedra, pyramids, wedges, hexahedra), vertex positions, scalar field values, macrocell grid dimensions, transfer function texture, camera parameters, and frame buffer [S1, unofficial].
*   **Outputs:** Accumulated color and opacity in a frame buffer [S1, unofficial].

**Data Structures:**
The implementation uses OptiX/OWL structures [S1, unofficial]. Key layouts include:
1.  **LaunchParams:** `accumBuffer` (`OWL_FLOAT4` buffer of size `fbSize.x * fbSize.y`), `frameID` (`OWL_INT`), `triangleTLAS` (`OWL_GROUP`), `camera.org`, `camera.llc`, `camera.horiz`, `camera.vert` (`float3` camera parameters), `volume.elementTLAS` (`OWL_GROUP`), `volume.macrocellTLAS` (`OWL_GROUP`), `volume.macrocellDims` (`OWL_INT3`), `volume.dt` (`float`), `volume.globalBoundsLo`, `volume.globalBoundsHi` (`float4`), `transferFunction.xf` (`cudaTextureObject_t`), `transferFunction.volumeDomain` (`float2`), `transferFunction.opacityScale` (`float`) [S1, unofficial].
2.  **UnstructuredElementData:** `tetrahedra`, `pyramids`, `hexahedra`, `wedges` (`OWL_BUFFER`), `bytesPerIndex` (`uint`), `vertices` (`OWL_BUFFER`), `scalars` (`OWL_BUFFER`), `offset` (`ulong`), `numTetrahedra`, `numPyramids`, `numWedges`, `numHexahedra` (`ulong`), `maxima` (`OWL_BUFFER`), `bboxes` (`OWL_BUFFER`) [S1, unofficial].
3.  **TriangleData:** `vertices` (`OWL_BUFFER`), `indices` (`OWL_BUFFER`), `color` (`float3`) [S1, unofficial].
4.  **MacrocellData:** `bboxes` (`OWL_BUFFER`), `maxima` (`OWL_BUFFER`) [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Create OptiX context and module [S1, unofficial]. Set ray type count to 2 and payload values to 32 [S1, unofficial]. Define geometry types: `macrocellType` (User-defined), element types (`tetrahedraType`, `pyramidType`, `wedgeType`, `hexahedraType` as User-defined), and `triangleType` (Triangles) [S1, unofficial]. Assign intersection programs: Macrocell ray 1 to `MacrocellIntersection`, Macrocell ray 0 to `VolumeIntersection`, element types ray 0 to point query programs (`TetrahedraPointQuery`, etc.) [S1, unofficial]. Assign bounds programs for all geometry types [S1, unofficial]. Assign closest hit programs: `TriangleClosestHit` for triangles, `AdaptiveDeltaTracking` for macrocells [S1, unofficial].
2.  **Acceleration Structure Build:** Compute macrocell grid from vertices and scalars using `BuildMacrocellGrid` [S1, unofficial]. Store `numMacrocells*2` floats for bboxes and `numMacrocells` floats for majorants [S1, unofficial]. Create `macrocellBLAS` with `OPTIX_BUILD_FLAG_PREFER_FAST_TRACE` [S1, unofficial]. Create `macrocellTLAS` containing `macrocellBLAS` [S1, unofficial]. For each element type (tets, pyrs, wedges, hexes): create device buffers for element data, vertices, scalars [S1, unofficial]. Create user geometry with `OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION` [S1, unofficial]. Set buffers for indices, vertices, scalars, offsets, and counts [S1, unofficial]. Build BLAS [S1, unofficial].
3.  **Ray Generation:** For each pixel, generate a ray origin and direction based on camera parameters [S1, unofficial]. Initialize ray payload (`prd`) with `t0=0`, `t1=1e20`, `tHit=1e20`, `rgba=0`, `shadowRay=false` [S1, unofficial]. Pack payload into OptiX payload registers [S1, unofficial].
4.  **Volume Traversal (Macrocell Level):** Trace ray against `volume.macrocellTLAS` [S1, unofficial]. If a macrocell is hit, invoke `AdaptiveDeltaTracking` (Closest Hit for macrocell ray 0) [S1, unofficial].
5.  **Adaptive Delta Tracking (Inside Macrocell):** The method uses adaptive step sizes for ray marching through unstructured volume data [S1, unofficial]. It samples scalar values at the current ray position using point query programs on underlying unstructured elements [S1, unofficial]. It evaluates absorption/scattering coefficients and uses an adaptive step size based on local coefficients and the macrocell majorant [S1, unofficial]. It performs probabilistic step selection and accumulates color and opacity using the over operator [S1, unofficial]. It advances the ray and repeats until the ray exits the macrocell or is terminated [S1, unofficial].
6.  **Color Accumulation:** Map scalar values to color and opacity using the transfer function [S1, unofficial]. Composite color using the over operator [S1, unofficial]. Accumulate into `accumBuffer` and write to `fbPtr` [S1, unofficial].

**Formulas:**
Transfer function mapping:
$$ \text{remapped} = \frac{f - \text{volumeDomain}_x}{\text{volumeDomain}_y - \text{volumeDomain}_x} $$
$$ \text{xf} = \text{tex2D}(\text{transferFunction.xf}, \text{remapped}, 0.5) $$
$$ \text{xf}.w \ *= \text{transferFunction.opacityScale} $$ [S1, unofficial]

Over operator (color):
$$ C_{\text{out}} = C_{\text{in}} + C_x A_x (1 - A_{\text{in}}) $$ [S1, unofficial]

Over operator (alpha):
$$ A_{\text{out}} = A_{\text{in}} + (1 - A_{\text{in}}) A_x $$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def AdaptiveDeltaTracking(ray_origin, ray_direction, t_min, t_max, macrocell_maxima, element_data, transfer_fn, opacity_scale):
    # [G] Adaptive step-size control replaces fixed-step Delta Tracking
    # The exact adaptive formula is not provided in the source text.
    # Standard Delta Tracking uses: delta_t = -ln(R) / sigma_t_max
    # Adaptive likely adjusts sigma_t_max or uses local sigma_t.
    t_current = t_min
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0

    while t_current < t_max:
        # [G] Sample scalar at current ray position via point query on elements
        scalar = sample_scalar_at_ray(ray_origin, ray_direction, t_current, element_data)
        sigma_t = evaluate_sigma_t(scalar)

        # [G] Adaptive step calculation
        r = random.random()
        if sigma_t > 0:
            delta_t = -math.log(r) / sigma_t
        else:
            delta_t = t_max - t_current

        delta_t = min(delta_t, t_max - t_current)

        # Evaluate segment properties
        color_sample = evaluate_color(scalar, transfer_fn, opacity_scale)
        alpha_sample = 1.0 - math.exp(-sigma_t * delta_t)

        # Composite using over operator
        acc_color = [
            acc_color[i] + color_sample[i] * alpha_sample * (1.0 - acc_alpha)
            for i in range(3)
        ]
        acc_alpha = acc_alpha + (1.0 - acc_alpha) * alpha_sample

        if acc_alpha > 0.99:
            break

        t_current += delta_t

    return acc_color, acc_alpha

def sample_scalar_at_ray(origin, direction, t, element_data):
    # [G] Point query on unstructured elements (tets, pyrs, wedges, hexes)
    return element_data.get_scalar_at_point(origin + direction * t)

def evaluate_sigma_t(scalar):
    # [G] Maps scalar to extinction coefficient
    return scalar * 0.5

def evaluate_color(scalar, transfer_fn, opacity_scale):
    # Transfer function mapping from source
    vol_domain = transfer_fn.volume_domain
    remapped = (scalar - vol_domain[0]) / (vol_domain[1] - vol_domain[0])
    # [G] tex2D lookup simulated
    xf = transfer_fn.sample(remapped, 0.5)
    xf[3] *= opacity_scale
    return xf[:3]
```

**Parameters:**
*   `accumBuffer`: Accumulation buffer for frame accumulation, type `OWL_FLOAT4`, size `fbSize.x * fbSize.y` [S1, unofficial].
*   `frameID`: Frame identifier, type `OWL_INT` [S1, unofficial].
*   `triangleTLAS`: Top-level acceleration structure for triangle geometry, type `OWL_GROUP` [S1, unofficial].
*   `volume.macrocellTLAS`: Top-level acceleration structure for macrocells, type `OWL_GROUP` [S1, unofficial].
*   `volume.macrocellDims`: Macrocell grid dimensions, type `OWL_INT3` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Ray direction normalization handles near-zero components by clamping to `1e-5` [S1, unofficial].
*   **Transfer Function Domain:** Values outside `volumeDomain` return a default magenta color with zero opacity [S1, unofficial].
*   **Shadow Rays:** If enabled, shadow rays are traced from the hit point to the light, with occlusion handled by `shadowPrd.rgba.w` [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of macrocells traversed and the adaptive steps taken within each [S1, unofficial]. Adaptive tracking reduces steps in low-density regions compared to fixed-step methods using a global majorant, but adds overhead for scalar sampling and step-size calculation [S1, unofficial].
*   **Memory Complexity:** Requires storage for macrocell BLAS/TLAS, element BLAS/TLAS, and buffers for vertices, scalars, and majorants [S1, unofficial]. The macrocell grid size is determined by `volume.macrocellDims` [S1, unofficial].
*   **Performance:** Implemented using OptiX/OWL, leveraging hardware-accelerated ray tracing for macrocell traversal [S1, unofficial].
*   **Strengths:** Handles sparse and heterogeneous unstructured volumes efficiently by skipping empty macrocells and adapting to local density variations [S1, unofficial].
*   **Limitations:** Requires complex acceleration structure setup and point query implementations for unstructured elements [S1, unofficial]. The exact performance gain from adaptivity depends on the variance of the scalar field [S1, unofficial].

## Background
Adaptive Delta Tracking is implemented in the `deltaVis` project by Alpers, using the OptiX/OWL framework [S1, unofficial]. It is designed for visualizing unstructured volume data, such as finite element simulation results, where traditional grid-based methods are less efficient [S1, unofficial]. The method adapts the classic Delta Tracking (Russian Roulette) technique to work within a macrocell-based acceleration structure, allowing for efficient traversal of large, sparse datasets [S1, unofficial].

## Sources
[S1] alpers-git/deltaVis, https://github.com/alpers-git/deltaVis, fetched 2026-11-03 (unofficial)
