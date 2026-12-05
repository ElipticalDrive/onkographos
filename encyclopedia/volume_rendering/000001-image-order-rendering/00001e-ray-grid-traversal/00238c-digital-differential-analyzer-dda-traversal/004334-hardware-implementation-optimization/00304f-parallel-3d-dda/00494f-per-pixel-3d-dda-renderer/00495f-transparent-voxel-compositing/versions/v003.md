# Transparent Voxel Compositing

## Overview
Transparent Voxel Compositing is a rendering strategy for alpha-blended, additive, and Beer–Lambert volumetric voxels that relies on strict front-to-back traversal order to eliminate the need for depth sorting or Order-Independent Transparency (OIT) schemes [S1]. It is distinct from general OIT methods because it leverages the spatial coherence of voxel grids and the deterministic traversal of the parent [Per-pixel 3D-DDA Renderer](12466-per-pixel-3d-dda-renderer.md) to composite samples in a single pass [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, a voxel grid containing transparent materials, and a material palette defining per-voxel or per-instance properties [S1].
*   **Output:** The final pixel color $\mathbf{C}$ and accumulated transmittance $T$ [S1].

**Data Structures:**
*   **Material Palette:** A 256-entry lookup table used to drive per-instance, per-voxel, and world-terrain material properties [S1]. It supports mixed opaque-frame and glass models (e.g., static sprites, animated clips, glass walls, water) [S1].
*   **Color Function Callbacks:** Closure-based callbacks replace global state to support constant, jittered, position-dependent, and texture-mapped color functions [S1].

**Algorithm Steps:**
1.  **Traversal:** Iterate through voxels intersected by the ray in strict front-to-back order relative to the ray origin [S1].
2.  **Sample Evaluation:** For each visited voxel segment, evaluate material properties and color using the closure-based callback [S1]. Compute volumetric opacity weighted by the ray's path length through the voxel, causing filled clouds or volumes to appear denser at their core [S1].
3.  **Compositing:** Accumulate color and transmittance using front-to-back alpha blending [S1].
4.  **Termination:** Stop when the ray exits the voxel grid or transmittance falls below a threshold [G].

**Formulas:**
The accumulated color and transmittance update per sample as:
$$ \mathbf{C}_{\text{new}} = \mathbf{C}_{\text{old}} + T_{\text{old}} \cdot \alpha \cdot \mathbf{c} $$
$$ T_{\text{new}} = T_{\text{old}} \cdot (1 - \alpha) $$
where $\mathbf{c}$ is the sample color, $\alpha$ is the sample opacity, and $T$ is the transmittance [S1, G].

Volumetric opacity is derived via the Beer–Lambert law, weighting density by the ray's path length $\Delta t$ so filled clouds appear denser at their core [S1]:
$$ \alpha = 1 - \exp(-\sigma \cdot \Delta t) $$
where $\sigma$ is the volumetric density [G].

**Parameters:**
*   **Material Palette Size:** 256 entries [S1].
*   **Color Function Types:** Constant, jittered, position-dependent, texture-mapped [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Transmittance decay must be handled carefully to avoid premature termination in very transparent scenes [G].
*   **Boundary Conditions:** The traversal must correctly handle voxel boundaries to ensure no gaps or overlaps in the compositing order [G].

**Pseudocode:**
```python
import math

def transparent_voxel_compositing(ray_origin, ray_direction, voxel_iterator, material_palette):
    accumulated_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    for voxel in voxel_iterator:
        if transmittance < 1e-4:
            break
            
        material = material_palette[voxel.material_id]
        color = material.color_function(voxel.position, ray_direction)
        
        path_length = voxel.segment_length
        density = material.density
        opacity = 1.0 - math.exp(-density * path_length)
        
        accumulated_color[0] += transmittance * opacity * color[0]
        accumulated_color[1] += transmittance * opacity * color[1]
        accumulated_color[2] += transmittance * opacity * color[2]
        transmittance *= (1.0 - opacity)
        
    return accumulated_color
```

## Subtopics

### Sparse-Voxel Alpha Blending
A method to compute sample opacity and accumulate color/depth/transmittance for a ray passing through sparse voxels, using trilinear interpolation of geometry and exponential-linear activation for density [S2, unofficial]. Unlike NeRF, which stores every sample for back-propagation, SpaRV differentiates the compositing equation in a custom CUDA kernel where memory grows with the number of rays rather than samples [S2, unofficial].

**Steps:**
1.  **Query:** For a point $\mathbf{p}$ inside a voxel, obtain density by trilinear interpolation $\text{interp}(\mathbf{v}_{\text{geo}}, \mathbf{p})$ followed by exponential-linear activation [S2, unofficial].
2.  **Discretization:** Each ray–voxel intersection segment is discretized into $K$ midpoint samples. The $k$-th sample in the $i$-th intersected voxel is at $\mathbf{x}_{i,k}$ with spacing $\Delta t_i$ [S2, unofficial].
3.  **Color Evaluation:** Evaluate view-dependent color $\mathbf{c}_{i,k}$ at $\mathbf{x}_{i,k}$. The DC component ($\text{SH}_0$) is trilinearly interpolated from vertex-stored coefficients, while higher-order SH coefficients are shared by the voxel. Combine via spherical harmonic evaluation [S2, unofficial].
4.  **Accumulation:** Accumulate color using front-to-back alpha blending [S2, unofficial].

**Formulas:**
Sample opacity:
$$ \alpha_{i,k} = 1 - \exp \left( -\Delta t_i \exp \text{lin}(\text{interp}(\mathbf{v}_{\text{geo}_i}, \mathbf{x}_{i,k})) \right) $$
Accumulated color:
$$ \mathbf{C} = \sum_{i=1}^N \sum_{k=1}^K T_{i,k} \alpha_{i,k} \mathbf{c}_{i,k} $$
where $T_{i,k} = \prod_{(j,l) \prec (i,k)} (1 - \alpha_{j,l})$ and $\prec$ denotes ray-marching sampling order [S2, unofficial].

**Parameters:**
*   $N$: Number of intersected voxels along the ray.
*   $K$: Number of midpoint samples per voxel segment [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:** Eliminates the overhead of depth sorting and OIT buffers. Supports complex volumetric effects (smoke, fire, glass) with a single pass [S1]. Closure-based shading allows flexible material definitions without global state [S1].
*   **Limitations:** Requires strict front-to-back traversal order, which is naturally provided by the DDA [S1]. Performance depends on the density of the voxel grid and the number of samples per voxel in sparse variants [S2, unofficial].
*   **When to use:** Ideal for rendering volumetric scenes (clouds, fog, fire) and transparent objects (glass, water) where order-independent transparency is not required due to the spatial coherence of the voxel grid [S1].

## Background
Transparent Voxel Compositing is implemented in the `roxlap` engine, specifically in the CPU renderer which is feature-complete with voxel terrain, animated sprites, and world-voxel lighting [S1]. The method supports runtime voxel editing (carve/fill spans, cubes, rectangles, spheres) and is byte-equality validated against `voxlap` C's `setspans` [S1]. The 256-entry material palette and closure-based color callbacks were introduced to replace the global-state dance of the original engine [S1].

## Sources
[S1] roxlap-cli 0.32.0, https://docs.rs/crate/roxlap-cli/latest, fetched 2026-10-29
[S2] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
