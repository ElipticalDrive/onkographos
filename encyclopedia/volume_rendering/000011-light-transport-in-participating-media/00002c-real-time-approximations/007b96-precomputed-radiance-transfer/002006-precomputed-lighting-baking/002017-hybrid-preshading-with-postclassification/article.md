# Hybrid Preshading with Postclassification

Also called: Hybrid Classification and Shading

## Overview
Hybrid Preshading with Postclassification is a real-time volume rendering optimization that decouples classification from shading to balance visual fidelity and performance [S1]. It solves the trade-off between the speed of preclassification/preshading (which requires opacity-weighted interpolation to avoid artifacts) and the visual quality of postclassification/postshading (which is computationally expensive) [S1]. Unlike its siblings, it performs classification after interpolation (postclassification) to ensure accurate material assignment, but performs shading before interpolation (preshading) using a precomputed reflectance map to maintain high rendering speeds [S1].

## How it works
**Inputs:**
- Volume data storing scalar density values [S1].
- Transfer function mapping density to color and opacity [S1].
- Set of 8192 quantized space directions [S1].
- Rendering parameters: sampling rate $\Delta s$, image resolution, and pixel subdivisions [S1].

**Outputs:**
- Rendered image with volumetric shading [S1].

**Data Structures:**
1. **Volume Grid:** 3D grid storing scalar density values [S1].
2. **Gradient Map:** Precomputed for each voxel [S1]. The gradient vector $\nabla V$ at each voxel is quantized to one of 8192 discrete space directions [S1].
   - **Layout:** For each voxel $(i, j, k)$, store an integer index $d \in [0, 8191]$ representing the quantized gradient direction [S1].
3. **Preshaded Reflectance Map:** A lookup table storing the shaded color for each of the 8192 quantized directions [S1].
   - **Layout:** Array of size 8192, where each entry contains the RGB color resulting from applying the lighting model to the base material color for that specific direction [S1].
   - **Generation:** Before rendering, for each of the 8192 directions, the algorithm computes the shading result and stores it in the map [S1].

**Steps:**
1. **Precomputation (Gradient Quantization):** Compute the gradient $\nabla V$ for every voxel in the volume [S1]. Quantize each gradient vector to the nearest of the 8192 predefined space directions [S1]. Store the index of this direction in the Gradient Map for each voxel [S1].
2. **Precomputation (Preshaded Reflectance Map):** Apply shading on every quantized direction before every rendering to generate a preshaded reflectance map [S1].
3. **Rendering (Ray Marching):** For each pixel, cast a ray through the volume [S1]. Sample the volume along the ray [S1].
4. **Vertex Retrieval:** Identify the 8 voxels surrounding the current sampling point [S1]. For each of the 8 vertices, retrieve its precomputed gradient direction index [S1]. Look up the shaded color from the Preshaded Reflectance Map using the index [S1].
5. **Color Interpolation:** Perform trilinear interpolation of the 8 preshaded vertex colors at the sampling location [S1].
6. **Density and Opacity Interpolation:** Perform trilinear interpolation of the density and opacity values at the sampling location [S1].
7. **Postclassification:** Use the interpolated density to determine the final opacity and color contribution, applying the transfer function after interpolation [S1].
8. **Compositing:** Composite the resulting color and opacity along the ray using standard front-to-back volume integration [G].

**Parameters:**
- Number of quantized space directions: 8192 [S1].
- Sampling rate $\Delta s = 0.5$ (distance between consecutive interpolations), allowing between two and four samplings along a ray within a cell [S1].
- Image resolution: $512 \times 512$ pixels [S1].
- Pixel subdivisions and precomputed rays: Fixed to $16 \times 16$ [S1].
- Data precision: Color and opacity are computed on 16-bit unsigned integers [S1].

**Edge Cases and Pitfalls:**
- **Artifacts:** Mueller et al. reported bad artifacts with preshading and postclassification, but this implementation shows no visible artifacts, suggesting the previous interpretation may be erroneous [S1].
- **Interpolation Requirement:** Preclassification/preshading requires opacity-weighted color interpolation to avoid artifacts, which this hybrid method avoids by deferring classification [S1].
- **Hardware Limitations:** SIMD extensions (MMX, SSE, or 3DNow!) are used to improve memory copying and trilinear interpolation [S1]. Code running on MMX-only processors cannot perform line equation tests, causing minor artifacts on the image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear(values, t):
    """Standard trilinear interpolation over 8 corner scalar values [G]."""
    x, y, z = t
    fx, fy, fz = x - math.floor(x), y - math.floor(y), z - math.floor(z)
    v000, v100, v010, v110, v001, v101, v011, v111 = values
    c00 = v000 + fx * (v100 - v000)
    c10 = v010 + fx * (v110 - v010)
    c01 = v001 + fx * (v101 - v001)
    c11 = v011 + fx * (v111 - v011)
    c0 = c00 + fy * (c10 - c00)
    c1 = c01 + fy * (c11 - c01)
    return c0 + fz * (c1 - c0)

def interpolate_rgb(colors, t):
    """Trilinearly interpolate 8 RGB vertex colors [G]."""
    r_vals = [c[0] for c in colors]
    g_vals = [c[1] for c in colors]
    b_vals = [c[2] for c in colors]
    return (trilinear(r_vals, t), trilinear(g_vals, t), trilinear(b_vals, t))

def compute_gradient(volume, i, j, k):
    """Compute central difference gradient at voxel (i, j, k) [G]."""
    H, W, D = len(volume), len(volume[0]), len(volume[0][0])
    def clamp(v, size): return max(0, min(size - 1, v))
    dx = volume[clamp(i+1, H)][j][k] - volume[clamp(i-1, H)][j][k]
    dy = volume[i][clamp(j+1, W)][k] - volume[i][clamp(j-1, W)][k]
    dz = volume[i][j][clamp(k+1, D)] - volume[i][j][clamp(k-1, D)]
    return (dx, dy, dz)

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0, 0, 0)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def precompute_gradient_map(volume, directions):
    """Quantize volume gradients to 8192 discrete directions [S1]."""
    N = len(directions)
    H, W, D = len(volume), len(volume[0]), len(volume[0][0])
    gradient_map = [[[0] * D for _ in range(W)] for _ in range(H)]
    for i in range(H):
        for j in range(W):
            for k in range(D):
                grad = normalize(compute_gradient(volume, i, j, k))
                best_idx, best_dot = 0, -float('inf')
                for d in range(N):
                    val = dot(grad, directions[d])
                    if val > best_dot:
                        best_dot, best_idx = val, d
                gradient_map[i][j][k] = best_idx
    return gradient_map

def precompute_reflectance_map(base_color, directions):
    """Apply shading to every quantized direction before rendering [S1]."""
    N = len(directions)
    reflectance_map = [None] * N
    for d in range(N):
        # Standard diffuse lighting approximation with a fixed light direction [G]
        light_dir = (0, 0, 1)
        intensity = max(0.0, dot(directions[d], light_dir))
        reflectance_map[d] = (base_color[0] * intensity, base_color[1] * intensity, base_color[2] * intensity)
    return reflectance_map

def render_volume(volume, gradient_map, reflectance_map, transfer_function, delta_s, ray_origin, ray_dir):
    """Hybrid rendering: postclassification with preshaded vertex interpolation [S1]."""
    H, W, D = len(volume), len(volume[0]), len(volume[0][0])
    r_acc, g_acc, b_acc, alpha_acc = 0.0, 0.0, 0.0, 0.0
    t = 0.0
    max_dist = max(H, W, D)
    while t < max_dist:
        x, y, z = ray_origin[0] + t * ray_dir[0], ray_origin[1] + t * ray_dir[1], ray_origin[2] + t * ray_dir[2]
        ix, iy, iz = int(x), int(y), int(z)
        ix = max(0, min(H - 1, ix))
        iy = max(0, min(W - 1, iy))
        iz = max(0, min(D - 1, iz))

        indices = []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    indices.append((
                        max(0, min(H - 1, ix + dx)),
                        max(0, min(W - 1, iy + dy)),
                        max(0, min(D - 1, iz + dz))
                    ))

        preshaded_colors = []
        densities = []
        opacities = []
        for idx in indices:
            gi = gradient_map[idx[0]][idx[1]][idx[2]]
            preshaded_colors.append(reflectance_map[gi])
            densities.append(volume[idx[0]][idx[1]][idx[2]])
            opacities.append(transfer_function.get_opacity(densities[-1]))

        local_t = (x - ix, y - iy, z - iz)
        interp_color = interpolate_rgb(preshaded_colors, local_t)
        interp_density = trilinear(densities, local_t)
        interp_opacity = trilinear(opacities, local_t)

        alpha_c = interp_opacity
        if alpha_c > 0:
            r_acc += interp_color[0] * alpha_c * (1.0 - alpha_acc)
            g_acc += interp_color[1] * alpha_c * (1.0 - alpha_acc)
            b_acc += interp_color[2] * alpha_c * (1.0 - alpha_acc)
            alpha_acc += alpha_c * (1.0 - alpha_acc)
        t += delta_s
    return (int(r_acc * 255), int(g_acc * 255), int(b_acc * 255))
```

## Subtopics

### [Fast Two-Pass Shading](2311-fast-two-pass-shading.md)
Fast Two-Pass Shading is a rendering optimization that avoids redundant per-fragment computations—specifically volume texture access, classification, and lighting—by sharing intermediate results between pixels covered by the same splat. It decouples the classification and illumination steps from the geometric filtering step by storing intermediate results in a render target (P-buffer).

### [Congradient Shading](2341-congradient-shading.md)
Congradient shading is a real-time volumetric shading acceleration technique that defines the surface orientation of a voxel as one of a finite set of local gradients, enabling a fast table-driven mechanism. It solves the performance bottleneck of per-voxel normal calculation and lighting integration by integrating shading into the projection pipeline, generating "congradient values" (concatenated color and gradient data) that serve as direct indices to a precomputed illumination look-up table. Unlike sibling methods that may perform shading in a separate post-processing stage or require complex normal quantization, congradient shading operates as a pipeline with the viewing process, accruing no additional time for shading because the congradient calculation time is much less than the projection time. It builds on [Hybrid Preshading with Postclassification](2171-hybrid-preshading-with-postclassification.md) by preshading volume gradients and associating a quantized space direction index with every voxel.

### [Fake Phong Illumination via Normal Quantization](5846-fake-phong-illumination-via-normal-quantization.md)
Fake Phong Illumination via Normal Quantization is a real-time approximation technique for volume rendering that replaces per-voxel Phong lighting calculations with a pre-computed color lookup table indexed by quantized surface normals. It solves the performance bottleneck of interactive volumetric rendering by moving the computational cost of the Phong equation to a pre-processing stage, allowing rendering to proceed via simple texture mapping. Unlike real-time Phong illumination which calculates lighting dynamically for every sample, this method sacrifices image fidelity to achieve speed, specifically introducing directional aliasing artifacts due to the discrete nature of the normal vector quantization.

### [Hybrid Gradient Computation](7505-hybrid-gradient-computation.md)
A technique to compute gradient directions for lighting that adaptively align with post-classified density variations while using pre-computed gradient directions for sampling, avoiding the need for two-sided lighting. It differs from standard pre-classified gradients by flipping normals to ensure single-sided lighting correctly illuminates low-scalar-value regions (like dentin) without lighting back-facing surfaces.

## Operating characteristics
- **Time Complexity:** The per-voxel shading cost is reduced to a table lookup during rendering, as shading is precomputed [S1]. The rendering loop performs trilinear interpolation of the preshaded vertex colors, density, and opacity at each sampling step [S1]. The precomputation phase is $O(8192 \cdot V)$ where $V$ is the number of voxels, but this is done once [S1].
- **Memory Complexity:** Requires storage for the volume data, the gradient map (1 integer per voxel), and the preshaded reflectance map (8192 colors) [S1]. With 8192 directions, the reflectance map remains small [S1].
- **Performance:** Benchmarks were performed on platforms using MMX, SSE, or 3DNow! SIMD extensions for memory copying and trilinear interpolation [S1]. The method allows high-quality rendering on $512 \times 512$ images with up to 4x zoom without visible noise [S1].
- **Strengths:** Combines the speed of preshading with the visual quality of postclassification [S1]. Avoids the artifacts associated with preclassification/preshading (which requires opacity-weighted interpolation) and the slowness of postclassification/postshading [S1].
- **Limitations:** Relies on quantization of gradient directions [S1]. The claim of "no artifacts" contradicts Mueller et al., suggesting potential sensitivity to specific volume characteristics or transfer functions [S1].

## Background
Described in [S1], the method addresses the limitations of traditional preclassification/preshading and postclassification/postshading approaches by proposing a hybrid strategy [S1]. The authors argue against the interpretation by Mueller et al. that preshading and postclassification inherently produce bad artifacts, claiming their implementation shows no visible artifacts [S1]. The technique is part of a broader effort to optimize real-time volume rendering using SIMD instructions and precomputed data structures [S1].

## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
