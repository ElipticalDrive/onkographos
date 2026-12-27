# LerpedSpheres

Also called: SDF Blending, Smooth Union SDF Generation

## Overview
LerpedSpheres generates a 3D density field by blending the signed distances of multiple spheres using a smooth minimum function, optionally perturbed by noise [S1, unofficial].

## How it works
**Inputs:**
- List of spheres, each defined by center $C_i$ and radius $R_i$ [S1, unofficial].
- Bounding box of the scene or list of spheres [S1, unofficial].
- Voxel size $v$ [S1, unofficial].
- Blend factor $\beta$ (smoothness control) [S1, unofficial].
- Noise amplitude $A$ (optional) [S1, unofficial].

**Outputs:**
- A 3D density field (voxel grid) where each voxel stores a scalar density value [S1, unofficial].

**Data Structures:**
- `DensityField`: A 3D array of floats [S1, unofficial].
  - Dimensions: $N_x = \lceil \frac{size_x}{v} \rceil + 1$, $N_y = \lceil \frac{size_y}{v} \rceil + 1$, $N_z = \lceil \frac{size_z}{v} \rceil + 1$ [S1, unofficial].
  - Voxel size: $v$ [S1, unofficial].
  - Layout: 3D array indexed by $(i, j, k)$ [G].

**Steps:**
1. **Compute Bounding Box:** Calculate the bounding box containing all spheres by expanding each sphere's center by its radius in all axes [S1, unofficial].
2. **Initialize Field:** Create the `DensityField` with dimensions calculated in Step 1 and voxel size $v$ [S1, unofficial].
3. **Iterate Voxels:** Loop over all voxel indices $(i, j, k)$ from $0$ to $N_x-1$, $N_y-1$, $N_z-1$ [S1, unofficial].
4. **Compute Voxel Center:** Calculate the world position of the voxel center: $P = B_{min} + (i \cdot v, j \cdot v, k \cdot v)$, where $B_{min}$ is the minimum corner of the bounding box [S1, unofficial].
5. **Compute Signed Distances:** For each sphere $i$: $d_i = \| P - C_i \| - R_i$, where $\| \cdot \|$ is the Euclidean norm [S1, unofficial].
6. **Blend Distances:** If $\beta < 0.01$, use the simple minimum distance across all spheres [S1, unofficial]. Otherwise, iteratively blend distances using `SmoothUnion(min_dist, signed_dist, blend_factor)`, initializing `min_dist` with the first sphere's distance [S1, unofficial].
7. **Apply Noise (Optional):** Perturb the final density by adding noise scaled by $A$ [S1, unofficial].
8. **Store Density:** Assign the computed density to `DensityField[i][j][k]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def smooth_union(a, b, k):
    # [G] Standard smooth minimum function approximation
    h = max(k - abs(a - b), 0.0)
    return min(a, b) - h * h / (4.0 * k)

def generate_lerped_spheres(spheres, bounding_box_lo, bounding_box_hi, voxel_size, blend_factor, noise_amplitude):
    size_x = bounding_box_hi[0] - bounding_box_lo[0]
    size_y = bounding_box_hi[1] - bounding_box_lo[1]
    size_z = bounding_box_hi[2] - bounding_box_lo[2]
    
    Nx = math.ceil(size_x / voxel_size) + 1
    Ny = math.ceil(size_y / voxel_size) + 1
    Nz = math.ceil(size_z / voxel_size) + 1
    
    density_field = [[[0.0 for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                pos_x = bounding_box_lo[0] + i * voxel_size
                pos_y = bounding_box_lo[1] + j * voxel_size
                pos_z = bounding_box_lo[2] + k * voxel_size
                pos = [pos_x, pos_y, pos_z]
                
                signed_dists = []
                for sphere in spheres:
                    dist = math.sqrt((pos[0]-sphere.center[0])**2 + 
                                     (pos[1]-sphere.center[1])**2 + 
                                     (pos[2]-sphere.center[2])**2)
                    signed_dist = dist - sphere.radius
                    signed_dists.append(signed_dist)
                
                if blend_factor < 0.01:
                    final_dist = min(signed_dists)
                else:
                    min_dist = signed_dists[0]
                    for d in signed_dists[1:]:
                        min_dist = smooth_union(min_dist, d, blend_factor)
                    final_dist = min_dist
                
                # [Comment] Noise perturbation function not provided in sources.
                density_field[i][j][k] = final_dist
                
    return density_field
```

**Parameters:**
- `blend_factor`: Controls the smoothness of the union between spheres [S1, unofficial]. Typical value: Not given in the sources.
- `noise_amplitude`: Amplitude of the added noise perturbation [S1, unofficial]. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
- If `blend_factor < 0.01`, the method uses the simple minimum distance across all spheres [S1, unofficial].
- The bounding box must contain all spheres, expanded by their radii in all axes [S1, unofficial].
- Precision issues may arise if voxel size is too large relative to sphere radii, leading to aliasing [G].

## Subtopics

### Wheel SDF with LOD
Generates a Signed Distance Field for a wheel, including tire tread details and rim geometry, with Level of Detail (LOD) based on distance [S2, unofficial]. It initializes `matId = MAT_RUBBER` and `w` with a cylinder SDF `sdCylinder(wp, vec3(-.1, 0,0), vec3(.1, 0,0), .32) - .03` [S2, unofficial]. It calculates rim geometry by transforming `wp *= 0.95`, applying polar modulo `pModPolar(wp.yz, 7., 1.)`, and calculating `cap` [S2, unofficial]. It refines `cap` with spoke bevels, gradients, and center details using `map01` and `step` [S2, unofficial]. It updates `w = min(w, cap)` and adds concavity `w += S(.3, .0, dist)*.025` [S2, unofficial]. It returns `vec2(w, matId)` [S2, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Exact geometric representation, smooth blending, optional noise for organic look [S1, unofficial].
- Limitations: Requires explicit bounding box, blend factor tuning needed for smoothness [S1, unofficial].
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
- Origin: Not given in the sources.
- History and development: Not given in the sources.
- Where it is used: Not given in the sources.

## Sources
[S1] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S2] Aoi-U/RayMarcher, https://github.com/Aoi-U/RayMarcher, fetched 2026-11-03 (unofficial)
