# Extinction-based Shadow and Scattering Approximation

Also called: Cone approximation via SAT, Extinction SAT queries

## Overview
A technique to approximate directional shadows and light scattering by computing the extinction of light intensity for voxels using a 3D Summed Area Table (SAT), avoiding the propagation of illumination from outside the volume [S1, unofficial]. It differs from half-angle slicing methods by handling any type and multiple light sources, and from propagation methods by computing voxel extinction directly [S1, unofficial]. It builds on [Lighting and Shading](24131-lighting-and-shading.md).

## How it works
**Inputs:** Extinction field $\sigma_t(\mathbf{p})$, light source positions $\mathbf{l}_j$, transfer function $T$ [S1, unofficial].
**Outputs:** Light cache texture containing shadow and ambient occlusion (AO)/color bleeding terms [S1, unofficial].

**Data Structures:**
*   **3D SAT:** A 3D texture storing cumulative sums of extinction coefficients [S1, unofficial]. Size $N_x \times N_y \times N_z$ [S1, unofficial].
*   **Light Cache Texture:** Stores precomputed shadow and AO terms for each voxel [S1, unofficial].

**Steps:**
1.  **SAT Construction:** Compute the 3D SAT for the extinction field [S1, unofficial].
2.  **Light Cache Precomputation:** For each voxel $\mathbf{p}$ and light source $\mathbf{l}$:
    a. **Cone Definition:** Define a cone originating at $\mathbf{p}$ towards $\mathbf{l}$ with angle $\Psi$ [S1, unofficial].
    b. **Axis Selection:** Choose the primary axis (coordinate axis with smallest angle to $\mathbf{l}-\mathbf{p}$) [S1, unofficial].
    c. **Cuboid Sampling:** Define sampling points on the primary axis using a user-defined sampling frequency and growth rate [S1, unofficial]. Derive cuboid queries from the primary axis sampling and the projection of the query cone onto the primary-secondary axis planes [S1, unofficial].
    d. **SAT Lookup:** Perform SAT lookups to sum extinction coefficients for the derived cuboids covering the cone [S1, unofficial].
    e. **Weighting:** Apply a weighting function $h$ to cuboids to strengthen/weaken shadow effects [S1, unofficial].
    f. **AO/Shells:** Compute ambient occlusion/color bleeding by approximating the neighborhood of every voxel with cuboid shells [S1, unofficial].
    g. **Store:** Store computed terms in the light cache texture [S1, unofficial].
3.  **Raycasting:** During the raycasting pass, apply illumination terms using one additional texture lookup per sample [S1, unofficial].

**Parameters:**
*   **Cone angle ($\Psi$):** Angular spread of the shadow cone. Typical values: 1.0 to 5.0 degrees [S1, unofficial].
*   **Sampling frequency:** Number of cuboids for approximation. Typically a few dozen lookups per cone and voxel [S1, unofficial].
*   **Growth rate:** Change of frequency over distance [S1, unofficial].
*   **Weighting function ($h$):** Weights cuboids differently [S1, unofficial].

**Pitfalls:**
*   Using very few cone samples (e.g., 12) results in clearly visible cuboid artifacts [S1, unofficial].
*   Requires recomputation of SAT and AO terms when transfer function or light source position changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_sat(field):
    # 3D prefix sum: sat[x,y,z] = sum(field[i,j,k] for i<=x, j<=y, k<=z)
    H, W, D = len(field), len(field[0]), len(field[0][0])
    sat = [[[0.0]*D for _ in range(W)] for _ in range(H)]
    for x in range(H):
        for y in range(W):
            for z in range(D):
                val = field[x][y][z]
                if x > 0: val += sat[x-1][y][z]
                if y > 0: val += sat[x][y-1][z]
                if z > 0: val += sat[x][y][z-1]
                if x > 0 and y > 0: val -= sat[x-1][y-1][z]
                if x > 0 and z > 0: val -= sat[x-1][y][z-1]
                if y > 0 and z > 0: val -= sat[x][y-1][z-1]
                if x > 0 and y > 0 and z > 0: val += sat[x-1][y-1][z-1]
                sat[x][y][z] = val
    return sat

def sat_query(sat, min_idx, max_idx):
    # Inclusive bounds for 3D prefix sum query
    def get_val(idx):
        if idx[0] < 0 or idx[1] < 0 or idx[2] < 0: return 0.0
        return sat[idx[0]][idx[1]][idx[2]]
    return (get_val(max_idx)
            - get_val((max_idx[0]-1, max_idx[1], max_idx[2]))
            - get_val((max_idx[0], max_idx[1]-1, max_idx[2]))
            - get_val((max_idx[0], max_idx[1], max_idx[2]-1))
            + get_val((max_idx[0]-1, max_idx[1]-1, max_idx[2]))
            + get_val((max_idx[0]-1, max_idx[1], max_idx[2]-1))
            + get_val((max_idx[0], max_idx[1]-1, max_idx[2]-1))
            - get_val((max_idx[0]-1, max_idx[1]-1, max_idx[2]-1)))

def compute_light_cache(extinction_field, light_sources, cone_angle_deg, sampling_freq, growth_rate, weighting_fn):
    sat = build_sat(extinction_field)
    H, W, D = len(extinction_field), len(extinction_field[0]), len(extinction_field[0][0])
    light_cache = [[[0.0]*3 for _ in range(W)] for _ in range(H)]
    cone_angle_rad = cone_angle_deg * 3.14159265 / 180.0
    half_angle = cone_angle_rad / 2.0

    for x in range(H):
        for y in range(W):
            for z in range(D):
                for light in light_sources:
                    # Direction vector
                    dx = light.position[0] - x
                    dy = light.position[1] - y
                    dz = light.position[2] - z
                    mag = (dx*dx + dy*dy + dz*dz)**0.5
                    nx, ny, nz = dx/mag, dy/mag, dz/mag
                    
                    # Primary axis: coordinate axis with smallest angle to direction
                    primary_axis = 0 if abs(nx) <= abs(ny) and abs(nx) <= abs(nz) else (1 if abs(ny) <= abs(nz) else 2)
                    secondary_axes = [i for i in range(3) if i != primary_axis]

                    shadow_term = 0.0
                    num_samples = max(1, int(sampling_freq))
                    for i in range(num_samples):
                        # Distance along primary axis grows with growth rate
                        dist = (i + 1) * growth_rate
                        radius = dist * (radius := __import__('math').tan(half_angle))
                        
                        # Cuboid bounds in grid coordinates
                        min_idx = [x, y, z]
                        max_idx = [x, y, z]
                        min_idx[primary_axis] = x + int(dist)
                        max_idx[primary_axis] = x + int(dist)
                        min_idx[secondary_axes[0]] = y - int(radius)
                        max_idx[secondary_axes[0]] = y + int(radius)
                        min_idx[secondary_axes[1]] = z - int(radius)
                        max_idx[secondary_axes[1]] = z + int(radius)
                        
                        # Clamp to volume bounds
                        min_idx = [max(0, v) for v in min_idx]
                        max_idx = [min(H-1 if d==0 else W-1 if d==1 else D-1, v) for d, v in enumerate(max_idx)]

                        ext_sum = sat_query(sat, min_idx, max_idx)
                        weight = weighting_fn(i, num_samples)
                        shadow_term += ext_sum * weight

                    # AO computation via cuboid shells [G: Shell approximation details not specified in sources]
                    ao_term = 0.0

                    # Pack shadow and AO terms
                    light_cache[x][y][z] = [shadow_term, ao_term, 0.0]
    return light_cache, sat
```

## Subtopics

### Approximate Shadowing
An algorithm to compute approximate shadows for volumetric rendering by baking axis-aligned light extinction into textures and interpolating, avoiding full shadow raycasts per voxel or raymarch step [S2]. It computes axis-aligned extinction via cumulative products of extinction along each axis, writing each axis to a different texture concurrently [S2]. It collapses axis-aligned extinctions down to two interpolated directional extinction values to reduce bandwidth cost [S2]. Precomputation cost is <1ms [S2]. Shadow stage times: Smoke Rings 0.82ms, Dust Devil 0.57ms, Wall of Fire 0.67ms [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Empirical SAT construction times are 0.029s for 64^3, 0.067s for 128^3, 0.148s for 192^3, and 0.311s for 256^3 volumes [S1, unofficial]. Shadow computation for a 64^3 texture with 50 samples takes 0.0079s/frame [S1, unofficial]. AO computation for a 256^3 texture with 3 shells takes 0.0307s [S1, unofficial].
*   **Memory Complexity:** Requires storage for the 3D SAT and the Light Cache Texture [S1, unofficial].
*   **Performance:** Interactive performance achieved. The method handles dynamic transfer functions and light sources, requiring SAT and AO recomputation only upon TF changes or light movement [S1, unofficial].
*   **Strengths:** Fast, flexible, handles any type and multiple light sources, and trivially handles light sources inside or on the border of the dataset [S1, unofficial].
*   **Limitations:** Cuboid artifacts appear if cone samples are too few (e.g., 12) [S1, unofficial]. Requires recomputation on TF/light changes [S1, unofficial].

## Background
Originated in GPU volume ray-casting for interactive rendering with dynamic transfer functions and light sources [S1, unofficial]. Used to achieve realistic looking images with improved depth and occlusion effects [S1, unofficial].

## Sources
[S1] Extinction-based Shading and Illumination in GPU Volume Ray-Casting, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
[S2] Ignis: Eulerian Fluid Simulation and Rendering at VR Frame Rates, https://doi.org/10.1145/3610542.3626120, fetched 2026-10-30
