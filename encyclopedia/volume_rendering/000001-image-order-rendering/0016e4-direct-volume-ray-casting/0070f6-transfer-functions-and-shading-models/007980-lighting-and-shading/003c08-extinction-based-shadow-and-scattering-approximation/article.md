# Extinction-based Shadow and Scattering Approximation

Also called: Cone approximation via SAT, Extinction SAT queries

## Overview
A technique to approximate directional shadows and light scattering by computing the extinction of light intensity for voxels using a 3D Summed Area Table (SAT), avoiding the propagation of illumination from outside the volume [S1, unofficial]. It differs from half-angle slicing methods by handling any type and multiple light sources, and from propagation methods by computing voxel extinction directly [S1, unofficial].

## How it works
**Inputs:** Scalar field $V(\mathbf{p})$ (or extinction field $\sigma_t$), light source positions $\mathbf{l}_j$, transfer function $T$ [S1, unofficial].
**Outputs:** Light cache texture containing shadow and ambient occlusion (AO)/color bleeding terms [S1, unofficial].

**Data Structures:**
*   **3D SAT:** A 3D texture storing cumulative sums of extinction coefficients [S1, unofficial]. Size $N_x \times N_y \times N_z$.
*   **Light Cache Texture:** Stores precomputed shadow and AO terms for each voxel [S1, unofficial].

**Steps:**
1.  **SAT Construction:** Compute the 3D SAT for the extinction field [S1, unofficial]. For a volume of size $D$, construction time is $O(D^3)$ [S1, unofficial].
2.  **Light Cache Precomputation:** For each voxel $\mathbf{p}$ and light source $\mathbf{l}$:
    a.  **Cone Definition:** Define a cone originating at $\mathbf{p}$ towards $\mathbf{l}$ with angle $\Psi$ [S1, unofficial].
    b.  **Axis Selection:** Choose the primary axis (coordinate axis with smallest angle to $\mathbf{l}-\mathbf{p}$) [S1, unofficial].
    c.  **Cuboid Sampling:** Define sampling points on the primary axis using a user-defined sampling frequency and growth rate [S1, unofficial]. Derive cuboid queries from the primary axis sampling and the projection of the query cone onto the primary-secondary axis planes [S1, unofficial].
    d.  **SAT Lookup:** Perform SAT lookups to sum extinction coefficients for the derived cuboids covering the cone [S1, unofficial].
    e.  **Weighting:** Apply a weighting function $h$ to cuboids to strengthen/weaken shadow effects [S1, unofficial].
    f.  **AO/Shells:** Compute ambient occlusion/color bleeding by approximating the neighborhood of every voxel with cuboid shells [S1, unofficial].
    g.  **Store:** Store computed terms in the light cache texture [S1, unofficial].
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
def compute_light_cache(extinction_field, light_sources, cone_angle, sampling_freq, growth_rate, weighting_fn):
    # 1. SAT Construction
    sat = cumulative_sum_3d(extinction_field)
    light_cache = zeros_like(extinction_field, dtype=vec3)
    
    for voxel_pos in volume_voxels:
        for light in light_sources:
            direction = normalize(light.position - voxel_pos)
            primary_axis = argmin(abs(direction)) # x, y, or z
            
            # 2. Cuboid Sampling & SAT Lookup
            shadow_term = 0.0
            num_samples = compute_samples(cone_angle, sampling_freq, growth_rate)
            for i in range(num_samples):
                # Derive cuboid bounds from primary axis sampling and cone projection
                # onto primary-secondary planes [G: exact projection math not specified in sources]
                cuboid_min, cuboid_max = derive_cuboid_bounds(voxel_pos, primary_axis, direction, cone_angle, i)
                
                # SAT lookup for extinction sum
                ext_sum = sat_lookup(sat, cuboid_min, cuboid_max)
                
                # Apply weighting function
                weight = weighting_fn(i, num_samples)
                shadow_term += ext_sum * weight
            
            # 3. AO/Shells computation [G: shell approximation details not specified]
            ao_term = compute_ao_shells(sat, voxel_pos)
            
            # Store combined term
            light_cache[voxel_pos] = pack_shadow_ao(shadow_term, ao_term)
    
    return light_cache, sat
```

## Subtopics

### Approximate Shadowing
An algorithm to compute approximate shadows for volumetric rendering by baking axis-aligned light extinction into textures and interpolating, avoiding full shadow raycasts per voxel or raymarch step [S2]. It computes axis-aligned extinction via cumulative products of extinction along each axis, writing each axis to a different texture concurrently [S2]. It collapses axis-aligned extinctions down to two interpolated directional extinction values to reduce bandwidth cost [S2]. Precomputation cost is <1ms [S2]. Shadow stage times: Smoke Rings 0.82ms, Dust Devil 0.57ms, Wall of Fire 0.67ms [S2].

## Operating characteristics
*   **Time Complexity:** SAT construction is $O(D^3)$ [S1, unofficial]. Shadow computation per frame is low; e.g., 0.0079s/frame for 64^3 texture with 50 samples [S1, unofficial]. AO computation for 256^3 texture with 3 shells takes 0.0307s [S1, unofficial].
*   **Memory Complexity:** Requires storage for 3D SAT and Light Cache Texture [S1, unofficial].
*   **Performance:** Interactive performance achieved. SAT construction for 256^3 volume is 0.311s [S1, unofficial]. Shadow stage times for VFX flipbooks: Smoke Rings 0.82ms, Dust Devil 0.57ms, Wall of Fire 0.67ms [S2].
*   **Strengths:** Fast, flexible, handles multiple light sources, handles lights inside/on border of dataset [S1, unofficial].
*   **Limitations:** Cuboid artifacts if samples are too few [S1, unofficial]. Requires recomputation on TF/light changes [S1, unofficial].

## Background
Originated in GPU volume ray-casting for interactive rendering with dynamic transfer functions and light sources [S1, unofficial]. Used to achieve realistic looking images with improved depth and occlusion effects [S1, unofficial].

## Sources
[S1] Extinction-based Shading and Illumination in GPU Volume Ray-Casting, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
[S2] Ignis: Eulerian Fluid Simulation and Rendering at VR Frame Rates, https://doi.org/10.1145/3610542.3626120, fetched 2026-10-30
