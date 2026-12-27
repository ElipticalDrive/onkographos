# Voxel-Space Coherency Sampling

Also called: Coarse-to-Fine Adaptive Sampling with Pyramid Detection, High frequency region refinement, Low frequency sampling, Object-Space Coherency (Adaptive Sampling)

## Overview
Voxel-Space Coherency Sampling is an image-space optimization that exploits object-space coherency between voxels to avoid redundant sampling in uniform regions and adapt step sizes based on local frequency [S1, S2, unofficial]. It starts with low-frequency sampling (large steps) and refines density only where large value differences are detected, distinguishing it from parent methods by explicitly using a volume pyramid to detect variation rather than relying solely on per-ray density estimates [S1, S2, unofficial].

## How it works
**Inputs:**
- Volume dataset $V$ with resolution $N_x \times N_y \times N_z$ [G].
- Camera parameters defining ray origins and directions [G].
- Precomputed volume pyramid $P$ (see Data structures) [S2, unofficial].

**Outputs:**
- Final image with adaptive sampling density [G].

**Data structures:**
- **Volume Pyramid $P$:** A hierarchy of volumes where each level $l$ stores precomputed statistics for neighborhoods of size $2^l \times 2^l \times 2^l$ [S2, unofficial].
  - Fields per voxel at level $l$:
    - $min\_val$: Minimum voxel value in the neighborhood [S2, unofficial].
    - $max\_val$: Maximum voxel value in the neighborhood [S2, unofficial].
    - $range$: $max\_val - min\_val$ [S2, unofficial].
  - Level 0 is the original volume. Higher levels are downsampled.
  - Not given in the sources: Exact downsampling filter or number of levels [G]. Typically, level $l$ covers a $2^l$ radius neighborhood.

**Algorithm:**
1. **Initialize Ray:** For each pixel, cast a ray into the volume [G].
2. **Coarse Sampling:** Start sampling the volume at low frequency, i.e., with large steps between sample points [S1, S2, unofficial]. Sample at positions $t_0, t_1, \dots$ along the ray [G].
3. **Check Coherency:** For each pair of adjacent samples $(t_i, t_{i+1})$:
   - Retrieve voxel values $v_i = V(t_i)$ and $v_{i+1} = V(t_{i+1})$ [G].
   - Compute difference $\Delta = |v_i - v_{i+1}|$ [G].
   - Alternatively, use the pyramid: query $P$ at the midpoint or interval to get local $range$ [S2, unofficial]. If $range > \tau$ (threshold), high frequency is detected [G].
4. **Refine if Necessary:** If a large value difference is encountered between two adjacent samples, take additional samples between them to resolve ambiguities in these high frequency regions [S1, S2, unofficial]. Use a smaller step size for these inserted samples [G].
5. **Skip Uniform Regions:** Efficiently lower the sampling rate in areas where only small contributions of opacities are made, or in regions where the volume is homogeneous [S2, unofficial]. If $\Delta \le \tau$ and the region is homogeneous, skip further sampling in that interval [G].
6. **Interpolation for Empty Pixels:** For pixels not directly sampled (e.g., if sampling every other pixel), assign interpolated values from neighbors [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_space_coherency_sampling(ray_origin, ray_direction, volume, pyramid, threshold):
    step_size = LARGE_STEP  # Not given in sources [G]
    d = 0.0
    samples = []
    
    while True:
        t = ray_origin + ray_direction * d
        if not (0.0 <= t.x <= 1.0 and 0.0 <= t.y <= 1.0 and 0.0 <= t.z <= 1.0):
            break
            
        val = trilinear_sample(volume, t)
        samples.append((t, val))
        
        d_next = d + step_size
        t_next = ray_origin + ray_direction * d_next
        if not (0.0 <= t_next.x <= 1.0 and 0.0 <= t_next.y <= 1.0 and 0.0 <= t_next.z <= 1.0):
            break
            
        val_next = trilinear_sample(volume, t_next)
        diff = abs(val - val_next)
        
        range_val = pyramid.query_range(t, t_next)
        if range_val > threshold:
            diff = max(diff, range_val)
            
        if diff > threshold:
            d_mid = d
            while d_mid < d_next:
                t_mid = ray_origin + ray_direction * d_mid
                samples.append(trilinear_sample(volume, t_mid))
                d_mid += SMALL_STEP  # Not given in sources [G]
        else:
            pass
            
        d = d_next
        
    return samples
```

**Parameters:**
- $S_{large}$: Large step size. Not given in the sources. [G] Typically related to voxel size or brick size.
- $S_{small}$: Small step size. Not given in the sources. [G] Typically 1 voxel or sub-voxel.
- $\tau$: Threshold for value difference. Not given in the sources. [G] Depends on volume dynamic range.

**Edge cases:**
- **Degenerate input:** Uniform volume with no variation. The method should skip all but the first sample [G].
- **Boundary conditions:** Ensure ray termination at volume bounds [G].
- **Precision:** Floating point errors in $t$ accumulation may cause gaps or overlaps. Use robust ray marching [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ in worst case (high frequency everywhere), but significantly faster in uniform regions [G].
- **Memory Complexity:** $O(V)$ for the volume pyramid, where $V$ is the number of voxels [G].
- **Strengths:** Reduces sampling in homogeneous regions; exploits spatial coherency [G].
- **Limitations:** Requires precomputed pyramid; may miss high-frequency details if threshold is too high [G].
- **When to use:** Large volumes with significant uniform regions; real-time rendering where performance is critical [G].
- **When not to use:** Highly heterogeneous volumes with no uniform regions; where exact high-frequency detail is required [G].

## Background
Originated from observations of object-space coherency in volume rendering [S1, unofficial]. Extended by Van Walsum et al. to use volume pyramids for detecting low presence or low variation [S2, unofficial]. Used in real-time volume visualization to improve performance [G].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
