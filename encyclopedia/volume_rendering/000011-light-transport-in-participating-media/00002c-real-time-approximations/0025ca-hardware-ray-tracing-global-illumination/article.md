# Hardware Ray Tracing Global Illumination


## Overview
Hardware Ray Tracing Global Illumination computes one-bounce diffuse indirect lighting by cosine-sampling the hemisphere around a surface normal and tracing short rays using hardware-accelerated ray queries [S1, unofficial]. It differs from its parent [Real-time approximations](36-real-time-approximations.md) by performing per-pixel ray queries against the voxel grid rather than precomputing or caching lighting in spatial structures like froxels or light volumes [S1, unofficial]. Unlike [Voxel Cone Tracing](4558-voxel-cone-tracing.md), which uses cone tracing for faster but blurrier results, this method uses discrete ray queries for higher accuracy at the cost of higher computational load per sample [S1, unofficial].

## How it works
**Inputs:** Surface position $o$, surface normal $n$, camera direction $v$, voxel grid data (bricks, voxels), and parameters $GI\_RAYS$, $GI\_DIST$, $GI\_STRENGTH$, $GI\_SKY$.
**Outputs:** Indirect irradiance contribution $L_{indirect}$.

**Data Structures:**
*   **GiProbe:** Stores SH-L1 coefficients for irradiance. Fields: `sh_r`, `sh_g`, `sh_b` (each `vec4<f32>`: DC term at index 0, L1 coefficients at indices 1-3).
*   **Ray Query:** Hardware abstraction for tracing. Supports `RayDesc` (origin, direction, min/max t), candidate iteration, and intersection generation.

**Steps:**
1.  **Tangent Frame Construction:** Construct an orthonormal basis from normal $n$. Choose `up` as $z$-axis if $|n_z| > 0.9$, else $x$-axis. Compute `tang = normalize(cross(n, up))` and `bitan = cross(n, tang)` [S1, unofficial].
2.  **Cosine-Weighted Sampling:** For each ray $k$ in $GI\_RAYS$:
    *   Generate two random numbers $r_1, r_2$ from a hash of position and seed [S1, unofficial].
    *   Compute direction in tangent space: $rr = \sqrt{r_1}$, $\phi = 2\pi r_2$, $dl = (rr \cos \phi, rr \sin \phi, \sqrt{\max(0, 1-r_1)})$ [S1, unofficial].
    *   Transform to world space: $dir = \text{normalize}(tang \cdot dl_x + bitan \cdot dl_y + n \cdot dl_z)$ [S1, unofficial].
3.  **Ray Tracing (`gi_trace`):**
    *   Initialize ray query with origin $o$, direction $dir$, and range $[0.02, GI\_DIST]$ [S1, unofficial].
    *   Iterate through ray query candidates. If candidate is an AABB, get brick index $bi$. If brick is inactive, continue [S1, unofficial].
    *   Call `resolve_brick` with `skip_transparent = true` to find the first solid voxel. If hit at $t \ge 0$, generate intersection and update best hit if $t < best\_t$ [S1, unofficial].
4.  **Accumulation:**
    *   If a hit occurs, accumulate light based on the hit voxel's albedo and the sun term [S1, unofficial].
    *   If rays escape (no hit), accumulate skylight using $GI\_SKY$ [S1, unofficial].
    *   Multiply accumulated result by $GI\_STRENGTH$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gi_trace(o, dir, max_t):
    # Initialize ray query with origin o, direction dir, range [0.02, max_t]
    rq = RayQuery(o, dir, 0.02, max_t)
    best_t = max_t
    hit_voxel = None
    
    # Iterate candidates
    for candidate in rq.candidates():
        if candidate.is_aabb():
            bi = candidate.brick_index()
            if not rt_brick_active(bi):
                continue
            t = resolve_brick(bi, skip_transparent=True)
            if t >= 0 and t < best_t:
                best_t = t
                hit_voxel = candidate.voxel()
                rq.generate_intersection(t)
    return hit_voxel, best_t

def rt_gather_indirect(o, n, v, albedo):
    # Tangent frame
    up = vec3(0,0,1) if abs(n.z) > 0.9 else vec3(1,0,0)
    tang = normalize(cross(n, up))
    bitan = cross(n, tang)
    
    acc = vec3(0.0)
    
    for k in range(GI_RAYS):
        r1, r2 = hash_random(o, k)
        rr = sqrt(r1)
        phi = 2 * PI * r2
        dl = vec3(rr * cos(phi), rr * sin(phi), sqrt(max(0, 1 - r1)))
        dir = normalize(tang * dl.x + bitan * dl.y + n * dl.z)
        
        hv, t = gi_trace(o, dir, GI_DIST)
        
        if hv is not None:
            # Hit: accumulate based on hit voxel albedo and sun term
            # Note: Exact sun term formula not specified in sources [G]
            acc += hv.albedo * sun_term
        else:
            # Escape: accumulate skylight
            acc += vec3(GI_SKY)
            
    return acc * GI_STRENGTH
```

**Parameters:**
*   $GI\_RAYS$: 1 [S1, unofficial].
*   $GI\_DIST$: 40.0 voxels [S1, unofficial].
*   $GI\_STRENGTH$: 1.0 [S1, unofficial].
*   $GI\_SKY$: 0.32 [S1, unofficial].

**Edge Cases:**
*   Precision: Ray origin bias may be needed to prevent self-intersection [G].
*   Boundaries: Ray range is clamped to $GI\_DIST$ [S1, unofficial].

## Subtopics

### [Dynamic Diffuse Global Illumination (DDGI)](8142-dynamic-diffuse-global-illumination-ddgi.md)
Uses a 3D grid of cubemaps to store indirect irradiance, offering $O(1)$ rendering complexity and lower memory than VCT, but with slightly lower quality.

### [Temporal GI Accumulation with Reprojection](15376-temporal-gi-accumulation-with-reprojection.md)
Accumulates hardware ray-traced GI over time using reprojection to reduce noise and convergence time.

## Operating characteristics
*   **Time Complexity:** $O(GI\_RAYS \cdot N_{candidates})$ per pixel, where $N_{candidates}$ is the number of ray query candidates. With $GI\_RAYS=1$, it is relatively cheap but still requires ray traversal [S1, unofficial].
*   **Memory Complexity:** Low, as it does not require large precomputed buffers like VCT or DDGI probes [S1, unofficial].
*   **Performance:** Depends heavily on hardware ray tracing support and voxel grid density [S1, unofficial].
*   **Strengths:** High accuracy for one-bounce GI, simple implementation [S1, unofficial].
*   **Limitations:** Noise with few samples, limited to one bounce [S1, unofficial].
*   **When to use:** When high-quality one-bounce GI is needed and hardware RT is available [S1, unofficial].
*   **When not to use:** For multi-bounce GI or when hardware RT is unavailable [S1, unofficial].

## Background
Originated in the voxelG project by mstampfli, this method leverages hardware ray tracing cores for real-time global illumination [S1, unofficial]. It is part of the broader effort to bring physically based rendering to real-time applications using modern GPU features [S1, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
