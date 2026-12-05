# I-PBVR (Implicit Particle-Based Volume Rendering)
Also called: Implicit Particle-Based Volume Rendering, Inverse Particle-Based Volume Rendering, Particle-Based Fused Rendering (PBFR) / I-PBVR [S1, book]

## Overview
I-PBVR is a stochastic volume rendering method for multiple irregular volume data (e.g., tetrahedral grids) that projects cells as triangles and rasterizes them with opacity-controlled probability, avoiding visibility sorting artifacts [S1, book]. It differs from O-PBVR by generating particles in image space via projected tetrahedra rather than in volume space, with the particle radius implicitly defined by the pixel scale [S1, book].

## How it works
**Inputs:** Irregular volume data (tetrahedral cells), viewing parameters (camera position, orientation, image plane), pre-integration lookup table (3D texture), and repetition count $N$ [S1, book].
**Outputs:** Final brightness image [S1, book].

**Data Structures:**
*   **Pre-integration Lookup Table:** 3D texture mapping $(s_f, s_b, l)$ to $(C, \alpha)$, where $s_f$ is scalar at front face, $s_b$ at back face, and $l$ is segment length [S1, book].
*   **Particle Buffer:** Stores color and depth of generated particles per pixel [S1, book].

**Steps:**
1.  **Cell Projection:**
    1.  Decompose each volume cell into tetrahedral cells [S1, book].
    2.  Sort tetrahedral cells by distance from the viewing point [S1, book].
    3.  Project each tetrahedral cell onto the image plane, subdividing it into three or four Projected Tetrahedra (PT) triangles [S1, book].
    4.  For each PT triangle, determine the ray segment intersection with the tetrahedron [G]. Use the pre-integration lookup table to compute the segment's color $C$ and opacity $\alpha$ based on $s_f, s_b, l$ [S1, book].
2.  **Stochastic Rasterization:**
    1.  For each ray segment along a viewing ray, treat the opacity $\alpha_k$ as a Cumulative Distribution Function (CDF) to determine particle depth [S1, book].
    2.  Generate a particle at a depth determined by the inverse CDF method, where the depth is a random variable following the probability density function derived from the opacity CDF [S1, book].
    3.  Render the fragment of the projected triangle with probability $\alpha_k$ [S1, book].
    4.  Store the particle's color and depth in the particle buffer [S1, book].
3.  **Ensemble Average:**
    1.  Repeat Cell Projection and Stochastic Rasterization $N$ times [S1, book].
    2.  Calculate the final brightness $B$ for each pixel by averaging the accumulated color values from the $N$ iterations [S1, book].

**Formulas:**
Brightness is regarded as an expected value:
$$B = \sum_{k=1}^n P_k c_k$$
where $c_k$ is the luminosity of the $k$-th segment, and $P_k$ is the probability that the $k$-th luminosity contributes to brightness:
$$P_k = \alpha_k \prod_{j=1}^{k-1} (1 - \alpha_j)$$
This represents the event where no particle occurs in segments $1$ to $k-1$, and a particle occurs in segment $k$ [S1, book].

**Parameters:**
*   $N$: Number of repetitions for ensemble average. Typical values not given in sources. High $N$ improves quality but reduces interaction speed [S1, book].

**Pitfalls:**
*   Conventional mid-point sampling may miss features if color/opacity changes drastically; pre-integration mitigates this by assuming linear scalar distribution [S1, book].
*   Reducing $N$ for interaction costs image quality [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ipbvr_render(tetrahedra, camera, pre_int_table, N):
    # Data structures
    particle_buffer = {}  # Maps pixel -> list of (color, depth)
    
    for _ in range(N):
        particle_buffer.clear()
        # 1. Cell Projection
        sorted_tets = sorted(tetrahedra, key=lambda t: distance(t, camera.origin))
        for tet in sorted_tets:
            pt_triangles = project_tetrahedron(tet, camera)
            for tri in pt_triangles:
                # Determine ray segment intersection with tetrahedron
                entry, exit, seg_len = intersect_ray(tet, camera.rays)
                # Pre-integration lookup
                C, alpha = pre_int_table.lookup(tri.s_front, tri.s_back, seg_len)
                # 2. Stochastic Rasterization
                if random() < alpha:
                    # Inverse CDF method: depth is random variable following PDF derived from opacity CDF
                    u = random()
                    depth = inverse_cdf(u, alpha, entry, exit)
                    particle_buffer.setdefault(tri.pixel, []).append((C, depth))
    # 3. Ensemble Average
    brightness_image = {}
    for pixel, particles in particle_buffer.items():
        brightness_image[pixel] = sum(p[0] for p in particles) / len(particles)
    return brightness_image
```

## Subtopics

### [O-PBVR](24055-o-pbvr.md)
Generates particles in volume space. Choose when volume-space particle generation is preferred.

### [Particle-Based Fused Rendering](24049-particle-based-fused-rendering.md)
Parent method handling multiple irregular volumes without sorting.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on particle buffer size and pre-integration 3D texture [S1, book].
*   **Strengths:** Handles multiple irregular volumes without sorting; avoids cell boundary artifacts; pre-integration improves accuracy [S1, book].
*   **Limitations:** Stochastic noise requires ensemble averaging; interaction speed trades off with image quality via $N$ [S1, book].
*   **When to use:** Multiple irregular volumes (e.g., CFD/CSM); when sorting artifacts are problematic [S1, book].

## Background
I-PBVR was proposed as part of Particle-Based Fused Rendering for rendering multiple irregular volume data [S1, book]. It builds on Projected Tetrahedra (PT) and pre-integration techniques [S1, book].

## Sources
[S1] Particle-Based Fused Rendering, https://doi.org/10.5772/intechopen.81191, fetched 2026-10-26 (book)
