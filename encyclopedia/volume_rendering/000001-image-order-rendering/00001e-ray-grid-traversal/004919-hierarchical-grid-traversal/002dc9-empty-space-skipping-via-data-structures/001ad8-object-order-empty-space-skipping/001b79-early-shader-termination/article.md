# Early Shader Termination

Also called: Early End of Computation, Early z-test optimization, Two-pass empty space culling

## Overview
Early Shader Termination is an optimization technique that discards execution of the complex decoding shader for fragments likely to decode empty space by using an early z-test in a two-pass rendering approach [S1, unofficial]. It builds on [Object-Order Empty Space Skipping](865-object-order-empty-space-skipping.md), which stores volume data in a 3D texture and drives a fragment program to cast rays [G]. By pre-testing for empty regions, it avoids the overhead of complex shaders and texture indirections in large empty areas, resulting in a considerable speed-up for numerical simulation results with frequent empty regions [S1, unofficial].

## How it works
**Inputs:**
- A slicing polygon representing the view frustum or volume boundary [S1, unofficial].
- An index texture $I$ containing metadata for volume blocks [S1, unofficial].
- A complex decoding shader for the second pass [S1, unofficial].

**Outputs:**
- A rendered image where empty regions are skipped, and non-empty regions are decoded and rendered [S1, unofficial].

**Data Structures:**
- **Index Texture $I$**: A 2D texture where each texel corresponds to a volume block [G]. The R-component stores the mean value of the block [S1, unofficial]. If the mean is zero, the block is considered empty [S1, unofficial].

**Numbered Steps:**
1. Render the slicing polygon with a simple pixel shader [S1, unofficial].
2. In the shader, sample the index texture $I$ at the fragment's coordinate [S1, unofficial].
3. Let $m$ be the value read from the R-component of $I$ [S1, unofficial].
4. If $m == 0$:
   - Set fragment color to $(0, 0, 0, 0)$ and opacity to $0$ [S1, unofficial].
   - Write the fragment's depth value to the depth buffer [S1, unofficial].
5. If $m \neq 0$:
   - Discard the fragment using a `kill` instruction [S1, unofficial].
   - This prevents the fragment from affecting the color buffer or the depth buffer [S1, unofficial].
6. Render the same slicing polygon again with the complex decoding shader [S1, unofficial].
7. Set the depth test function to `GL_GREATER` [S1, unofficial].
8. The hardware early z-test evaluates the depth buffer before the complex shader executes [S1, unofficial]. For fragments where $m == 0$, the depth buffer contains the fragment's depth from pass 1, so `GL_GREATER` fails and the fragment is discarded before entering the complex shader [S1, unofficial]. For fragments where $m \neq 0$, no depth was written in pass 1, so the depth buffer contains a smaller value (or clear value), `GL_GREATER` passes, and the complex shader executes to decode and render the data [S1, unofficial].

**Formulas:**
- $m$: Mean value stored in the R-component of index texture $I$ [S1, unofficial].
- $d_1$: Constant depth value for particles in the distribution pass (variant) [S3]. Constraint: $0 < d_1 < 1$ [S3].
- $d_2$: Constant depth value for splatting fragments (variant) [S3]. Constraint: $1 > d_1 > d_2 > 0$ [S3].

**Parameters:**
- Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- If a fragment is discarded in the shader program via `kill`, the depth value of the fragment that was rendered last remains valid in the depth buffer [S1, unofficial]. This behavior must be accounted for when using depth tests, as it ensures the `GL_GREATER` test correctly identifies fragments that were skipped in pass 1 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pass1_simple_shader(fragment_coord, fragment_depth, index_texture):
    mean_value = index_texture[fragment_coord].r
    if mean_value == 0:
        return (0.0, 0.0, 0.0, 0.0), 0.0, fragment_depth
    else:
        raise FragmentDiscarded

def pass2_complex_shader(fragment_coord, fragment_depth, index_texture):
    # Hardware early z-test (GL_GREATER) runs before this.
    # It passes only if depth_buffer[fragment_coord] < fragment_depth.
    # Fragments with mean_value == 0 wrote depth, so test fails -> discarded.
    # Fragments with mean_value != 0 did not write depth, so test passes -> shader runs.
    # Complex decoding logic from Compression Domain Rendering [S1, unofficial]
    # Not given in the sources.
    return (1.0, 1.0, 1.0, 1.0)

class FragmentDiscarded(Exception):
    pass
```

## Subtopics

### [Early Scanline Termination](988-early-scanline-termination.md)
Early Scanline Termination is an optimization that stops processing a scanline as soon as a local ray through a pixel does not intersect any iso-surfaces, reducing the number of local rays cast per pixel. It operates within the macro-cell projection framework to skip empty segments along rows or columns of pixels.

### Early Z-Culling for Empty Voxel Optimization
A technique to prevent processing of fragments corresponding to empty voxels in a fine 3D grid simulation domain, reducing memory and computation waste [S3]. It uses a two-pass depth-based culling strategy:
1. Initialize the Z-buffer to $0$ [S3].
2. In the distribution pass, set the depth function to allow all fragments [S3]. Assign each particle a constant depth value $d_1$ ($0 < d_1 < 1$) [S3]. Voxels with real particles get depth $d_1$; empty voxels remain $0$ [S3].
3. In the 3D splatting pass, set the depth function to only allow fragments with smaller depth values to pass [S3]. Assign fragments a constant depth value $d_2$ ($1 > d_1 > d_2 > 0$) [S3]. This discards fragments for empty voxels (depth $0$) because $0$ is not smaller than $d_2$ [S3].

## Operating characteristics
- **Performance:** Compared to rendering uncompressed data, this approach initially perceives a loss in performance of a factor of $2$-$3$ due to complex shaders and texture indirections [S1, unofficial]. However, in empty regions, it results in a considerable speed-up because only one texture fetch is needed to check the mean [S1, unofficial].
- **Additional Savings:** In the context of cell-based first-hit ray casting, a related "Early End of Computation" approach (terminating when all pixels are covered) saves another $5$ percent of overall rendering time on average [S2, unofficial].
- **Strengths:** Particularly effective for numerical simulation results with large empty regions [S1, unofficial].
- **Limitations:** Requires hardware support for early z-test [S1, unofficial]. The `kill` instruction behavior regarding depth buffers must be carefully managed [S1, unofficial].

## Background
The technique was proposed in the context of compression domain volume rendering to address the performance loss caused by complex shader programs and texture indirections [S1, unofficial]. It leverages the early z-test feature available on target graphics architectures at the time (circa 2003) [S1, unofficial]. The related "Early End of Computation" concept was also discussed in cell-based first-hit ray casting to reduce the number of macro-cells projected and tested [S2, unofficial]. The early z-culling variant for empty voxels was applied in adaptive sampling and rendering of fluids on the GPU [S3].

## Sources
[S1] Compression Domain Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Compression_Domain_Volume_Rendering/vis03-vq.pdf, fetched 2026-10-26 (unofficial)
[S2] (PDF) Cell-Based First-Hit Ray Casting - ResearchGate, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
[S3] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
