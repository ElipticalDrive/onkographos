# Early Shader Termination

Also called: Early End of Computation, Early z-test optimization, Two-pass empty space culling

## Overview
Early Shader Termination is an optimization technique that discards execution of the complex decoding shader for fragments likely to decode empty space by using an early z-test in a two-pass rendering approach [S1, unofficial]. It builds on [Object-Order Empty Space Skipping](865-object-order-empty-space-skipping.md), which stores volume data in a 3D texture and drives a fragment program to cast rays [G]. By pre-testing for empty regions, it avoids the overhead of complex shaders and texture indirections in large empty areas, resulting in a considerable speed-up for numerical simulation results with frequent empty regions [S1, unofficial].

## How it works
The method relies on the hardware's early z-test capability, which discards a fragment and avoids pixel shader execution if depth values are not explicitly modified in the shader and other per-fragment tests are disabled [S1, unofficial]. The algorithm proceeds in two rendering passes over the same slicing polygon [S1, unofficial].

**Inputs:**
- A slicing polygon representing the view frustum or volume boundary [S1, unofficial].
- An index texture $I$ containing metadata for volume blocks (specifically the mean value in the R-component) [S1, unofficial].
- A complex decoding shader for the second pass [S1, unofficial].

**Outputs:**
- A rendered image where empty regions are skipped, and non-empty regions are decoded and rendered [S1, unofficial].

**Data Structures:**
- **Index Texture $I$**: A 2D texture where each texel corresponds to a volume block [G]. The R-component stores the mean value of the block [S1, unofficial]. If the mean is zero, the block is considered empty [S1, unofficial].

**Steps:**

1. **First Pass (Empty Space Detection):**
   - Render the slicing polygon with a simple pixel shader [S1, unofficial].
   - In the shader, sample the index texture $I$ at the fragment's coordinate [S1, unofficial].
   - Let $m$ be the value read from the R-component of $I$ [S1, unofficial].
   - If $m == 0$:
     - Set fragment color to $(0, 0, 0, 0)$ and opacity to $0$ [S1, unofficial].
     - Write the depth value to the depth buffer [S1, unofficial]. This marks the region as "processed but empty" [S1, unofficial].
   - If $m \neq 0$:
     - Discard the fragment using a `kill` instruction [S1, unofficial].
     - This prevents the fragment from affecting the color buffer or the depth buffer [S1, unofficial].

2. **Second Pass (Decoding and Rendering):**
   - Render the same slicing polygon with the complex decoding shader [S1, unofficial].
   - Set the depth test function to `GL_GREATER` [S1, unofficial].
   - The early z-test compares the fragment's depth against the depth buffer [S1, unofficial].
   - Fragments where $m == 0$ have a depth value in the buffer [S1, unofficial]. Since the current fragment's depth is the same, `GL_GREATER` fails, and the fragment is discarded before entering the complex shader [S1, unofficial].
   - Fragments where $m \neq 0$ did not write to the depth buffer [S1, unofficial]. The early z-test allows them to pass (assuming no other occlusion), and the complex shader executes to decode and render the data [S1, unofficial].

**Pitfalls:**
- If a fragment is discarded in the shader (via `kill`), the depth value of the last rendered fragment remains valid in the depth buffer [S1, unofficial]. This behavior is essential for the `GL_GREATER` test to work correctly in the second pass; if the depth buffer were cleared or written to for discarded fragments, the logic would fail [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_lookup(texture, coord):
    # Standard texture sampling operation
    return texture[coord]

def discard_fragment():
    # Standard graphics operation: halts fragment processing, no color/depth write
    raise FragmentDiscarded

class FragmentDiscarded(Exception):
    pass

def pass1_simple_shader(fragment_coord, fragment_depth, index_texture):
    mean_value = texture_lookup(index_texture, fragment_coord).r
    if mean_value == 0:
        # Empty block: write depth, zero color/opacity
        color = (0.0, 0.0, 0.0, 0.0)
        opacity = 0.0
        return color, opacity, fragment_depth
    else:
        # Non-empty block: discard to avoid writing depth
        discard_fragment()

def pass2_complex_shader(fragment_coord, fragment_depth, index_texture, depth_buffer):
    # Hardware early z-test (GL_GREATER) runs before this shader executes.
    # It passes only if depth_buffer[fragment_coord] < fragment_depth.
    # Fragments with mean_value == 0 wrote depth, so test fails -> discarded.
    # Fragments with mean_value != 0 did not write depth, so test passes -> shader runs.
    color = decode_volume_data(fragment_coord) # Complex decoding logic [S1, unofficial]
    return color

def decode_volume_data(coord):
    # Complex decoding shader logic from Compression Domain Rendering [S1, unofficial]
    return (1.0, 1.0, 1.0, 1.0)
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
- **Limitations:** Requires hardware support for early z-test [S1, unofficial] and the ability to control depth buffer writes in the shader [G]. The `kill` instruction behavior regarding depth buffers must be carefully managed [S1, unofficial].

## Background
The technique was proposed in the context of compression domain volume rendering to address the performance loss caused by complex shader programs and texture indirections [S1, unofficial]. It leverages the early z-test feature available on target graphics architectures at the time (circa 2003) [S1, unofficial]. The related "Early End of Computation" concept was also discussed in cell-based first-hit ray casting to reduce the number of macro-cells projected and tested [S2, unofficial]. The early z-culling variant for empty voxels was applied in adaptive sampling and rendering of fluids on the GPU [S3].

## Sources
[S1] Compression Domain Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Compression_Domain_Volume_Rendering/vis03-vq.pdf, fetched 2026-10-26 (unofficial)
[S2] (PDF) Cell-Based First-Hit Ray Casting - ResearchGate, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
[S3] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
