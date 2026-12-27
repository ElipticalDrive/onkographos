# Octree Light Propagation Volumes

Also called: Light Propagation Volumes with Octrees, Octree LPV

## Overview
Octree Light Propagation Volumes (OLPV) is a real-time global illumination technique that replaces the uniform 3D grid of [Light Propagation Volumes](4332-light-propagation-volumes.md) with a full octree data structure [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial]. This hierarchy allows light propagation to occur at multiple resolutions, providing higher fidelity near geometry and coarser approximation in empty space, which significantly reduces the number of propagation iterations required compared to the uniform LPV approach [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial]. Unlike [Cascaded LPV](link-to-CLPV-if-exists), which prioritizes camera proximity using multiple grids of the same resolution, OLPV prioritizes proximity to scene geometry and reflected indirect light using a single dense octree covering the entire volume [S1, unofficial][S2, unofficial][S5, unofficial].

## How it works
OLPV extends the standard LPV pipeline by introducing an octree representation, an index volume hierarchy, and additional downsampling and merging steps [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene geometry, light positions, light intensities, and camera position [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Outputs:** A merged uniform LPV volume $M$ of size $n \times n \times n$, which is sampled during rendering to compute indirect illumination [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Data Structures
1.  **Octree Levels ($O_i$):** A full octree consisting of $l$ levels, where $i = 0, \dots, l-1$ [S1, unofficial][S5, unofficial].
    *   **Layout:** Linear memory layout. Each level $i$ is a 3D grid [S1, unofficial].
    *   **Size:** Level $i=0$ has size $n \times n \times n$. Level $i$ has dimensions $n/2^i \times n/2^i \times n/2^i$, with indices ranging from $0$ to $n/2^i - 1$ [S1, unofficial][S5, unofficial].
    *   **Content:** Each element $O_i(x, y, z)$ stores light flux encoded as two-band spherical harmonics (color, intensity, direction) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
    *   **Hierarchy:** Element $O_i(x, y, z)$ covers the same world volume as eight elements from $O_{i-1}$: specifically $O_{i-1}([2x, 2x+1], [2y, 2y+1], [2z, 2z+1])$ [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

2.  **Index Volume Hierarchy ($I_i$):** A set of structures $I_i$ for $i=0, \dots, l-1$ [S1, unofficial][S5, unofficial].
    *   **Layout:** Same linear 3D grid layout as the data storage [S1, unofficial].
    *   **Size:** $I_0$ has size $n \times n \times n$. $I_i$ has size $n/2^i \times n/2^i \times n/2^i$ [S1, unofficial].
    *   **Content:** Each element $I_i(x, y, z)$ stores an integer index from $0$ to $l-1$, representing the octree level to sample for a specific world space region [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
    *   **Initialization:** All elements are initialized to $l-1$ (the coarsest level) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

3.  **Merged LPV ($M$):** A single uniform $n \times n \times n$ grid resulting from the merge step [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Numbered Steps
1.  **Reflective Shadow Map (RSM) Creation:** Render the scene from each omnidirectional point light source into six Reflective Shadow Maps (RSMs) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
2.  **Virtual Point Light (VPL) Creation:** Convert the texels in the RSMs into Virtual Point Lights (VPLs) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
3.  **Light Injection:** Inject the contributions of the VPLs into the highest resolution octree level $O_0$ using the same method as the original LPV technique [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
4.  **Downsampling:** Populate the coarser octree levels by averaging. For each level $i$ from $1$ to $l-1$:
    $$ O_i(x, y, z) = \frac{1}{8} \sum_{\hat{x}=2x}^{2x+1} \sum_{\hat{y}=2y}^{2y+1} \sum_{\hat{z}=2z}^{2z+1} O_{i-1}(\hat{x}, \hat{y}, \hat{z}) $$
    This step is performed after injection and without interaction with it [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
5.  **Index Volume Population:** The index volume is populated during propagation to track geometry proximity. Lower values indicate proximity to geometry; higher values indicate empty space [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
6.  **Propagation:** Perform light propagation individually on each level of the octree using the standard LPV iterative propagation scheme (Kaplanyan and Dachsbacher) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
    *   Each element receives contributions from its immediate neighbors [S1, unofficial][S3, unofficial].
    *   Light on lower levels (coarser) propagates further per iteration due to larger world-space coverage, allowing full scene coverage with fewer iterations ($k=4$) compared to uniform LPV ($k=16$ or $32$) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
7.  **Merging:** After propagation, sample the octree using the index volume to create a single uniform LPV $M$ [S1, unofficial][S5, unofficial].
    *   First, define the sampling function $S(x, y, z)$:
        $$ I(x, y, z) = \min_{i} I_i\left(\left\lfloor \frac{x}{2^i} \right\rfloor, \left\lfloor \frac{y}{2^i} \right\rfloor, \left\lfloor \frac{z}{2^i} \right\rfloor\right) $$
        $$ S(x, y, z) = O_{I(x,y,z)}\left(\left\lfloor \frac{x}{2^{I(x,y,z)}} \right\rfloor, \left\lfloor \frac{y}{2^{I(x,y,z)}} \right\rfloor, \left\lfloor \frac{z}{2^{I(x,y,z)}} \right\rfloor\right) $$
    *   Then, merge into $M$:
        $$ M(x, y, z) = S(x, y, z) $$
    *   This step avoids the impracticality of the rendering pipeline accessing all octree and index volume levels simultaneously [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
8.  **Rendering:** Render the scene using the merged uniform LPV $M$ for indirect illumination, using the exact same rendering step as the traditional LPV technique [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Formulas
*   **Downsampling:** $O_i(x, y, z) = \frac{1}{8} \sum_{\hat{x}=2x}^{2x+1} \sum_{\hat{y}=2y}^{2y+1} \sum_{\hat{z}=2z}^{2z+1} O_{i-1}(\hat{x}, \hat{y}, \hat{z})$, where $O_i(x, y, z)$ is the element at level $i$ and coordinates $x,y,z$, and the sum is over the 8 child elements from level $i-1$ [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Index Volume:** $I(x, y, z) = \min_i I_i(\lfloor x/2^i \rfloor, \lfloor y/2^i \rfloor, \lfloor z/2^i \rfloor)$, where $I_i$ is the index volume at level $i$, and $\lfloor \cdot \rfloor$ denotes the floor function [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Sampling:** $S(x, y, z) = O_{I(x,y,z)}(\lfloor x/2^{I(x,y,z)} \rfloor, \lfloor y/2^{I(x,y,z)} \rfloor, \lfloor z/2^{I(x,y,z)} \rfloor)$, where $S(x, y, z)$ is the sampled value and $I(x,y,z)$ determines the octree level to sample [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Merging:** $M(x, y, z) = S(x, y, z)$, where $M$ is the final merged uniform LPV volume [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Parameters
*   **Resolution ($n$):** Power of two (e.g., $n=32$) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Levels ($l$):** $l = \log_2 n + 1$ [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Iterations ($k$):** 4 [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Propagation Factor ($p$):** 3 (based on NVIDIA's CLPV implementation) [S1, unofficial][S5, unofficial].
*   **RSM Resolution:** $1024 \times 1024$ [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Sampling Region:** $4 \times 4$ (volume sampled once per $4 \times 4$ region) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Edge Cases and Pitfalls
*   **Memory Inefficiency:** Full octrees are memory-inefficient for sparse data, but suitable here because larger nodes represent coarse data [S1, unofficial].
*   **Index Selection Ambiguity:** For a given world position, there are $l$ possible index volume elements (one from each level). The method resolves this by selecting the element with the minimum value [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Rendering Complexity:** Directly sampling all levels of the octree and index volume during rendering is impractical because it requires access to all levels simultaneously. The merge step solves this [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Intensity Variations:** Small intensity variations exist between levels of the octree, but they have little visual impact on the final image [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_octree(n, l):
    """Initialize octree levels O and index volume hierarchy I."""
    O = []
    I = []
    for i in range(l):
        size = n // (2 ** i)
        # O[i] is a 3D array of vec3, initialized to zero
        O.append([[[vec3(0, 0, 0) for _ in range(size)] for _ in range(size)] for _ in range(size)])
        # I[i] is a 3D array of integers, initialized to l-1
        I.append([[[l - 1 for _ in range(size)] for _ in range(size)] for _ in range(size)])
    return O, I

def inject_vpls(O0, vpls):
    """Inject VPL contributions into the base level O0.
    Uses the same method as original LPV. Implementation-specific."""
    # Light injection into O0 uses the same method as original LPV. Not specified in sources.
    pass

def downsample(O, l):
    """Downsample O0 to coarser levels O1...Ol-1."""
    for i in range(1, l):
        size_prev = len(O[i-1])
        size_curr = len(O[i])
        for x in range(size_curr):
            for y in range(size_curr):
                for z in range(size_curr):
                    sum_val = vec3(0, 0, 0)
                    for dx in range(2):
                        for dy in range(2):
                            for dz in range(2):
                                sum_val += O[i-1][2*x + dx][2*y + dy][2*z + dz]
                    O[i][x][y][z] = sum_val / 8.0

def propagate(O, I, l, k, p):
    """Propagate light on each level individually."""
    # Standard LPV propagation scheme (Kaplanyan and Dachsbacher) applied per level. Not specified in sources.
    pass

def merge(O, I, l, n):
    """Merge the octree into a single uniform LPV M."""
    M = [[[vec3(0, 0, 0) for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for x in range(n):
        for y in range(n):
            for z in range(n):
                min_val = l
                best_level = 0
                for i in range(l):
                    ix = x // (2 ** i)
                    iy = y // (2 ** i)
                    iz = z // (2 ** i)
                    idx = I[i][ix][iy][iz]
                    if idx < min_val:
                        min_val = idx
                        best_level = idx
                scale = 2 ** best_level
                lx = x // scale
                ly = y // scale
                lz = z // scale
                M[x][y][z] = O[best_level][lx][ly][lz]
    return M
```

## Operating characteristics
*   **Performance:** On an NVIDIA GeForce GTX 480, OLPV renders the Sponza scene at 9 fps, which is 8% faster than the original LPV technique [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Propagation Speed:** The propagation stage sees an almost 60% speed increase due to the reduction in iterations from $k=16$ (uniform LPV) to $k=4$ (OLPV) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Overhead:** The performance gain is partially countered by the overhead of downsampling, merging, and index volume management [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Scaling:** OLPV scales better for dynamic scenes with point lights due to faster propagation and multi-resolution support [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Strengths:** Faster propagation, better scalability for dynamic scenes, higher resolution near geometry [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Limitations:** Memory inefficiency for sparse data, overhead from additional steps (downsampling, merging) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

## Background
*   **Origin:** Proposed by John David Olovsson and Michael Doggett in 2013 [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
*   **History:** OLPV is an extension of Light Propagation Volumes (LPV) by Kaplanyan and Dachsbacher [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial]. It draws inspiration from Cascaded LPV (CLPV) by Crassin et al., but differs in using a dense octree instead of multiple grids [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].
*   **Usage:** Implemented using OpenSceneGraph with osgCompute and CUDA [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial]. Tested on the Sponza dataset [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial].

## Sources
[S1] Octree Light Propagation Volumes, https://lup.lub.lu.se/record/4002700, fetched 2026-10-26 (unofficial)
[S2] Octree Light Propagation Volumes, https://fileadmin.cs.lth.se/cs/Personal/Michael_Doggett/pubs/olovsson13-olpv.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Octree Light Propagation Volumes, https://ep.liu.se/ecp/094/004/ecp13094004.pdf, fetched 2026-10-29 (unofficial)
[S4] Octree Light Propagation Volumes, https://core.ac.uk/download/83664325.pdf, fetched 2026-10-30 (unofficial)
[S5] Octree Light Propagation Volumes, https://core.ac.uk/works/100893913, fetched 2026-11-03 (unofficial)
