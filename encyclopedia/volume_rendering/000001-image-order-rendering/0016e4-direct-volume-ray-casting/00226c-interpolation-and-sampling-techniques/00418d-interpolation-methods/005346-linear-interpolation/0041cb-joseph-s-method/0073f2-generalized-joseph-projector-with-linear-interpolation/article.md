# Generalized Joseph Projector with Linear Interpolation

Also called: Generalized Joseph Projector, GJPlin [S1, unofficial][S2, unofficial]

## Overview
The Generalized Joseph Projector with Linear Interpolation (GJPlin) is a branchless, ray-driven forward projection algorithm designed for high-efficiency execution on GPU main memory (RAM) [S2, unofficial]. It solves the performance bottleneck of iterative tomographic reconstruction by avoiding the read-only constraints of texture units and the computational intensity of oversampled Siddon’s algorithm (DDA) [S2, unofficial]. Unlike DDA, which exhibits artifacts when rays are parallel to grid axes (equivalent to nearest-neighbor sampling), GJPlin uses 2D bilinear interpolation among four nearest neighbors, ensuring voxels are neither skipped nor oversampled [S1, unofficial].

## How it works
**Inputs:**
*   $\vec{s}$: Source point coordinates (vector) [S1, unofficial].
*   $\vec{d}$: Detector pixel coordinates (vector) [S1, unofficial].
*   `volume`: 3D voxel grid, indexed by integer coordinates [S1, unofficial].
*   `volumeDimensions`: Array of grid extents $[D_1, D_2, D_3]$ [S1, unofficial].

**Outputs:**
*   Scalar projection value $a$ for the ray from $\vec{s}$ to $\vec{d}$ [S1, unofficial].

**Data Structures:**
*   Vectors $\vec{p}, \vec{r}, \vec{v}$ are 3D floating-point or integer vectors [S1, unofficial].
*   Weights $w$ are scalars [S1, unofficial].

**Steps:**

1.  **Compute Ray Vector:**
    Calculate the direction vector $\vec{r} = \vec{d} - \vec{s}$ [S1, unofficial].

2.  **Identify Driving Axis:**
    Determine the driving axis index $m$ as the axis with the largest absolute component of $\vec{r}$:
    $$m \leftarrow \operatorname{argmax}_i (|r_i|)$$
    where $i \in \{1, 2, 3\}$ [S1, unofficial].

3.  **Compute Sampling Increment:**
    Normalize the ray vector by the driving axis component to ensure unit steps along the driving axis:
    $$\tilde{r} \leftarrow \vec{r} / r_m$$
    This ensures that for integer steps $i$, the coordinate along axis $m$ remains integer-aligned [S1, unofficial].

4.  **Compute Sampling Offset:**
    Calculate the offset $o$ such that the first sampling plane intersects the origin along the driving axis [S2, unofficial]. Given the coordinate system origin is at the corner of the voxel volume:
    $$o \leftarrow -s_m$$
    This satisfies the condition $[\vec{s} + o \tilde{r}]_m = 0$ [S1, unofficial].

5.  **Determine Sampling Count:**
    Set the number of sampling points $i_{max}$ to the extent of the voxel grid along the driving axis $m$:
    $$i_{max} \leftarrow \text{volumeDimensions}[m]$$
    [S1, unofficial].

6.  **Initialize Accumulator:**
    $$a \leftarrow 0$$
    [S1, unofficial].

7.  **Loop Over Sampling Points:**
    For each integer $i$ from $0$ to $i_{max} - 1$:

    a.  **Calculate Sampling Point Position:**
        $$\tilde{p} \leftarrow \vec{s} + (o + i) \cdot \tilde{r}$$
        [S1, unofficial].

    b.  **Boundary Check:**
        If $\tilde{p}$ is outside the volume bounds, skip to the next iteration [S1, unofficial].

    c.  **Calculate Floor and Ceiling Indices:**
        $$\tilde{p}_{fl} \leftarrow \text{floor}(\tilde{p})$$
        $$\tilde{p}_{cl} \leftarrow \text{ceil}(\tilde{p})$$
        [S1, unofficial].
        *Note:* By construction, the driving axis component is integer, so $p_{fl,m} = p_{cl,m} = p_m$ [S1, unofficial].

    d.  **Calculate Interpolation Weights:**
        Compute the distance weights for the linear kernel $w_{lin}(d) = 1 - d$ [S1, unofficial].
        For each dimension $k \in \{1, 2, 3\}$:
        $$w_{fl,k} \leftarrow w_{lin}(\tilde{p}_k - \tilde{p}_{fl,k})$$
        $$w_{cl,k} \leftarrow 1 - w_{fl,k}$$
        [S1, unofficial].
        
        Force the driving axis weights to 1 to enforce 2D interpolation on the plane perpendicular to $m$:
        $$w_{fl,m} \leftarrow 1$$
        $$w_{cl,m} \leftarrow 1$$
        [S1, unofficial].

    e.  **Accumulate Contributions:**
        The four nearest neighbor voxels $\vec{v}^{(i,1-4)}$ are defined by the combinations of floor/ceiling indices [S2, unofficial]. The weights for these neighbors are products of the dimension-wise weights:
        
        Voxel 1 (floor, floor, floor):
        $$w^{(i,1)} \leftarrow w_{fl,1} \cdot w_{fl,2} \cdot w_{fl,3}$$
        $$a \leftarrow a + \text{volume}[\tilde{p}_{fl,1}, \tilde{p}_{fl,2}, \tilde{p}_{fl,3}] \cdot \|\tilde{r}\| \cdot w^{(i,1)}$$
        
        Voxel 2 (floor, ceiling, ceiling):
        $$w^{(i,2)} \leftarrow w_{fl,1} \cdot w_{cl,2} \cdot w_{cl,3}$$
        $$a \leftarrow a + \text{volume}[\tilde{p}_{fl,1}, \tilde{p}_{cl,2}, \tilde{p}_{cl,3}] \cdot \|\tilde{r}\| \cdot w^{(i,2)}$$
        
        Voxel 3 (ceiling, floor, ceiling):
        $$w^{(i,3)} \leftarrow w_{cl,1} \cdot w_{fl,2} \cdot w_{cl,3}$$
        $$a \leftarrow a + \text{volume}[\tilde{p}_{cl,1}, \tilde{p}_{fl,2}, \tilde{p}_{cl,3}] \cdot \|\tilde{r}\| \cdot w^{(i,3)}$$
        
        Voxel 4 (ceiling, ceiling, floor):
        $$w^{(i,4)} \leftarrow w_{cl,1} \cdot w_{cl,2} \cdot w_{fl,3}$$
        $$a \leftarrow a + \text{volume}[\tilde{p}_{cl,1}, \tilde{p}_{cl,2}, \tilde{p}_{fl,3}] \cdot \|\tilde{r}\| \cdot w^{(i,4)}$$
        
        [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generalized_joseph_projector_linear(s, d, volume, volume_dimensions):
    # 1. Compute Ray Vector
    r = [d[k] - s[k] for k in range(3)]
    
    # 2. Identify Driving Axis
    # m is the index (0, 1, or 2) of the component with max absolute value
    m = max(range(3), key=lambda k: abs(r[k]))
    
    # 3. Compute Sampling Increment
    r_hat = [r[k] / r[m] for k in range(3)]
    
    # 4. Compute Sampling Offset
    o = -s[m]
    
    # 5. Determine Sampling Count
    i_max = volume_dimensions[m]
    
    # 6. Initialize Accumulator
    a = 0.0
    
    # Precompute norm of sampling increment
    r_norm = math.sqrt(r_hat[0]**2 + r_hat[1]**2 + r_hat[2]**2)
    
    # 7. Loop Over Sampling Points
    for i in range(i_max):
        # a. Calculate Sampling Point Position
        p = [s[k] + (o + i) * r_hat[k] for k in range(3)]
        
        # b. Boundary Check
        if not (0 <= p[0] < volume_dimensions[0] and
                0 <= p[1] < volume_dimensions[1] and
                0 <= p[2] < volume_dimensions[2]):
            continue
            
        # c. Calculate Floor and Ceiling Indices
        p_fl = [math.floor(p[k]) for k in range(3)]
        p_cl = [math.ceil(p[k]) for k in range(3)]
        
        # d. Calculate Interpolation Weights
        # Linear kernel: w(d) = 1 - d
        w_fl = [1.0 - (p[k] - p_fl[k]) for k in range(3)]
        w_cl = [1.0 - w for w in w_fl]
        
        # Force driving axis weights to 1
        w_fl[m] = 1.0
        w_cl[m] = 1.0
        
        # e. Accumulate Contributions
        # Voxel 1: fl, fl, fl
        idx1 = (int(p_fl[0]), int(p_fl[1]), int(p_fl[2]))
        w1 = w_fl[0] * w_fl[1] * w_fl[2]
        a += volume[idx1] * r_norm * w1
        
        # Voxel 2: fl, cl, cl
        idx2 = (int(p_fl[0]), int(p_cl[1]), int(p_cl[2]))
        w2 = w_fl[0] * w_cl[1] * w_cl[2]
        a += volume[idx2] * r_norm * w2
        
        # Voxel 3: cl, fl, cl
        idx3 = (int(p_cl[0]), int(p_fl[1]), int(p_cl[2]))
        w3 = w_cl[0] * w_fl[1] * w_cl[2]
        a += volume[idx3] * r_norm * w3
        
        # Voxel 4: cl, cl, fl
        idx4 = (int(p_cl[0]), int(p_cl[1]), int(p_fl[2]))
        w4 = w_cl[0] * w_cl[1] * w_fl[2]
        a += volume[idx4] * r_norm * w4
        
    return a
```

**Edge Cases and Pitfalls:**
*   **Integer Components:** When a non-driving-axis component of $\tilde{p}$ is exactly integer, floor and ceiling values coincide, resulting in duplicate neighbor voxels [S2, unofficial]. The algorithm handles this correctly because the interpolation weights ensure that duplicate voxels receive appropriate weights (one weight becomes 0, the other 1, or they sum correctly) [S1, unofficial].
*   **Precision:** The method relies on floating-point arithmetic for position calculation. Standard double precision is recommended to avoid accumulation errors over large volumes [G].
*   **Memory Layout:** Efficiency is highest when the driving axis $m$ does not coincide with the fastest-changing memory index (stride-1 dimension), as this maximizes cache hit rates for parallel threads [S1, unofficial].

## Subtopics

### Generalized Joseph Projector with Spline Interpolation
A variant of the Generalized Joseph Projector that uses a spline interpolation kernel instead of linear interpolation [S1, unofficial]. The spline kernel is defined as $w_{spl}(d) = 1 - 3d + 2d^2$, which is smooth and differentiable at grid points ($d=0$ or $d=1$) [S1, unofficial]. It shows a considerable reduction of high-frequency artifacts compared to oversampled DDA, though residuals are comparable to linear interpolation [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Time complexity is linear with respect to the number of sampling points, which is determined by the grid extent along the driving axis [S1, unofficial].
*   Memory access is steady and read-and-write, optimized for GPU main memory (RAM) [S2, unofficial].

**Measured Performance:**
*   On an Nvidia GTX 970 GPU, with a $512^3$ voxel volume, GJPlin takes 4.97 ms with a 334 GB/s memory access rate [S1, unofficial].
*   On an Nvidia GTX 1080 GPU, GJPlin takes 2.40 ms with a 686 GB/s memory access rate [S1, unofficial].
*   GJP achieves ~600 GB/s memory access rate and computes over 350 projections per second on a GTX 1080 [S2, unofficial].

**Scaling and Trade-offs:**
*   GJP outperforms Siddon’s algorithm (DDA) in memory access rate (factor 3.5) and total run time (factor 1.2) on GPU RAM [S2, unofficial].
*   Unlike DDA, GJP does not require oversampling to model finite beam widths, making it computationally less intensive than oversampled DDA [S2, unofficial].
*   GJP avoids the algorithmic complexity and memory limits of precalculation methods (sparse system matrices), which are limited to small grids ($< 10^6$ voxels) [S1, unofficial].
*   Reconstruction quality is best among tested methods (DDA, DDA 2x, GJPspl) [S1, unofficial].

**When to Use:**
*   Use for calculating individual projections within read-and-write memory on GPUs, specifically for iterative cone beam CT (CBCT) reconstruction [S1, unofficial].
*   Use when high efficiency on GPU RAM is required and texture units are not available or suitable for read-write operations [S2, unofficial].

**When Not to Use:**
*   Avoid if the grid size is very small ($< 10^6$ voxels) and high symmetry can be exploited, as precalculation methods might be more efficient [S1, unofficial].
*   Avoid if parallel beam geometry allows for Fourier space evaluation, which can systematically reduce memory accesses [S1, unofficial].

## Background
The Generalized Joseph Projector was introduced by Jonas Graetz (Dittmann) in 2016/2017 [S1, unofficial][S2, unofficial]. It builds on Joseph's method for 2D projection, extending it to 3D with a branchless formulation suitable for GPU architectures [S1, unofficial]. The method addresses the conflict between sampling quality and processing speed in iterative tomographic reconstruction, leveraging the coherent sampling pattern of parallel threads for high cache hit rates [S1, unofficial].

## Sources
[S1] High performance volume ray casting: A branchless generalized Joseph projector, https://arxiv.org/abs/1609.00958v2, fetched 2026-10-24 (unofficial)
[S2] Simple and efficient raycasting on modern GPU's read-and-write memory for fast forward projections in iterative CBCT reconstruction, http://onlinelibrary.fully3d.org/papers/2017/Fully3D.2017-11-3203040.pdf, fetched 2026-10-25 (unofficial)
