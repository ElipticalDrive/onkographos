# Image Transformation Methods

Also called: 5-step shearing, 5-step shearing transformation, Drebin/Hanrahan Transformation, Forward Projection via Transformation, Shearing-Based Transform, Three-Pass Image Transformation, Two-Pass Image Transformation

## Overview
Image Transformation Methods are feed-forward (projective) volume rendering techniques where the volume data is transformed into an intermediate space aligned with the image plane, allowing standard 2D compositing or projection [S2, unofficial]. Unlike image-order methods that trace rays through the volume, these methods enumerate voxels, apply a viewing transformation, and then project the result [S2, unofficial]. They are distinguished from their siblings by their specific decomposition of the transformation into incremental beam and slice updates to exploit spatial coherency and parallelism [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume $V$ represented as a rectilinear grid of resolution $N \times N \times N$ (total $N^3$ voxels) [S2, unofficial]. A $4 \times 4$ homogeneous transformation matrix $M$ mapping object space to image space [S2, unofficial].
*   **Output:** A transformed intermediate volume (or set of slices) ready for 2D projection/compositing [S2, unofficial].

**Data Structures:**
*   **Volume Grid:** A 3D array of voxels with dimensions $N \times N \times N$ [S2, unofficial].
*   **Slices:** A slice $S_{z:k}$ is the set of grid points where $z=k$, i.e., $S_{z:k} = \{(x,y,z) \mid z=k, 0 \le x,y < N\}$ [S2, unofficial].
*   **Beams:** A beam $B_{x:(j,k)}$ is the set of grid points where $y=j$ and $z=k$, i.e., $B_{x:(j,k)} = \{(x,y,z) \mid y=j, z=k, 0 \le x < N\}$ [S2, unofficial].

**Numbered Steps:**
1.  **Seed Phase:** Transform a single grid point (typically the lowest point of the first slice, $v_{0,0,0}$) using a full matrix-vector multiplication [S2, unofficial]. This result serves as the seed for subsequent incremental updates [S2, unofficial].
2.  **Vertical Beam Phase:** Transform the first vertical beam $B_{y:(0,k)}$ (along the y-axis for fixed $x=0, z=k$) using the seed [S2, unofficial]. For adjacent points along the beam, the update is a scalar addition of the second column of $M$ [S2, unofficial].
3.  **Horizontal Beam Phase:** Transform the remaining beams $B_{x:(j,k)}$ for $0 < j < N$ [S2, unofficial]. Use the already transformed beam $B_{y:(j,k)}$ to update the next beam $B_{y:(j+1,k)}$ [S2, unofficial]. The first column of matrix $M$ is used for incremental updates, since the enumeration is along the x-axis [S2, unofficial]. At the end of this phase, slice $S_{z:k}$ is completely transformed [S2, unofficial].
4.  **Slice Phase:** Incrementally update the next slice $S_{z:k+1}$ using the updated slice $S_{z:k}$ [S2, unofficial]. The update vector is the third column of $M$ [S2, unofficial]. This is a vector addition with vector length $N^2$ [S2, unofficial].

**Formulas:**
*   **Transformation Equation:** The position $v$ in object space and $v'$ in image space are related by:
    $$ v' = v M $$
    where $v = [v_x, v_y, v_z, 1]$ and $v' = [v'_x, v'_y, v'_z, 1]$ are row vectors in object and image spaces, and $M$ is the $4 \times 4$ transformation matrix [S2, unofficial].
*   **Incremental Updates:**
    *   Vertical Beam (y-axis): $v'_{next} = v'_{prev} + [m_{01}, m_{11}, m_{21}, 0]$ [S2, unofficial].
    *   Horizontal Beam (x-axis): $v'_{beam_{j+1}} = v'_{beam_j} + [m_{00}, m_{10}, m_{20}, 0]$ [S2, unofficial].
    *   Slice Phase (z-axis): $v'_{slice_{k+1}} = v'_{slice_k} + [m_{02}, m_{12}, m_{22}, 0]$ [S2, unofficial].

**Parameters:**
*   **Resolution $N$:** The grid dimension. Total voxels $N^3$ [S2, unofficial].
*   **Transformation Matrix $M$:** Constructed from Euler angles. Drebin's formulation uses:
    $$ T = P_z Z_e R_z(\psi) R_y(\theta) R_z(\phi) $$
    where $P$ is the transformation, $Z_e$ is a translation, $R_z$ is a perspective z rotation about the Z axis, and $R_y$ is a rotation about the Y axis [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Artifacts:** Direct application of the transformation matrix introduces artifacts in the image [S2, unofficial]. Reconstruction or interpolation in three-dimensions is required to annul these effects [S2, unofficial].
*   **Precision:** Incremental updates accumulate floating-point error [G]. For large $N$, periodic re-computation of the seed or full matrix multiplication may be required to prevent drift [G].
*   **Boundary Conditions:** The incremental scheme assumes regular grid spacing and connectivity [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_volume_incremental(volume, M, N):
    """
    Transforms a volume of size N x N x N using incremental updates.
    M is a 4x4 transformation matrix.
    Returns transformed_volume.
    """
    # Extract update vectors from M (row-vector convention)
    col0 = [M[0][0], M[1][0], M[2][0], 0]
    col1 = [M[0][1], M[1][1], M[2][1], 0]
    col2 = [M[0][2], M[1][2], M[2][2], 0]
    
    # Initialize transformed volume
    transformed_volume = [[[None for _ in range(N)] for _ in range(N)] for _ in range(N)]
    
    # Seed Phase: Transform (0,0,0)
    v_seed = [0, 0, 0, 1]
    v_prime_seed = [
        sum(v_seed[c] * M[c][r] for c in range(4)) for r in range(4)
    ]
    transformed_volume[0][0][0] = v_prime_seed
    
    # Vertical Beam Phase: Transform B_y:(0,0) along y-axis
    for y in range(1, N):
        v_prev = transformed_volume[0][y-1][0]
        v_curr = [v_prev[c] + col1[c] for c in range(4)]
        transformed_volume[0][y][0] = v_curr
        
    # Horizontal Beam Phase: Update beams B_y:(j,0) for j=1 to N-1
    for j in range(1, N):
        for y in range(N):
            v_prev = transformed_volume[j-1][y][0]
            v_curr = [v_prev[c] + col0[c] for c in range(4)]
            transformed_volume[j][y][0] = v_curr
            
    # Slice Phase: Update slices k=1 to N-1
    for k in range(1, N):
        for j in range(N):
            for y in range(N):
                v_prev = transformed_volume[j][y][k-1]
                v_curr = [v_prev[c] + col2[c] for c in range(4)]
                transformed_volume[j][y][k] = v_curr
                
    return transformed_volume
```

## Subtopics

### Three-Pass Image Transformation
Generalized by Hanrahan, this method decomposes the transformation into three passes to reduce resampling stages and improve efficiency and quality for general views. Choose this variant when higher rendering quality and time efficiency for arbitrary viewpoints are required. Three-Pass Image Transformation

## Operating characteristics
*   **Time Complexity:** Standard transformation requires $16N^3$ multiplications and $12N^3$ additions [S2, unofficial]. Using the incremental update scheme with spatial coherency, the complexity is reduced to $3N^3$ additions after one initial matrix-vector multiply [S2, unofficial].
*   **Memory Complexity:** Requires storage for the input volume and the transformed intermediate volume, i.e., $O(N^3)$ [S2, unofficial].
*   **Parallelism:** The method exhibits high parallelism [S2, unofficial].
    *   **Level 1:** Slices can be transformed independently, allowing distribution to multiple processors with no communication [S2, unofficial].
    *   **Level 2:** Within slices, beams can be processed using vector processing or pipelining due to coherency [S2, unofficial].
*   **Strengths:**
    *   Linear scalability on parallel machines [S2, unofficial].
    *   Simple implementation following a feed-forward rotate-and-draw paradigm [S2, unofficial].
    *   Efficient on vector processors due to regular memory access patterns [S2, unofficial].
*   **Limitations:**
    *   Artifacts from direct transformation require post-processing (interpolation/reconstruction) [S2, unofficial].
    *   Quality for general views is lower than the three-pass variant [S1, unofficial].
*   **When to Use:** When rendering on parallel or vector architectures where linear scalability is critical [S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The method was introduced by Drebin, Cole, and Hurst in 1988 [S1, unofficial]. Hanrahan generalized it to a three-pass method in 1990 [S1, unofficial].
*   **Development:** The algorithm was developed to address the inefficiency of direct matrix multiplication for large volumes [S2, unofficial]. It was specifically designed to uncover inherent parallelism schemes for moderately parallel MIMD machines [S2, unofficial].
*   **Usage:** It is a foundational feed-forward volume rendering technique, often cited in the context of parallel volume rendering and shear-warp factorization [S2, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19930023133: Feed-forward volume rendering algorithm for moderately parallel MIMD machines, https://archive.org/details/NASA_NTRS_Archive_19930023133, fetched 2026-10-26 (unofficial)
