# Parametric Line Segment Voxelization

Also called: 3D line segment 3D raster decomposition, Parametric Method

## Overview
The Parametric Method is an algorithm for generating a 3D line segment primitive by computing points along the segment using a parameter $t$, then mapping these points to voxels [S1, unofficial]. It is identified as having the best performance characteristics in terms of speed and potential for parallelization in GPGPU implementation compared to other methods like the seven-neighbor search [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Start point $S$ and end point $E$ of the line segment [S1, unofficial].
*   **Output:** Array of voxels $V(k)$ representing the 3D raster decomposition of the segment [S1, unofficial].

**Data Structures**
*   $S, E$: 3D coordinate vectors defining the segment endpoints [S1, unofficial].
*   $N$: Integer step count representing the number of voxels in the segment [S1, unofficial].
*   $W$: 3D guiding vector representing the displacement per step [S1, unofficial].
*   $V$: Output array storing the computed voxel coordinates [S1, unofficial].

**Steps**
1. Initialize the start point $S$ and end point $E$ [S1, unofficial].
2. Define $N$ as the integer part of the segment length, specifically $N = \text{int}(\|E - S\|)$ [S1, unofficial].
3. Compute the step vector $W$ using the formula $W = \frac{E - S}{N}$ [S1, unofficial].
4. Loop for $k$ from $0$ to $N$ inclusive: compute the voxel coordinate $VSE(k)$ as $S + W \cdot k$ and store it in the output array [S1, unofficial].

**Formulas**
The position of an arbitrary point $G$ on the line segment is defined parametrically as:
$$G = E t + S(1 - t) = S + (E - S) \cdot t, \quad 0 \le t \le 1$$
where $S$ and $E$ are the start and end points, and $t$ is a continuous parameter [S1, unofficial].

The discrete parameter $t_k$ for the $k$-th step is computed as:
$$t_k = \frac{k}{N}$$
where $N = \text{int}(\|E - S\|)$ and $k = 0, 1, 2, \dots, N$ [S1, unofficial].

The voxel position $G_k$ is calculated as:
$$G_k = S + W \cdot k$$
where $W = \frac{E - S}{N}$ [S1, unofficial]. This is mathematically equivalent to $G_k = S + (E - S) \cdot \frac{k}{N}$ [S1, unofficial].

**Parameters**
*   $N$: The number of steps or voxels in the decomposition, defined as $N = \text{int}(\|E - S\|)$ [S1, unofficial].
*   $W$: The step vector, defined as $W = \frac{E - S}{N}$ [S1, unofficial].

**Pitfalls**
*   For multiple segments with different lengths, allocating computational streams based on the maximum segment length causes redundant computations for shorter segments [S1, unofficial].
*   Branching in the kernel (e.g., checking `if k < n[i]`) causes diverging execution streams, which negatively affects overall GPU speed [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parametric_line_voxelization(S, E):
    """
    Generates voxel coordinates for a 3D line segment using the Parametric Method.
    
    Args:
        S: tuple/list of 3 floats (Start point x, y, z)
        E: tuple/list of 3 floats (End point x, y, z)
        
    Returns:
        list of tuples: Array of voxel coordinates V(k)
    """
    # Compute direction vector
    dx = E[0] - S[0]
    dy = E[1] - S[1]
    dz = E[2] - S[2]
    
    # Compute Euclidean length
    length = (dx*dx + dy*dy + dz*dz) ** 0.5
    
    # Guard for zero-length segment (not specified in sources) [G]
    if length == 0.0:
        return [(S[0], S[1], S[2])]
        
    # Define N as integer part of length
    N = int(length)
    
    # Compute step vector W
    # Note: Source algorithm box loops k:=1 to N, but formula specifies k=0..N.
    # Implementation follows the parametric formula range [S1, unofficial].
    if N == 0:
        W = (0.0, 0.0, 0.0)
    else:
        W = (dx / N, dy / N, dz / N)
        
    voxels = []
    
    # Loop k from 0 to N inclusive
    for k in range(N + 1):
        # Compute voxel position G_k = S + W * k
        vx = S[0] + W[0] * k
        vy = S[1] + W[1] * k
        vz = S[2] + W[2] * k
        voxels.append((vx, vy, vz))
        
    return voxels
```

## Operating characteristics
*   **Time Complexity:** The method requires a single pass over $N$ steps, resulting in linear time complexity relative to the segment length [G].
*   **Memory Complexity:** The algorithm stores $N+1$ voxel coordinates, requiring $O(N)$ memory [G].
*   **Performance:** The method possesses the best performance characteristics in terms of speed and potential for parallelization in GPGPU implementation compared to the seven-neighbor search method [S1, unofficial].
*   **Parallelization:** The search for a specific voxel does not depend on the search for neighboring voxels, enabling high parallelization potential on GPUs [S1, unofficial].
*   **Limitations:** When generating multiple segments of varying lengths, naive parallelization leads to diverging streams and redundant computations for shorter segments, negatively affecting speed [S1, unofficial].
*   **Hardware:** The implementation was tested on NVIDIA CUDA architectures including GeForce GTX 260, GTX 1050, GTX 760, and GTX 1070i [S1, unofficial].

## Background
The Parametric Method is part of a generalized method for generating arbitrary 3D volume graphics primitives $\Gamma(x,y,z)$ bounded by surface $P(x,y,z)$ and curve $\Phi(x,y,z)$ [S1, unofficial]. It was developed and theoretically investigated for generating 3D line segments as basic 3D-graphic volume primitives [S1, unofficial]. The method is specifically designed for GPGPU generation of 3D line segments for volume visualization in 3D graphics systems [S1, unofficial].

## Sources
[S1] 3D Primitives Gpgpu Generation for Volume Visualization in 3D Graphics Systems, https://doi.org/10.48550/arxiv.2009.09500, fetched 2026-10-26 (unofficial)
