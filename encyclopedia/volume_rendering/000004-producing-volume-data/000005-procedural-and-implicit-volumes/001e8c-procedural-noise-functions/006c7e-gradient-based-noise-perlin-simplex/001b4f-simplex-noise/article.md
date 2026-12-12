# Simplex Noise

Also called: 3D Simplex Noise, SNoise, Simplex Noise 3D

## Overview
Simplex Noise is a gradient-based procedural noise function that replaces the axis-aligned integer cubic lattice of Perlin noise with a simplex grid (triangles in 2D, tetrahedra in 3D) to reduce computational complexity and eliminate directional artifacts [S1, S11]. It generates smooth, pseudo-random scalar fields by evaluating contributions from the corners of the simplex cell containing the query point, using a radial falloff kernel and fixed gradient vectors [S6, S10, unofficial]. Unlike [Perlin Noise 2D](4211-perlin-noise-2d.md) which uses a square grid, Simplex Noise uses a skewed triangular/tetrahedral grid, resulting in rounder shapes and fewer visual artifacts [S3, S11].

## How it works
**Inputs:** A query point $\mathbf{P} = (x, y, z)$ in 3D space, a permutation table `perm` of size 512, and a gradient table `grad3` of 12 vectors [S2, S7, unofficial].
**Outputs:** A scalar noise value $N \in [-1, 1]$ [S7, S10, unofficial].

**Data Structures:**
1.  **Permutation Table (`perm`):** An array of 512 integers. It consists of a shuffled permutation of integers $0 \dots 255$ repeated twice to avoid modulo arithmetic during index lookup [S7, unofficial].
2.  **Gradient Table (`grad3`):** An array of 12 3D vectors representing the face diagonals of a cube [S13, unofficial]. The vectors are:
    $$
    \begin{aligned}
    &(1,1,0), (-1,1,0), (1,-1,0), (-1,-1,0), \\
    &(1,0,1), (-1,0,1), (1,0,-1), (-1,0,-1), \\
    &(0,1,1), (0,-1,1), (0,1,-1), (0,-1,-1)
    \end{aligned}
    $$
    [S13, unofficial].

**Constants:**
*   Skew factor $F_3 = 1/3$ [S7, S10, unofficial].
*   Unskew factor $G_3 = 1/6$ [S7, S10, unofficial].
*   Softening constant $0.6$ [S7, S10, unofficial].
*   Scaling factor $32.0$ [S7, S8, unofficial].

**Algorithm Steps:**

1.  **Skew Input Space:** Transform the input point $\mathbf{P}$ into the skewed simplex grid to determine the containing cell [S7, unofficial].
    $$ s = (x + y + z) \cdot F_3 $$
    $$ i = \lfloor x + s \rfloor, \quad j = \lfloor y + s \rfloor, \quad k = \lfloor z + s \rfloor $$
    The integers $(i, j, k)$ are the indices of the cell origin in the skewed grid [S7, S10, unofficial].

2.  **Unskew Cell Origin:** Transform the cell origin back to the original coordinate system to find the base point $\mathbf{V}_0$ of the simplex [S2, unofficial].
    $$ t = (i + j + k) \cdot G_3 $$
    $$ X_0 = i - t, \quad Y_0 = j - t, \quad Z_0 = k - t $$
    The vector $\mathbf{V}_0 = (X_0, Y_0, Z_0)$ is the unskewed origin of the cell [S2, unofficial].

3.  **Compute Relative Coordinates:** Calculate the vector from the cell origin to the query point [S7, unofficial].
    $$ x_0 = x - X_0, \quad y_0 = y - Y_0, \quad z_0 = z - Z_0 $$
    These coordinates $(x_0, y_0, z_0)$ determine which of the 6 possible simplex types (tetrahedra) the point lies within [S7, S10, unofficial].

4.  **Determine Simplex Corners:** Identify the offsets $(i_1, j_1, k_1)$ and $(i_2, j_2, k_2)$ for the second and third corners of the simplex relative to the cell origin $(i,j,k)$ [S8, unofficial]. The fourth corner is always $(1,1,1)$ relative to the origin [S2, unofficial]. The offsets are determined by comparing $x_0, y_0, z_0$ [S8, unofficial]:
    *   If $x_0 \ge y_0$:
        *   If $y_0 \ge z_0$: $\{i_1,j_1,k_1\} = \{1,0,0\}, \{i_2,j_2,k_2\} = \{1,1,0\}$ (XY Z order) [S7, unofficial].
        *   Else if $x_0 \ge z_0$: $\{i_1,j_1,k_1\} = \{1,0,0\}, \{i_2,j_2,k_2\} = \{1,0,1\}$ (XZ Y order) [S7, unofficial].
        *   Else: $\{i_1,j_1,k_1\} = \{0,0,1\}, \{i_2,j_2,k_2\} = \{1,0,1\}$ (ZXY order) [S7, unofficial].
    *   Else ($x_0 < y_0$):
        *   If $y_0 < z_0$: $\{i_1,j_1,k_1\} = \{0,0,1\}, \{i_2,j_2,k_2\} = \{0,1,1\}$ (ZYX order) [S7, unofficial].
        *   Else if $x_0 < z_0$: $\{i_1,j_1,k_1\} = \{0,1,0\}, \{i_2,j_2,k_2\} = \{0,1,1\}$ (YZX order) [S7, unofficial].
        *   Else: $\{i_1,j_1,k_1\} = \{0,1,0\}, \{i_2,j_2,k_2\} = \{1,1,0\}$ (YXZ order) [S7, unofficial].

5.  **Compute Corner Offsets in Unskewed Space:** Calculate the vectors from the cell origin to the other three corners in the original coordinate system [S7, unofficial].
    $$
    \begin{aligned}
    x_1 &= x_0 - i_1 + G_3, & y_1 &= y_0 - j_1 + G_3, & z_1 &= z_0 - k_1 + G_3 \\
    x_2 &= x_0 - i_2 + 2G_3, & y_2 &= y_0 - j_2 + 2G_3, & z_2 &= z_0 - k_2 + 2G_3 \\
    x_3 &= x_0 - 1 + 3G_3, & y_3 &= y_0 - 1 + 3G_3, & z_3 &= z_0 - 1 + 3G_3
    \end{aligned}
    $$

6.  **Hash Gradient Indices:** Map the integer coordinates of the four corners to gradient indices using the permutation table [S2, unofficial].
    $$
    \begin{aligned}
    ii &= i \ \& \ 255, \quad jj = j \ \& \ 255, \quad kk = k \ \& \ 255 \\
    gi_0 &= \text{perm}[ii + \text{perm}[jj + \text{perm}[kk]]] \ \% \ 12 \\
    gi_1 &= \text{perm}[ii + i_1 + \text{perm}[jj + j_1 + \text{perm}[kk + k_1]]] \ \% \ 12 \\
    gi_2 &= \text{perm}[ii + i_2 + \text{perm}[jj + j_2 + \text{perm}[kk + k_2]]] \ \% \ 12 \\
    gi_3 &= \text{perm}[ii + 1 + \text{perm}[jj + 1 + \text{perm}[kk + 1]]] \ \% \ 12
    \end{aligned}
    $$

7.  **Compute Corner Contributions:** For each corner $k \in \{0, 1, 2, 3\}$, calculate the radial falloff factor $t_k$ and the contribution $n_k$ [S7, S10, unofficial].
    $$ t_k = 0.6 - x_k^2 - y_k^2 - z_k^2 $$
    If $t_k < 0$, then $n_k = 0$. Otherwise:
    $$ n_k = t_k^2 \cdot t_k^2 \cdot \text{dot}(\mathbf{g}_{gi_k}, (x_k, y_k, z_k)) $$
    where $\mathbf{g}_{gi_k}$ is the gradient vector from `grad3` at index $gi_k$, and $\text{dot}$ is the standard dot product [S7, S10, unofficial].

8.  **Sum and Scale:**
    $$ N = 32.0 \cdot (n_0 + n_1 + n_2 + n_3) $$
    [S7, S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simplex_noise_3d(x, y, z, perm, grad3):
    # Constants
    F3 = 1.0 / 3.0
    G3 = 1.0 / 6.0
    
    # 1. Skew input space
    s = (x + y + z) * F3
    i = floor(x + s)
    j = floor(y + s)
    k = floor(z + s)
    
    # 2. Unskew cell origin
    t = (i + j + k) * G3
    X0 = i - t
    Y0 = j - t
    Z0 = k - t
    
    # 3. Relative coordinates from cell origin
    x0 = x - X0
    y0 = y - Y0
    z0 = z - Z0
    
    # 4. Determine simplex corners (i1,j1,k1) and (i2,j2,k2)
    if x0 >= y0:
        if y0 >= z0:
            i1, j1, k1 = 1, 0, 0
            i2, j2, k2 = 1, 1, 0
        elif x0 >= z0:
            i1, j1, k1 = 1, 0, 0
            i2, j2, k2 = 1, 0, 1
        else:
            i1, j1, k1 = 0, 0, 1
            i2, j2, k2 = 1, 0, 1
    else:
        if y0 < z0:
            i1, j1, k1 = 0, 0, 1
            i2, j2, k2 = 0, 1, 1
        elif x0 < z0:
            i1, j1, k1 = 0, 1, 0
            i2, j2, k2 = 0, 1, 1
        else:
            i1, j1, k1 = 0, 1, 0
            i2, j2, k2 = 1, 1, 0
            
    # 5. Compute corner offsets in unskewed space
    x1 = x0 - i1 + G3
    y1 = y0 - j1 + G3
    z1 = z0 - k1 + G3
    
    x2 = x0 - i2 + 2.0 * G3
    y2 = y0 - j2 + 2.0 * G3
    z2 = z0 - k2 + 2.0 * G3
    
    x3 = x0 - 1.0 + 3.0 * G3
    y3 = y0 - 1.0 + 3.0 * G3
    z3 = z0 - 1.0 + 3.0 * G3
    
    # 6. Hash gradient indices
    ii = i & 255
    jj = j & 255
    kk = k & 255
    
    gi0 = perm[ii + perm[jj + perm[kk]]] % 12
    gi1 = perm[ii + i1 + perm[jj + j1 + perm[kk + k1]]] % 12
    gi2 = perm[ii + i2 + perm[jj + j2 + perm[kk + k2]]] % 12
    gi3 = perm[ii + 1 + perm[jj + 1 + perm[kk + 1]]] % 12
    
    # 7. Compute contributions
    def contrib(tx, ty, tz, gi):
        t = 0.6 - tx*tx - ty*ty - tz*tz
        if t < 0:
            return 0.0
        t *= t
        g = grad3[gi]
        return t * t * (g[0]*tx + g[1]*ty + g[2]*tz)
        
    n0 = contrib(x0, y0, z0, gi0)
    n1 = contrib(x1, y1, z1, gi1)
    n2 = contrib(x2, y2, z2, gi2)
    n3 = contrib(x3, y3, z3, gi3)
    
    # 8. Sum and scale
    return 32.0 * (n0 + n1 + n2 + n3)
```

## Subtopics

### [Simplex Noise 3D Gradient](3496-simplex-noise-3d-gradient.md)
Computes the 3D Simplex Noise value and its spatial gradient simultaneously in a single pass. It solves the problem of generating procedural scalar fields with analytic derivatives, which are required for isosurface extraction and gradient-based effects. It sets itself apart from [Simplex Noise 2D](4155-simplex-noise-2d.md) by operating in three dimensions using tetrahedral simplices, and from [Simplex Noise](978-simplex-noise.md) by explicitly returning the gradient vector alongside the scalar value, enabling direct use in physics simulations or surface normal calculation without finite-difference approximation.

### [Simplex Noise 2D](4155-simplex-noise-2d.md)
Simplex Noise 2D is a gradient-based procedural noise function that generates smooth, continuous scalar fields using a skewed triangular grid, fixed gradient vectors, and a permutation lookup table. It addresses the visual anisotropy and high computational cost of higher-dimensional Perlin noise by replacing the axis-aligned hypercube lattice with a simplex grid. The method computes contributions from three surrounding simplex corners instead of four or eight, eliminating directional artifacts.

### [Simplex-based Encoding](9582-simplex-based-encoding.md)
Simplex-based encoding is a method for representing graphics primitives (such as images, Signed Distance Fields, and NeRFs) using simplex-based structures instead of traditional grid-based structures. It solves the problem of exponential computational overhead ($2^n$ vertices) inherent in grid-based representations by reducing the number of vertices per cell to linear scaling ($n+1$ vertices) with dimensionality. It sets itself apart from its siblings, such as [Simplex Noise](978-simplex-noise.md) which generates scalar fields, by using the simplex topology specifically for efficient feature storage and interpolation in high-dimensional encoding spaces, often combined with hash tables and neural networks.

### [Fractal Brownian Motion (fBm) via Octave Summation](16998-fractal-brownian-motion-fbm-via-octave-summation.md)
Fractal Brownian Motion (fBm) via Octave Summation generates multi-scale procedural volume data by summing multiple octaves of a base noise function with increasing frequency and decreasing amplitude. It solves the problem of creating self-similar, complex natural patterns (like terrain or clouds) from a simple base function. Unlike its siblings, which generate single-scale fields, fBm combines them into a hierarchical structure where higher frequencies add fine detail and lower frequencies define large-scale structure. It is often described as a "poor man's Fourier series" because it approximates spectral synthesis using discrete noise bands rather than continuous sine waves.

### [Surface Noise (Sparse Convolution)](18357-surface-noise-sparse-convolution.md)
Surface Noise defines procedural noise directly on a surface geometry so that features flow along curvatures and adapt to topology changes, without requiring global planar mapping or texture coordinates. Unlike [Simplex Noise](978-simplex-noise.md) which generates a 3D scalar field, this method evaluates 2D noise patterns intrinsically on the surface, allowing anisotropic textures (e.g., fibers) to wrap around objects naturally.

## Operating characteristics
**Time Complexity:** $O(1)$ per evaluation in fixed dimensions [S11]. The number of operations is constant regardless of the input coordinates, dominated by a few floating-point multiplications and table lookups [S11].
**Memory Complexity:** $O(1)$ auxiliary space, requiring only the fixed-size permutation table (512 integers) and gradient table (12 vectors) [S2, S7, unofficial].
**Performance:** Simplex noise requires fewer multiplications than classic Perlin noise and scales to higher dimensions with complexity $O(n^2)$ for $n$ dimensions, compared to $O(n 2^n)$ for classic noise [S14, unofficial]. This makes it easier to implement in hardware and more efficient for higher-dimensional noise (e.g., 4D for time) [S11][S14, unofficial].
**Strengths:** Eliminates directional artifacts common in cubic lattice noise; produces rounder shapes; computationally efficient; scales well to higher dimensions [S1, S3, S11].
**Limitations:** The algorithm is patented, which restricts its use in commercial implementations [S14, unofficial]. The gradient vectors are not normalized in the standard implementation, which can cause slight variations in amplitude depending on the gradient direction [G].

## Background
Simplex Noise was introduced by Olano et al. as an improvement over Perlin noise [S1]. It was designed to lower computational complexity and eliminate undesired directional artifacts associated with the integer cubic lattice [S1, S11]. The method is based on a simplex grid, which in 3D consists of tetrahedra [S2, S9, unofficial]. An optimized implementation by Stefan Gustavson and Peter Eastman, often referred to as SNoise, became the standard reference implementation [S2, unofficial]. It is widely used in procedural generation for terrain, textures, and volumetric effects [S3][S8, unofficial].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] Show HN: Basic voxel engine in WebGL/JavaScript with full source, https://github.com/Lallassu/vox2, fetched 2026-10-26 (unofficial)
[S3] Pseudorandom Noise for Real-Time Volumetric Rendering of Fire in a Production System, https://doi.org/10.2312/vg/vg-pbg08/129-136, fetched 2026-10-26
[S4] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S5] SebLague/Godot-Marching-Cubes, https://github.com/SebLague/Godot-Marching-Cubes, fetched 2026-10-26 (unofficial)
[S6] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S7] tcgj/terrain-generator, https://github.com/tcgj/terrain-generator, fetched 2026-10-27 (unofficial)
[S8] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S9] billiam-dev/Isosurface-Generation, https://github.com/billiam-dev/Isosurface-Generation, fetched 2026-10-27 (unofficial)
[S10] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
[S11] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
[S12] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
[S13] Markyparky56/dualmc-compute, https://github.com/Markyparky56/dualmc-compute, fetched 2026-10-27 (unofficial)
[S14] Voxel-Based Procedural Terrain Generation | PDF | Voxel | Rendering ..., https://www.scribd.com/document/840779393/Procedural-Terrain-Generation-Using-Voxels, fetched 2026-10-29 (unofficial)
[S15] Efficient Encoding of Graphics Primitives with Simplex-based Structures, https://doi.org/10.48550/arxiv.2311.15439, fetched 2026-10-26 (unofficial)
