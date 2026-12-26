# BCC Grid Sampling

Also called: BCC Lattice Sampling, BCC sampling, Body Centered Cartesian, Body-Centered Cubic Lattice

## Overview
BCC Grid Sampling is a 3D sampling method that stores volume data on a Body-Centered Cartesian (BCC) lattice, reducing the number of required sample points to 71% of a standard Cubic Cartesian (CC) grid [S1, unofficial][S3, book]. It differs from its sibling [FCC/BCC Subsampling via Voronoi Filtering](20504-fcc-bcc-subsampling-via-voronoi-filtering.md) by providing a regular, matrix-definable lattice structure optimized for point-based rendering with spherical filters [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous 3D volume signal $f(x,y,z)$ and a sampling distance $T$ [S2].
*   **Output:** A set of sample values stored in a 3D array indexed by $(i, j, k)$, corresponding to spatial positions defined by the BCC lattice [S2].

**Data Structures:**
The data is stored in a standard 3D array [S2]. The logical BCC structure is mapped to this array such that every second plane (indexed by $k$) is implicitly translated by half the sampling distance in the $x$ and $y$ directions, and the distance between planes in the $z$ direction is $T/2$ [S2].

**Sampling Matrix:**
The spatial position $(x, y, z)$ for a given array index $(i, j, k)$ is computed using the sampling matrix $V_{BCC}$ [S2]:

$$
\begin{pmatrix} x \\ y \\ z \end{pmatrix} = V_{BCC} \begin{pmatrix} i \\ j \\ k \end{pmatrix}
$$

Where $V_{BCC}$ is defined as [S2]:

$$
V_{BCC} = \begin{pmatrix} T & 0 & \frac{1}{2}T (k \bmod 2) \\ 0 & T & \frac{1}{2}T (k \bmod 2) \\ 0 & 0 & \frac{1}{2}T \end{pmatrix} \quad \text{for } k > 0
$$

*Note: The source text contains an OCR typo in the denominator ($\frac{1}{2k}$); the geometric description explicitly states a translation of "half the sampling distance", so $\frac{1}{2}T$ is used [S2].*

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bcc_grid_sampling(volume_func, T, Nx, Ny, Nz):
    # Allocate 3D array for samples [G]
    samples = [[[0.0 for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    for k in range(Nz):
        # Calculate z position from matrix row 3
        z = k * (T / 2)
        
        # Calculate x/y shift from matrix rows 1 and 2
        shift = (T / 2) * (k % 2)
        
        for i in range(Nx):
            x = i * T + shift
            for j in range(Ny):
                y = j * T + shift
                samples[i][j][k] = volume_func(x, y, z)
                
    return samples
```

**Parameters:**
*   $T$: Sampling distance [S2].
*   $N_x, N_y, N_z$: Array dimensions along the $x$, $y$, and $z$ axes [G].
*   $k$: The array index along the $z$-dimension [S2].

**Edge Cases and Pitfalls:**
*   **Aliasing with Trilinear Filters:** Reconstructing a BCC grid using trilinear filters leads to aliasing because the trilinear filter's frequency response is not radially symmetric [S1, unofficial][S3, book]. This asymmetry fails to preserve the spherical shape of the BCC grid-sampled volume's frequency spectrum, including higher spectra during interpolation [S1, unofficial][S3, book].
*   **Boundary Handling:** Not given in the sources.

## Subtopics

### [FCC Lattice Sampling](13653-fcc-lattice-sampling.md)
FCC Lattice Sampling is a 3D sampling method that defines a lattice as a subset of the Cartesian lattice, offering superior sampling efficiency and optimality for signals sampled at a depressed rate. It differs from its sibling BCC Grid Sampling by being optimal for depressed-rate signals, whereas BCC is optimal for band-limited and isotropic signals. It provides the densest packings of equal-sized spheres among regular lattices, making it space-efficient for storage.

### BCC Lattice Storage
BCC Lattice Storage is a storage scheme where the BCC grid gives rise to two interleaved CC grids with sampling intervals that require only 71% of the samples of a usual cubic Cartesian (CC) grid [S1, unofficial][S3, book]. A 4D extension allows time-varying volumes to be stored at 50% of the 4D CC samples [S3, book]. It is best used with point-based object-order methods using spherical filters to preserve the frequency spectrum's spherical shape [S3, book]. Reconstruction with trilinear filters causes aliasing [S3, book].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** BCC lattices reduce file sizes and processing memory requirements by nearly 30% compared to Cartesian lattices [S2]. Specifically, a BCC grid requires 71% of the samples of a CC grid [S1, unofficial][S3, book].
*   **Time:** BCC rendering took 70% of the time of CC rendering for the Foot dataset [S1, unofficial]. Theußl et al. achieved speedups of roughly 30% for volume rendering [S2].

**Scaling:**
The reduction in sample count scales with dimensionality; for 4D data, the reduction is 50% [S3, book].

**Strengths and Limitations:**
*   **Strengths:** More efficient sphere packing in 3D reduces data size and processing time [S2]. Optimal for spherically bandlimited signals [S1, unofficial].
*   **Limitations:** Not suitable for reconstruction with non-spherical filters (e.g., trilinear) due to aliasing [S1, unofficial][S3, book]. Requires point-based object-order methods with spherical filters for optimal results [S1, unofficial][S3, book].

**When to use/not use:**
Use when memory bandwidth or storage is a bottleneck and the volume data is spherically bandlimited (common in many volume generation kernels) [S1, unofficial][S3, book]. Do not use if the rendering pipeline relies on standard trilinear interpolation without modification, as this will introduce aliasing artifacts [S1, unofficial][S3, book].

## Background
The BCC lattice was proposed by Theußl et al. to reduce file sizes and processing time for volume rendering by nearly 30% [S2]. The approach reduces the sampling problem to the mathematical problem of packing spheres in three dimensions, noting that the FCC packing in the frequency domain corresponds to the BCC lattice in the spatial domain [S2]. The concept extends to higher dimensions, such as 4D volumes [S3, book]. Neophytou & Mueller extended the 4D reduction to 50% [S2].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
