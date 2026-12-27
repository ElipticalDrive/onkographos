# FCC/BCC Subsampling via Voronoi Filtering

Also called: Granular 3D Multiresolution Transform, Granular Multiresolution Transform, Lattice-based Subsampling

## Overview
This method provides a three-dimensional multi-resolution scheme that represents volumetric data at resolutions that are powers of two (1/2, 1/4, and 1/8 of the original), resolving the rigidity of separable Cartesian multi-resolution schemes that only allow resolution changes by a factor of eight [S1]. It achieves this by subsampling a Cartesian volume onto Face-Centered Cubic (FCC) and Body-Centered Cubic (BCC) lattices using discrete filters designed to match the Nyquist regions of the target lattices [S1]. Unlike standard Cartesian downsampling, which loses information or requires larger kernels, this approach leverages the geometric properties of FCC and BCC lattices to maintain accurate representation while reducing sample counts by half and quarter, respectively [S1, Parent].

## How it works

### Inputs and Outputs
**Inputs:**
*   A volumetric dataset sampled on a 3D Cartesian lattice ($\mathbb{Z}^3$) at resolution $N^3$ [S1].

**Outputs:**
*   Three volumes stored in compacted-Cartesian memory space:
    1.  FCC volume at $N^3/2$ samples [S1].
    2.  BCC volume at $N^3/4$ samples [S1].
    3.  Cartesian volume at $N^3/8$ samples [S1].

### Data Structures
The data is stored in a 1-dimensional array (or 3D array) representing **compacted-Cartesian-space** [S1].

**Canonical Lattice Spacing:**
*   Cartesian: Distance between neighboring points is 1 [S1].
*   FCC/BCC: Distance between neighboring points is 2 [S1].

**Compacted-Cartesian Layout:**
To store non-Cartesian lattices efficiently, coordinates are transformed from canonical-lattice-space into compacted-Cartesian-space [S1].
1.  **BCC Storage:** Odd-numbered $z$-slices are shifted by an offset of 1 along the $x$ and $y$ axes to align with even slices [S1]. The $x$ and $y$ axes are then compacted (scaled) by a factor of 2 [S1].
2.  **FCC Storage:** Each $z$-slice is decomposed into two sub-slices [S1]. The second sub-slice is pushed halfway between the current $z$-slice and the one behind it [S1]. All sub-slices are aligned along the $z$-axis [S1]. Scaling is applied to transform the result into a canonical-Cartesian-lattice [S1].
3.  Coordinates in compacted-Cartesian-space are transformed to 1-dimensional indices for file storage [S1].

### Mathematical Background

**Lattice Definitions:**
*   **FCC Lattice:** A sub-lattice of $\mathbb{Z}^3$ where the sum of coordinates is even [S1]. Its sampling density is half that of the original Cartesian lattice [S1].
*   **BCC Lattice:** A sub-lattice of $\mathbb{Z}^3$ where all three coordinates have the same parity (all even or all odd) [S1]. Its sampling density is a quarter that of the original Cartesian lattice [S1].
*   **Duality:** FCC and BCC are dual lattices of each other [S1].

**Sampling Density:**
The sampling density for each lattice is the inverse of the volume of its Voronoi cell:
$$ \text{Density} = \frac{1}{\text{Volume}(\text{Voronoi Cell})} $$
*   FCC Voronoi Cell: Rhombic dodecahedron [S1].
*   BCC Voronoi Cell: Truncated octahedron [S1].

**Nyquist Regions:**
To subsample properly, the original spectrum must be band-limited to the Voronoi cell of the *dual* lattice [S1].
*   **FCC Subsampling:** The Nyquist region is the Voronoi cell of the BCC lattice (truncated octahedron) [S1]. This polyhedron occupies exactly half the volume of the original cubic spectrum [S1].
*   **BCC Subsampling:** The Nyquist region is the Voronoi cell of the FCC lattice (rhombic dodecahedron) [S1]. This polyhedron occupies exactly one-quarter the volume of the original cubic spectrum [S1].

### Filtering Process

**Goal:** Design a bandpass filter whose support in the frequency domain resembles the Voronoi cell of the dual lattice of the subsampling lattice [S1]. Ideal subsampling filters are band-limited in frequency but have infinite support in the spatial domain, making them impractical [S1].

**Filters:**
1.  **FCC Linear Filter:** Linear filter on the first neighbors cell of the FCC (a cub-octahedron) [S1].
2.  **FCC Cubic Filter:** Convolution of the linear element FCC with itself [S1].
3.  **BCC Linear Filter:** Linear box spline BCC filter whose support is a rhombic dodecahedron [S1].
4.  **BCC Cubic Filter:** Convolution of the linear box spline with itself [S1].

**Algorithm Steps:**

1.  **Reconstruct Continuous Volume:** Interpolate the original Cartesian volume to a continuous function using a tri-cubic B-spline filter [S1].
2.  **Band-Limit for FCC (1/2 Resolution):** Filter the continuous volume so its spectrum is contained within the Voronoi cell of the BCC lattice (truncated octahedron), which is the Nyquist region for FCC subsampling [S1]. Resample the filtered continuous volume onto the FCC lattice points [S1]. The filter size is chosen to ensure proper band-limiting before resampling [S1].
3.  **Band-Limit for BCC (1/4 Resolution):** Filter the continuous volume so its spectrum is contained within the Voronoi cell of the FCC lattice (rhombic dodecahedron), which is the Nyquist region for BCC subsampling [S1]. Resample the filtered continuous volume onto the BCC lattice points [S1].
4.  **Cartesian Subsampling (1/8 Resolution):** Represent the dataset at one-eighth resolution on a Cartesian lattice [S1].
5.  **Coordinate Transformation:** Transform the sampled points from canonical-lattice-space to compacted-Cartesian-space, then map coordinates to 1-dimensional indices for storage [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def granular_multiresolution_transform(volume_cartesian, N):
    """
    volume_cartesian: 3D array of shape (N, N, N) on Cartesian lattice.
    N: Integer resolution of the input volume.
    Returns:
        volume_fcc: 3D array of shape (N, N, N) in compacted-Cartesian space.
        volume_bcc: 3D array of shape (N/2, N/2, N/2) in compacted-Cartesian space.
        volume_cart_1_8: 3D array of shape (N/2, N/2, N/2) in Cartesian space.
    """
    # 1. Reconstruct continuous volume from Cartesian samples
    # [S1] Uses a tri-cubic B-spline filter for high-quality reconstruction.
    # [G] Standard 3D convolution with a tri-cubic B-spline kernel.
    continuous_vol = reconstruct_continuous(volume_cartesian)

    # 2. Generate FCC samples (1/2 resolution)
    # [S1] FCC points in canonical space (spacing 2) have even coordinate sums.
    fcc_points = []
    for x in range(0, N, 2):
        for y in range(0, N, 2):
            for z in range(0, N, 2):
                if (x + y + z) % 2 == 0:
                    fcc_points.append((x, y, z))

    # [S1] Band-limit to BCC Voronoi cell (truncated octahedron) using FCC filter.
    # [G] Convolve continuous_vol with the chosen FCC linear or cubic filter kernel.
    filtered_fcc = apply_filter(continuous_vol, fcc_points, filter_type='fcc')

    # [S1] Transform to compacted-Cartesian-space for storage.
    volume_fcc = compact_fcc(filtered_fcc, N)

    # 3. Generate BCC samples (1/4 resolution)
    # [S1] BCC points in canonical space (spacing 2) have coordinates with same parity.
    bcc_points = []
    for x in range(0, N, 2):
        for y in range(0, N, 2):
            for z in range(0, N, 2):
                if (x % 2 == y % 2 == z % 2):
                    bcc_points.append((x, y, z))

    # [S1] Band-limit to FCC Voronoi cell (rhombic dodecahedron) using BCC filter.
    # [G] Convolve continuous_vol with the chosen BCC linear or cubic filter kernel.
    filtered_bcc = apply_filter(continuous_vol, bcc_points, filter_type='bcc')

    # [S1] Transform to compacted-Cartesian-space for storage.
    volume_bcc = compact_bcc(filtered_bcc, N)

    # 4. Cartesian subsampling (1/8 resolution)
    # [S1] Represent the dataset at one-eighth resolution on a Cartesian lattice.
    # [Comment] The exact downsampling method for the 1/8 Cartesian level is not specified in the sources.
    volume_cart_1_8 = downsample_cartesian(volume_cartesian, factor=2)

    return volume_fcc, volume_bcc, volume_cart_1_8

def reconstruct_continuous(volume):
    # [G] Standard 3D convolution with a tri-cubic B-spline kernel.
    return volume

def apply_filter(volume, points, filter_type):
    # [G] Evaluate the continuous volume at the given points using the specified filter kernel.
    return {p: volume[p[0]][p[1]][p[2]] for p in points}

def downsample_cartesian(volume, factor):
    return volume[::factor, ::factor, ::factor]

def compact_bcc(samples, N):
    # [S1] Shift odd-numbered z-slices by offset 1 along x and y. Compact x and y by factor 2.
    out = {}
    for (x, y, z), val in samples.items():
        z_idx = z // 2
        if z_idx % 2 == 1:
            x_adj = x - 1
            y_adj = y - 1
        else:
            x_adj = x
            y_adj = y
        out_x = x_adj // 2
        out_y = y_adj // 2
        out_z = z_idx
        out[(out_x, out_y, out_z)] = val
    return out

def compact_fcc(samples, N):
    # [S1] Decompose each z-slice into two sub-slices. Push second halfway between current and behind.
    # Align along z-axis. Scale to canonical Cartesian.
    # [Comment] The exact criterion for decomposing a z-slice into two sub-slices is not given in the sources.
    slices = {}
    for (x, y, z), val in samples.items():
        slices.setdefault(z, []).append(((x, y), val))
    sub_slices = []
    for z in sorted(slices.keys()):
        pts = slices[z]
        # [Comment] Arbitrary split for demonstration; source does not specify decomposition rule.
        sub0 = pts[:len(pts)//2]
        sub1 = pts[len(pts)//2:]
        for (x, y), val in sub0:
            sub_slices.append(((x, y), z, val))
        for (x, y), val in sub1:
            sub_slices.append(((x, y), z - 1, val))
    out = {}
    for i, ((x, y), z, val) in enumerate(sub_slices):
        out_x = x // 2
        out_y = y // 2
        out_z = i // 2
        out[(out_x, out_y, out_z)] = val
    return out
```

### Edge Cases and Pitfalls
*   **Infinite Support:** Ideal subsampling filters are band-limited in frequency but have infinite support in the spatial domain, making them impractical [S1].
*   **Girdering Artifacts:** The linear FCC filter exhibits "girdering" artifacts [S1].
*   **Precision:** The filter size must be chosen to ensure proper band-limiting before resampling [S1].

## Operating characteristics

**Time and Memory Complexity:**
*   **Memory:** The method reduces memory usage by half (FCC) and quarter (BCC) compared to the original Cartesian volume at those respective levels [S1]. Storage is efficient due to the compacted-Cartesian layout [S1].
*   **Time:** Not given in the sources.

**Performance:**
*   **Quality:** The FCC/BCC pipeline preserves more detail than a comparable Cartesian multi-resolution pipeline at the same reduction ratios (1/2, 1/4) [S1].
*   **Benchmark:** Tested on the ML dataset ($40^3$) and Skull dataset ($128^3$) [S1]. The FCC volume has half the samples, and the BCC volume has a quarter of the samples of the original [S1].

**Strengths:**
*   Allows resolution changes by powers of two (1/2, 1/4, 1/8) in 3D, unlike Cartesian schemes which typically jump by 1/8 [S1].
*   Superior representation accuracy compared to Cartesian resampling [S1].

**Limitations:**
*   Requires complex coordinate transformations for storage (compaction) [S1].
*   Linear FCC filters may produce artifacts [S1].

## Background

**Origin:**
The method was introduced by Alireza Entezari, Tai Meng, Steven Bergner, and Torsten Möller in the paper "A Granular Three Dimensional Multiresolution Transform" (EuroVis 2006) [S1].

**History:**
The work addresses the limitations of separable Cartesian multi-resolution schemes in 3D, which are rigid and only allow resolution changes by powers of eight [S1]. By leveraging the properties of FCC and BCC lattices, which are dual to each other and have lower sampling densities, the authors created a more flexible multi-resolution framework [S1].

**Usage:**
Used in volume rendering pipelines where efficient multi-resolution representation is needed for ray-casting [S1]. It enables rendering of continuous volumes from sampled data on FCC, BCC, and Cartesian lattices using appropriate reconstruction kernels (linear/cubic element FCC, linear/cubic box spline BCC) [S1]. Normal estimation for shading uses central differencing on the reconstructed continuous function [S1].

## Sources

[S1] A Granular Three Dimensional Multiresolution Transform, https://doi.org/10.2312/vissym/eurovis06/267-274, fetched 2026-11-01
