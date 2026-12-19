# BCC Grid Rendering

Also called: BCC Splatting, BCC vs CC Grid Rendering, Body-Centered Cartesian Grid, Splatting on BCC Grids, Volume Rendering via Splatting

## Overview
BCC Grid Rendering is a volume splatting technique that maps volumetric data onto a Body-Centered Cartesian (BCC) lattice instead of a standard Cubic Cartesian (CC) grid to reduce the number of required sample points while assuming spherically bandlimited signals for lossless compression [S3, unofficial]. It modifies an existing splatter algorithm to operate on BCC grids, compared against Cartesian grids [S1, unofficial].

## How it works
**Inputs:** Volumetric scalar field data defined on a BCC lattice; camera parameters; rendering resolution [S1, unofficial][G].
**Outputs:** Rendered 2D image [S1, unofficial].

**Data Structures:**
The volume is stored as a set of points on a BCC lattice [S1, unofficial]. The primitive representation follows the parent [Splatting](23-splatting.md) shared principles [G].

**Steps:**
1.  **Data Representation:** Store volumetric data on the BCC lattice points [S1, unofficial]. The method assumes spherically bandlimited signals to maintain lossless compression [S3, unofficial].
2.  **Transformation:** Transform voxel positions from volume space to screen space using standard projection matrices [G].
3.  **Splatting:** Project the transformed primitives onto the 2D image plane following the parent splatting mechanism [G]. If using slice-based rendering, shift slices by $1/2$ to account for the BCC offset [S3, unofficial].
4.  **Interpolation:** Apply a high-quality interpolation filter for resampling or gradient estimation. The -4EF filter designed by Möller et al. is recommended for high-quality interpolation [S1, unofficial].
5.  **Compositing:** Accumulate contributions using alpha blending in back-to-front or front-to-back order to handle transparency [G].

**Parameters:**
*   **Kernel:** Typically a Gaussian or spherical filter [G].
*   **Interpolation Filter:** -4EF filter [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pre-classification Artifacts:** Differences between BCC and Cartesian images arise because different values representing two different grid positions are classified, leading to non-identical pictures [S1, unofficial].
*   **Visual Quality:** BCC grid splatting may result in a slightly blurred image compared to Cartesian grid splatting, which can exhibit strong artifacts, especially in diagonal directions [S1, unofficial].
*   **Degenerate Input:** The method assumes spherically bandlimited signals for lossless compression [S3, unofficial].

## Subtopics

### [BCC Grid Sampling](13572-bcc-grid-sampling.md)
BCC Grid Sampling is a 3D sampling method that stores volume data on a Body-Centered Cartesian (BCC) lattice, reducing the number of required sample points to 71% of a standard Cubic Cartesian (CC) grid while maintaining lossless compression for spherically bandlimited signals. It differs from its sibling [FCC/BCC Subsampling via Voronoi Filtering](20504-fcc-bcc-subsampling-via-voronoi-filtering.md) by providing a regular, matrix-definable lattice structure optimized for point-based rendering with spherical filters.

### [FCC/BCC Subsampling via Voronoi Filtering](20504-fcc-bcc-subsampling-via-voronoi-filtering.md)
This method provides a three-dimensional multi-resolution scheme that represents volumetric data at resolutions that are powers of two (1/2, 1/4, and 1/8 of the original), resolving the rigidity of separable Cartesian multi-resolution schemes that only allow resolution changes by a factor of eight. It achieves this by subsampling a Cartesian volume onto Face-Centered Cubic (FCC) and Body-Centered Cubic (BCC) lattices using discrete filters designed to match the Nyquist regions of the target lattices. Unlike standard Cartesian downsampling, which loses information or requires larger kernels, this approach leverages the geometric properties of FCC and BCC lattices to maintain accurate representation while reducing sample counts by half and quarter, respectively.

### Grid Comparison: CC vs BCC
Rendering on a BCC grid provides tighter packing of a discrete signal's circularly-bounded frequency spectrum compared to Cartesian grids [S2, book]. Visual quality comparisons show that BCC grid splatting results in a blurred image, whereas Cartesian grid splatting exhibits strong artifacts, especially in diagonal directions [S1, unofficial]. Renderings are almost identical in content, but BCC rendering takes approximately 70% of the time of CC rendering [S2, book].

### BCC Grid Compression
Evaluation of compression ratios for resampled BCC grid data compared to original data and gzip-compressed versions shows that BCC grids generally lead to better compression for practical data sets [S1, unofficial]. Compression ratios (percentage of original size) are: uncbrain 47.8% to 31.0%, nerve 44.3% to 28.8%, ultrasound 69.1% to 49.9%, tetrahedron 7.6% to 15.6%, and Marschner-Lobb 35.7% to 54.5% [S1, unofficial]. However, compression of synthetic data sets (tetrahedron, Marschner-Lobb) shows surprising results where BCC compression is worse than original, requiring further investigation [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
BCC grids require approximately 30% less samples than Cartesian grids [S1, unofficial]. Specifically, the BCC grid reduces required point samples to 70.3% of a cubic grid [S3, unofficial]. For 4D data, a BCC grid requires only 50% of the equivalent 4D cubic grid samples [S3, unofficial].

**Measured Performance:**
Performance timings on various datasets show significant speedups:
*   **uncbrain:** Rectilinear 1.51s, BCC 0.8s, Speedup 47% [S1, unofficial].
*   **hipip:** Rectilinear 0.103s, BCC 0.059s, Speedup 43% [S1, unofficial].
*   **lobster:** Rectilinear 0.056s, BCC 0.043s, Speedup 23% [S1, unofficial].
*   **Foot dataset:** BCC rendering took 70% of the time of CC rendering [S2, book].
*   **Turbulent Jet 4D:** BCC rendered in 1.01s (71% of CC time) with 138 time steps vs 99 for CC [S3, unofficial].

**Scaling and Strengths:**
Speedups for some datasets were bigger than expected, potentially caused by decreased memory caching requirements [S1, unofficial]. The method is particularly effective for spherically bandlimited signals where lossless compression is desired [S3, unofficial].

**Limitations:**
The method may produce slightly blurred images compared to Cartesian grids [S1, unofficial]. Synthetic data compression can be worse than original data [S1, unofficial].

## Background
BCC Grid Rendering was introduced by Thomas Theußl in 2001 as part of research into optimal regular volume sampling [S1, unofficial]. It builds on the theoretical foundation that BCC lattices provide the tightest packing of a discrete signal's frequency spectrum [S2, book]. The method was further analyzed in the context of volumetric points and alternative grids [S3, unofficial]. It is used in volume visualization to improve rendering performance and compression efficiency [S1, unofficial][S2, book].

## Sources
[S1] Results, https://www.cg.tuwien.ac.at/research/vis/VolVis/BccGrids/ORVS/html/node5.htm, fetched 2026-10-28 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S3] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
