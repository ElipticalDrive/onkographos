# Wavelet-based Multiresolution Isosurfaces

Also called: Seamless Multiresolution Isosurfaces Using Wavelets

## Overview
This method generates seamless, multiple-resolution isosurfaces from volumetric data by combining isosurface extraction algorithms with wavelet theory [S1, unofficial]. It solves the problem of visualizing massive datasets in real-time by allowing a user to view a region of interest in high resolution while the rest of the dataset is displayed at a lower resolution [S1, unofficial]. It sets itself apart from naive subsampling or simple decimation by ensuring the resulting mesh is virtually free of cracks and overlaps at the boundaries between resolution levels [S1, unofficial].

## How it works
The method operates on a structured 3D grid. It produces a triangle mesh by modifying the scalar field values at the boundary between high and low resolution regions before applying the standard Marching Cubes algorithm.

### Inputs and Outputs
*   **Input:** A 3D scalar field defined on a structured grid. A user-specified low-resolution level and a high-resolution region of interest.
*   **Output:** A modified scalar field (or the isosurface mesh directly) that is continuous across resolution boundaries.

### Data Structures
*   **Scalar Field:** A 3D array of floating-point values.
*   **Wavelet Coefficients:** Stored alongside the coarse approximation. The method uses the lifting scheme, allowing for in-place computation [S1, unofficial].
*   **Boundary Definition:** Defined by a high-resolution region bounded by $l_i$ and $h_i$ in each dimension $i$, and a cushion width $CW$.

### Parameters
*   **Wavelet Basis:** Linear biorthogonal wavelet basis functions are used. They have one vanishing moment, representing piecewise linear functions exactly, which matches the assumption of the marching cubes algorithm [S1, unofficial]. Higher-order bases have wider support and higher computational cost [S1, unofficial].
*   **Cushion Width ($CW$):** Half the width of a low-resolution voxel. For example, if the low-resolution voxel width is 2, $CW$ is 1 [S1, unofficial].

### Algorithm Steps

1.  **Forward Wavelet Transform (Decomposition):**
    Perform iterations of the forward wavelet transform using the lifting scheme with linear biorthogonal wavelet basis functions to decompose the signal at resolution $2^j$ into a signal at resolution $2^{j-1}$ and wavelet coefficients [S1, unofficial].
    
    *Optimization:* Instead of transforming the entire dataset to the lowest level, transform the entire data set to the user-specified low resolution. Then, apply the reverse wavelet transform only to the high-resolution region (which includes the cushion) [S1, unofficial]. This reduces computational cost and storage [S1, unofficial].

2.  **Modify Wavelet Coefficients for Continuity:**
    Set wavelet coefficient $W$ to 0 if its position $W_i$ in the $i$-th dimension satisfies $W_i \le l_i + CW$ OR $W_i \ge h_i - CW$, where $l_i$ and $h_i$ define the high-resolution region boundary [S1, unofficial]. This nullifies all wavelet coefficients inside the low-resolution region and inside a cushion at the boundary of the high-resolution region [S1, unofficial]. Setting these coefficients to zero ensures that data values in the low-resolution region do not change during the reverse transform, and all other data values in this region are forced to be linearly interpolated from their neighbors, ensuring function continuity [S1, unofficial].

3.  **Reverse Wavelet Transform (Reconstruction):**
    Perform one iteration of the reverse wavelet transform to reconstruct the scalar field at the higher resolution [S1, unofficial].

4.  **Fix Cracks at Multiresolution Boundary:**
    Cracks may appear if a face of a low-resolution cube at the boundary has nonplanar vertices. The marching cubes approximation creates a fold along a diagonal. Setting surrounding wavelet coefficients to zero ensures edge intersections are linearly interpolated, but the center scalar value (average of vertices) may not lie on the fold, causing coincident isolines on edges but not inside the face [S1, unofficial].
    
    To fix this, modify the scalar value at the center of the face $F$ (denoted as $c$) based on the intersection pattern:
    
    *   **Adjacent Edge Intersection:** If the isosurface intersects adjacent edges (fold along diagonal $v_1-v_3$), set $c$ to the average of the vertices on the fold diagonal:
        $$c = \frac{v_1 + v_3}{2}$$
        [S1, unofficial]
        
    *   **Opposite Edge Intersection:** If the isosurface intersects opposite edges (fold along diagonal $v_2-v_4$), adjust $c$ so the high-resolution isoline passes through the intersection point $p$ of the low-resolution isoline with the edge $m_1-m_2$ connecting midpoints of the other two edges [S1, unofficial].
        
        Let $iso$ be the isovalue. Let $v(m_1)$ and $v(m_2)$ be the scalar values at the midpoints $m_1$ and $m_2$. Calculate $e$, the scalar value at $p$:
        $$e = iso - \frac{v(m_1) + v(m_2)}{2}$$
        [S1, unofficial]
        
        Adjust $v(c)$ using the following logic:
        ```python
        # calculate e = scalar value at p
        e = iso - (v(m1) + v(m2)) / 2
        
        if e > 0.5:  # Corresponds to Figure 8(b) in source
            e = 2 * e - 1
            v(c) = iso - (iso - e) / 2
        else:        # Corresponds to Figure 8(c) in source
            e = 2 * e
            v(c) = iso - (iso - e) / 2 + v(m1)
        endif
        ```
        [S1, unofficial]

### Edge Cases and Pitfalls
*   **Boundary Extension:** Mallat's transform is designed for infinite signals, but volume data is finite. Symmetric or antisymmetric wavelet basis functions are required to allow for (anti)symmetric extensions of the function at the boundary [S1, unofficial].
*   **Orthogonality vs. Symmetry:** Compactly supported, (anti)symmetric, orthogonal wavelet basis functions of degree greater than zero cannot be constructed. Therefore, orthogonality is relaxed to allow the construction of smooth, symmetric, compactly supported biorthogonal wavelets [S1, unofficial]. The error introduced is within a small constant of the minimum possible error [S1, unofficial].
*   **Cracks:** If the center scalar value is not adjusted as described in Step 4, cracks will appear at the multiresolution boundary because the isolines will coincide along the edges but not inside the face [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm runs in linear time with respect to the number of samples of the original discrete signal [S1, unofficial].
*   **Data Retention:** After three levels of subsampling, only 0.195% of the data is retained [S1, unofficial].
*   **Accuracy:** Linear biorthogonal wavelets provide lower L1 and RMS error compared to naive subsampling (skipping samples) or Haar wavelets. Table 1 in the source shows L1 errors of 10.6413 for wavelet transform vs 13.0492 for skipping samples and 15.5254 for averaging [S1, unofficial].
*   **Strengths:** Real-time exploration of huge datasets; seamless visualization without cracks; efficient in-place computation using the lifting scheme [S1, unofficial].
*   **Limitations:** Requires careful handling of boundaries; in the worst case, hairline cracks may still appear, though they are considered insignificant [S1, unofficial].

## Background
The method was developed to address the challenge of visualizing massive datasets generated by simulations, such as those from the DOE’s ASCI program, which are too huge for real-time exploration [S1, unofficial]. It builds on the work of Schroeder et al. regarding decimation and adaptive marching cubes [S1, unofficial]. The use of biorthogonal wavelets is justified by the need for smooth, symmetric, compactly supported functions that can handle finite signals via (anti)symmetric extension [S1, unofficial].

## Sources
[S1] Seamless Multiresolution Isosurfaces Using Wavelets, https://digital.library.unt.edu/ark:/67531/metadc702274/, fetched 2026-10-26 (unofficial)
