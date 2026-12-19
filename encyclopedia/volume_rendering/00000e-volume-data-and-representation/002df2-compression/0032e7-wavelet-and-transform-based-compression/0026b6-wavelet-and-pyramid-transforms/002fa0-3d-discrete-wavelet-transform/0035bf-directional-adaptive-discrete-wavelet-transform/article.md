# Directional Adaptive Discrete Wavelet Transform

Also called: DA-DWT

## Overview
The Directional Adaptive Discrete Wavelet Transform (DA-DWT) is a compression technique that performs an exhaustive search over a predefined set of direction vectors to maximize energy compaction into low-pass sub-bands, guaranteeing optimal results in the Mean Squared Error (MSE) sense [S1]. Unlike the parent [3D Discrete Wavelet Transform](6083-3d-discrete-wavelet-transform.md), which applies fixed axis-aligned transforms, DA-DWT adapts the wavelet basis to local directional features in volumetric data [S1]. It differs from siblings like [Optimized 3D Wavelet Transform](16208-optimized-3d-wavelet-transform.md) by explicitly searching for the single best direction per block or slice to minimize reconstruction error, rather than using heuristic or fixed directional filters [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset (e.g., CT or MRI voxels) [S1].
*   **Output:** Wavelet coefficients organized into sub-bands, along with side-information encoding the selected direction vectors for each partition [S1].

**Data Structures:**
*   **Direction Vectors:** A predefined set of 3D vectors $\vec{d} = (d_x, d_y, d_z)$ representing candidate directions for the 1D-DWT [S1].
*   **Wavelet Kernels:** Standard lifting scheme parameters for reversible (Haar, 5×3) or irreversible (9×7, (6,6)) filters [S1].

**Parameters:**
*   **Direction Set:** In the XY-plane, vectors approximate angle steps of $22.5^\circ$ [S1]. For directions involving the Z-dimension, angle steps of $45^\circ$ are used [S1]. Experiments used a set of 9 directions along all three dimensions [S1].
*   **Interpolation Mode (Lanczos):** Direction vectors are normalized such that the leading dimension coordinate becomes exactly 1 (i.e., $x=1$ for Horizontal, $y=1$ for Vertical, $z=1$ for Axial) [S1].

**Steps:**
1.  Apply the directional 1D-DWT to each slice or block according to the chosen DA-DWT mode [S1].
2.  For each partition, perform an exhaustive search over the predefined set of direction vectors [S1].
3.  For each candidate direction $\vec{d}$, apply the directional 1D-DWT and calculate the energy compaction into the low-pass sub-bands: $E_{LP} = \sum c_{LP}^2$ [S1].
4.  Select the direction $\vec{d}_{opt}$ that maximizes $E_{LP}$ [S1]. This guarantees optimality in the MSE sense [S1].
5.  Apply the directional 1D-DWT using $\vec{d}_{opt}$ to the partition data [S1].
6.  Encode the index of the selected direction vector $\vec{d}_{opt}$ as side-information [S1].
7.  Apply optional Lanczos interpolation during the direction search and the DA-DWT blocks if using the interpolated mode [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def directional_adaptive_dwt(volume, direction_vectors, kernel_params):
    """
    Performs Directional Adaptive DWT on a volume.
    
    Args:
        volume: 3D list of lists of lists of voxel values.
        direction_vectors: List of 3-tuples (dx, dy, dz) to search.
        kernel_params: Dict with lifting coefficients (P, U, G, H) [S1].
        
    Returns:
        coefficients: List of (low_pass, high_pass) tuples per partition.
        selected_directions: List of selected direction vectors per partition.
    """
    coefficients = []
    selected_directions = []
    
    # Process volume slice-by-slice as per slice-based DA-DWT mode [S1]
    for z in range(len(volume)):
        slice_data = volume[z]
        best_direction = None
        max_lp_energy = -1.0
        
        # Exhaustive search over predefined direction vectors [S1]
        for d in direction_vectors:
            projected = project_along_direction(slice_data, d)
            lp, _ = apply_1d_dwt_lifting(projected, kernel_params)
            lp_energy = sum(x**2 for x in lp)
            
            # Select direction maximizing energy compaction [S1]
            if lp_energy > max_lp_energy:
                max_lp_energy = lp_energy
                best_direction = d
        
        # Apply final transform with optimal direction [S1]
        projected_opt = project_along_direction(slice_data, best_direction)
        lp_opt, hp_opt = apply_1d_dwt_lifting(projected_opt, kernel_params)
        
        coefficients.append((lp_opt, hp_opt))
        selected_directions.append(best_direction)
        
    return coefficients, selected_directions

def project_along_direction(data, direction):
    """
    Projects 2D slice onto a 1D line along direction using Lanczos interpolation [G].
    direction is normalized; returns 1D list of interpolated samples.
    """
    # Standard Lanczos resampling algorithm [G]
    samples = []
    # Implementation details for Lanczos interpolation [G]
    return samples

def apply_1d_dwt_lifting(data, kernel_params):
    """
    Applies 1D DWT via lifting scheme [G].
    Uses prediction (P) and update (U) steps with kernel coefficients [S1].
    """
    even = data[0::2].copy()
    odd = data[1::2].copy()
    
    # Prediction step: odd[i] -= sum(P_k * even[i+k])
    for i in range(len(odd)):
        pred = sum(kernel_params['P'][k] * even[i + k] for k in range(len(kernel_params['P'])))
        odd[i] -= pred
        
    # Update step: even[i] += sum(U_k * odd[i+k])
    for i in range(len(even)):
        upd = sum(kernel_params['U'][k] * odd[i + k] for k in range(len(kernel_params['U'])))
        even[i] += upd
        
    return even, odd
```

**Edge Cases and Pitfalls:**
*   **Interpolation:** Optional interpolation for DA-DWT occurs in the direction search and the DA-DWT blocks [S1].
*   **Computational Cost:** The exhaustive search increases time complexity linearly with the number of direction vectors [S1].

## Subtopics

### [Segmentation-Driven Directionally Adaptive DWT](7556-segmentation-driven-directionally-adaptive-dwt.md)
Applies 2D segmentation-driven directional DWT to volumetric datasets by processing slices independently. Uses irregular, gradient-based segments to align the transform with local directional features.

### [Block-based DA-DWT](7586-block-based-da-dwt.md)
Partitions volumetric data into fixed-size blocks to enable directional adaptivity. Minimizes the L1-norm of high-pass coefficients to select optimal wavelet directions for local regions.

### [Non-interpolated Directional DWT](7756-non-interpolated-directional-dwt.md)
Performs wavelet decomposition using integer direction vectors for prediction and update operations. Guarantees exact grid alignment, simplifying implementation at the cost of reduced directional flexibility.

## Operating characteristics
*   **Time Complexity:** The time complexity increase relative to conventional DWT is linearly dependent on the number of employed direction vectors per applied directional 1D-DWT [S1]. For 9 directions along all three dimensions, the factor is 18 per decomposed sub-band for slice-based DA-DWT, and 9 for axial DA-DWT [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees optimal results in the MSE sense by maximizing energy compaction into low-pass sub-bands [S1].
*   **Limitations:** High computational cost due to exhaustive search [S1].
*   **When to Use:** When optimal MSE performance is critical and computational resources allow for exhaustive search [S1].

## Background
The Directional Adaptive Discrete Wavelet Transform (DA-DWT) was introduced as part of a wavelet-based volumetric medical image compression framework [S1]. It builds on the standard JP3D encoder by adding an intra-band prediction step to de-correlate wavelet coefficients before encoding with EBCOT [S1]. The implementation uses reversible Haar and 5×3 kernels and irreversible 9×7 and (6,6) kernels [S1]. The framework handles coding side-information and multiplexes all data into the final code-stream [S1].

## Sources
[S1] Wavelet based volumetric medical image compression, https://doi.org/10.1016/j.image.2014.12.007, fetched 2026-10-26
