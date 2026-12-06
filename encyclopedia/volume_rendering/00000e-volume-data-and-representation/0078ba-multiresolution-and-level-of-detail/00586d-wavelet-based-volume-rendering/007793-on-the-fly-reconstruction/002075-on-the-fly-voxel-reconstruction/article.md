# On-the-fly Voxel Reconstruction
Also called: Direct Reconstruction on-the-fly, Point-wise reconstruction

## Overview
On-the-fly Voxel Reconstruction is a method for rendering volume data by computing voxel values directly from wavelet coefficients during the rendering process, rather than storing a pre-computed voxel grid in memory [S1, unofficial]. It solves the memory bottleneck of storing large high-resolution volumes by reconstructing only the specific voxels required for the current view ray [S1, unofficial]. It sets itself apart from sibling methods like [Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection](3394-point-wise-inverse-discrete-wavelet-transform-pw-idwt-via-ge.md) by explicitly iterating through decomposition levels $k$ to $0$ to gather the necessary 8 coefficients per level, whereas PW-IDWT focuses on the projection-based calculation of the final value without necessarily detailing the hierarchical coefficient gathering in the same iterative sub-cube manner [S1, unofficial].

## How it works
**Inputs:**
*   Wavelet decomposition tree up to level $k$ [S1, unofficial].
*   Target voxel coordinates $(x_0, y_0, z_0)$ in the original volume space (level 0) [S1, unofficial].

**Outputs:**
*   Scalar value $V(x_0, y_0, z_0)$ [S1, unofficial].

**Data Structures:**
*   The wavelet coefficients are stored in sub-bands at each level $l$ [S1, unofficial]. For a 3D decomposition, each level $l$ contains 8 sub-bands: $f_{LLL}, f_{LLH}, f_{LHL}, f_{LHH}, f_{HLL}, f_{HLH}, f_{HHL}, f_{HHH}$ [S1, unofficial].
*   Each sub-band is a 3D array. Let $W_l$ denote the sub-band array at level $l$ containing the approximation coefficients (initially $f_{LLL}$ at level $k$) [S1, unofficial].

**Parameters:**
*   $k$: The maximum decomposition level [S1, unofficial].
*   $2^k$: The scaling factor relating the coarsest grid to the finest grid [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize Level $k$:** Map the target voxel indices $(x_0, y_0, z_0)$ to the indices $(x_k, y_k, z_k)$ in the coarsest level $k$ grid by integer division: $x_k = \lfloor x_0 / 2^k \rfloor$, $y_k = \lfloor y_0 / 2^k \rfloor$, $z_k = \lfloor z_0 / 2^k \rfloor$ [S1, unofficial]. The target voxel lies within the sub-cube defined by these indices in the $f_{LLL}$ sub-band of level $k$ [S1, unofficial].
2.  **Iterative Reconstruction (Level $l$ from $k$ down to 1):** For the current level $l$, identify the 8 coefficients required for the inverse transform by fetching values from all 8 sub-bands at indices offset from $(x_l, y_l, z_l)$ by half the spatial extent of the current block [S1, unofficial]. The offset stride is $S_l = 2^{l-1}$ [G]. The fetch coordinates are $(x_l + i \cdot S_l, y_l + j \cdot S_l, z_l + m \cdot S_l)$ for $i, j, m \in \{0, 1\}$ [S1, unofficial].
3.  **Apply Inverse Transform:** Apply the 3D Inverse Discrete Wavelet Transform (IDWT) to these 8 coefficients to produce the values for the sub-cube at level $l-1$ [S1, unofficial]. The result is a sub-cube with dimensions doubled in each axis [S1, unofficial]. The reconstructed sub-cube occupies the $f_{LLL}$ region of $W_{l-1}$ [S1, unofficial].
4.  **Repeat:** Repeat steps 2 and 3 until level $0$ is reached [S1, unofficial]. The resultant sub-volume is of size $2^k \times 2^k \times 2^k$ containing the desired voxel $(x_0, y_0, z_0)$ [S1, unofficial]. For point-wise rendering, only the value at $(x_0, y_0, z_0)$ within this final sub-volume is extracted [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_voxel_on_the_fly(wavelet_coeffs, x0, y0, z0, k):
    """
    Reconstructs a single voxel value from wavelet coefficients.
    wavelet_coeffs: Nested structure wavelet_coeffs[level][sub_band][x][y][z].
    x0, y0, z0: Target voxel coordinates in the finest grid (level 0).
    k: Maximum decomposition level.
    """
    # Step 1: Map to level k
    x, y, z = x0 // (2**k), y0 // (2**k), z0 // (2**k)
    
    # Steps 2 & 3: Iterative reconstruction from level k down to 1
    for l in range(k, 0, -1):
        stride = 2**(l - 1)
        coefficients = []
        
        # Fetch 8 coefficients from all sub-bands
        for i in range(2):
            for j in range(2):
                for m in range(2):
                    sb_idx = 4*i + 2*j + m
                    sub_band_name = ['fLLL', 'fLLH', 'fLHL', 'fLHH', 
                                     'fHLL', 'fHLH', 'fHHL', 'fHHH'][sb_idx]
                    fx = x + i * stride
                    fy = y + j * stride
                    fz = z + m * stride
                    coefficients.append(wavelet_coeffs[l][sub_band_name][fx][fy][fz])
        
        # Apply IDWT to reconstruct the 2x2x2 sub-cube for level l-1
        # Note: The exact IDWT formula depends on the wavelet basis [G].
        reconstructed_block = idwt_3d(coefficients)
        
        # The base indices (x, y, z) remain fixed as the LLL anchor for the next level
        # The block grows in resolution, but we track the same spatial anchor.
        
    # Step 4: Extract the target voxel from the final 2^k x 2^k x 2^k sub-volume
    target_x = x0 % (2**k)
    target_y = y0 % (2**k)
    target_z = z0 % (2**k)
    return reconstructed_block[target_x][target_y][target_z]

def idwt_3d(coeffs):
    """
    Applies the 3D Inverse Discrete Wavelet Transform to 8 coefficients.
    Returns a 2x2x2 array of reconstructed values.
    The exact weighting depends on the chosen wavelet basis (e.g., Haar, Daubechies) [G].
    """
    # Placeholder for basis-specific IDWT logic. 
    # For Haar wavelets, this computes averages and differences of the 8 inputs.
    # The source does not specify the exact filter coefficients [S1, unofficial].
    pass
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** When $x_k, y_k, z_k$ or the offset coordinates exceed the bounds of the wavelet coefficient arrays [G]. Clamping or mirroring is required.
*   **Precision:** Accumulating errors from multiple IDWT steps can degrade reconstruction quality [G].
*   **Empty Voxels:** The source mentions an "adaptive reconstruction strategy" to avoid tracing empty voxels [S1, unofficial].

## Subtopics

### [GPU-based 3D Wavelet Reconstruction](24163-gpu-based-3d-wavelet-reconstruction.md)
A method to reconstruct volume data from compressed wavelet coefficients directly on the GPU using fragment shaders, avoiding CPU reconstruction. It uses Haar wavelets and Vector Quantization (VQ) decoding. It sets itself apart by decomposing the 3D reconstruction into two distinct stages: a 2D reconstruction in the X and Y directions, followed by a 1D reconstruction in the Z direction, utilizing specific "Nested Tileboard" texture layouts to manage intermediate data and parent coefficient access. It is chosen when hardware acceleration and memory bandwidth efficiency on the GPU are prioritized over CPU-side flexibility.

## Operating characteristics
*   **Time Complexity:** $O(k)$ per voxel, where $k$ is the decomposition depth, as it requires a constant number of IDWT operations (one per level) [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel reconstruction, as only the current 8 coefficients are held in registers/cache [G]. The total memory is dominated by the wavelet coefficient storage [S1, unofficial].
*   **Performance:** Highly dependent on cache performance for fetching the 8 coefficients at each level [G]. Spatial locality of wavelet coefficients is often poor, leading to cache misses [G].
*   **Strengths:** Eliminates the need to store the full volume in memory [S1, unofficial]. Allows for adaptive resolution by only reconstructing necessary voxels [S1, unofficial].
*   **Limitations:** High computational overhead per voxel compared to direct lookup [G]. Latency-sensitive due to memory fetches [G].
*   **When to use:** Large volumes that do not fit in memory, or volumes that change frequently [G].
*   **When not to use:** Small volumes where direct lookup is faster, or scenes requiring very high frame rates where the IDWT overhead is prohibitive [G].

## Background
Originated in the context of multiresolution volume rendering, specifically leveraging the hierarchical nature of wavelet decompositions [S1, unofficial]. The method allows for "Direct Rendering" where the voxel values are generated on demand [S1, unofficial]. The specific algorithm described is from early work on direct rendering of multiresolution decomposed data, adapting Levoy's volume rendering algorithm [S1, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
