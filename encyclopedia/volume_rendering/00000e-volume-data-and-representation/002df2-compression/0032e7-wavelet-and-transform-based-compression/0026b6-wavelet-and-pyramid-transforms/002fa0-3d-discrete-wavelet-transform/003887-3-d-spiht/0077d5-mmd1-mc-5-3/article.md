# MMD1_MC_5/3

Also called: MMD and MC_5/3 with 3D SPIHT, MMD1_MC_5/3 compression

## Overview
MMD1_MC_5/3 is a lossless volumetric compression technique for 3D medical images that combines asymmetric spatial decorrelation with motion-compensated inter-slice filtering [S1]. It differs from its sibling [MMD2_MC_5/3](23833-mmd2-mc-5-3.md) by applying 1D Multiplicative Multiresolution Decomposition (MMD) in the $x$-direction and 1D integer wavelet transform 5/3 in the $y$-direction, whereas MMD2_MC_5/3 uses 2D MMD in both spatial directions [S1]. It differs from [MMD1_3D-SPIHT](23818-mmd1-mc-5-3.md) by applying the MC_5/3 filter in the inter-slice ($z$) direction, while MMD1_3D-SPIHT uses a standard 1D integer wavelet transform 5/3 in that direction [S1].

## How it works
**Inputs and Outputs:**
- Input: A 3D medical image $X$ with dimensions $[x, y, z]$ [S1].
- Output: A compressed bit stream containing sub-band coefficients, motion vectors, and etiquettes [S1].

**Data Structures:**
- The volume is partitioned into Groups of Slices (GOS), each containing $M$ consecutive slices in the $z$-direction [S1].
- Spatial decomposition is performed for $L$ levels [S1].
- Sub-bands are generated at each level for spatial and inter-slice directions [S1].

**Parameters:**
- $M$: Number of consecutive slices in a GOS. Typical values are 8 or 16 [S1].
- $L$: Number of levels of spatial decomposition. Typical values are 2 or 3 [S1].

**Algorithm Steps:**
1. **Initialization:** Determine the size of the input image $X$ as $[x, y, z]$ [S1].
2. **Grouping:** Divide the volume into GOS. Let $z1$ be the index of the first slice of a GOS and $z2 = z1 + M - 1$ be the index of the last slice [S1].
3. **Spatial Decomposition:** For each GOS, perform $L$ levels of spatial decomposition [S1]. For each level, iterate $z$ from $z1$ to $z2 + 1$ [S1]. Apply 1D MMD in the $x$-direction to the current slice [S1]. Apply 1D integer wavelet transform 5/3 in the $y$-direction to the result [S1]. Update dimensions: $x \leftarrow \lfloor x/2 \rfloor$, $y \leftarrow \lfloor y/2 \rfloor$ [S1].
4. **Inter-slice Filtering:** For each level from 1 to $L$, apply the MC_5/3 filter in the $z$-direction to the sub-bands of the GOS [S1]. The MC_5/3 filter divides each inter-slice block into sub-blocks and applies either truncated 5/3 lifting prediction or motion compensation via full-search block matching with variable window sizes that increase with decomposition level [S1].
5. **Coding:** Encode the resulting sub-bands using 3D SPIHT and an arithmetic coder [S1]. Encode motion vectors and etiquettes using an arithmetic coder [S1].
6. **Iteration:** Repeat steps 2–5 for all GOS until the entire volume is coded [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mmd1_mc_5_3_compress(X, M, L):
    """
    Compress 3D medical image X using MMD1_MC_5/3.
    
    Args:
        X: 3D list of lists of lists (x, y, z)
        M: Number of slices per Group of Slices (GOS)
        L: Number of spatial decomposition levels
        
    Returns:
        compressed_stream: List of encoded bit segments
    """
    x_dim = len(X)
    y_dim = len(X[0])
    z_dim = len(X[0][0])
    compressed_stream = []
    z1 = 0
    
    while z1 < z_dim:
        z2 = z1 + M - 1
        if z2 >= z_dim:
            z2 = z_dim - 1
        current_x, current_y = x_dim, y_dim
        # Store decomposed sub-bands for each level and slice index
        level_sub_bands = [[None] * (z2 + 2) for _ in range(L)]
        
        # Step 3: Spatial Decomposition
        for level in range(L):
            for z in range(z1, z2 + 2):
                if z >= z_dim:
                    # Boundary extension for out-of-bounds slices [G]
                    slice_data = [[0] * current_y for _ in range(current_x)]
                else:
                    slice_data = [row[:] for row in X[:, :, z]]
                # 1D MMD in x-direction [G]
                slice_data = _apply_1d_mmd_x(slice_data)
                # 1D integer wavelet transform 5/3 in y-direction [G]
                slice_data = _apply_1d_iwt_53_y(slice_data)
                level_sub_bands[level][z] = slice_data
            current_x = current_x // 2
            current_y = current_y // 2
            
        # Step 4 & 5: Inter-slice Filtering and Coding
        for level in range(L):
            valid_slices = [level_sub_bands[level][z] for z in range(z1, z2 + 2) if z < z_dim]
            filtered_bands, motion_vectors, etiquettes = [], [], []
            for i in range(1, len(valid_slices)):
                prev = valid_slices[i-1]
                curr = valid_slices[i]
                # MC_5/3 filter in z-direction [S1]
                mv = _block_match_full_search(prev, curr)
                etiquettes.append(1 if mv is not None else 0)
                motion_vectors.append(mv)
                if mv is not None:
                    pred = _apply_motion_compensation(prev, mv)
                    filtered_bands.append(_subtract_2d(curr, pred))
                else:
                    # Truncated 5/3 lifting prediction [S1]
                    pred = _truncated_53_lift(prev)
                    filtered_bands.append(_subtract_2d(curr, pred))
            # Code sub-bands with 3D SPIHT and arithmetic coder [S1]
            compressed_stream.append(_encode_spiht(filtered_bands))
            # Code motion vectors and etiquettes with arithmetic coder [S1]
            compressed_stream.append(_encode_arithmetic(motion_vectors))
            compressed_stream.append(_encode_arithmetic(etiquettes))
            
        z1 = z2 + 1
        
    return compressed_stream

def _apply_1d_mmd_x(data):
    """Apply 1D Multiplicative Multiresolution Decomposition in x-direction [G]."""
    even = [row[::2] for row in data]
    odd = [row[1::2] for row in data]
    detail = [[odd[r][c] / (even[r][c] + 1e-9) - 1.0 for c in range(len(odd[0]))] for r in range(len(odd))]
    approx = even
    return approx, detail

def _apply_1d_iwt_53_y(data):
    """Apply 1D Integer Wavelet Transform 5/3 in y-direction [G]."""
    approx, detail = data
    even = approx
    odd = detail
    pred = [[(even[r][c] + even[r+1][c]) // 4 for c in range(len(even[0]))] for r in range(len(even)-1)]
    detail_new = [[odd[r][c] - pred[r][c] for c in range(len(odd[0]))] for r in range(len(odd))]
    update = [[(detail_new[r][c] + detail_new[r+1][c] + 2) // 4 for c in range(len(detail_new[0]))] for r in range(len(detail_new)-1)]
    approx_new = [[even[r][c] + update[r][c] for c in range(len(even[0]))] for r in range(len(even))]
    return approx_new, detail_new

def _apply_mc_53_filter(sub_bands):
    """Apply MC_5/3 filter in z-direction using motion compensation or truncated lifting [S1]."""
    motion_vectors = []
    etiquettes = []
    filtered = []
    for i in range(1, len(sub_bands)):
        prev = sub_bands[i-1]
        curr = sub_bands[i]
        mv = _block_match_full_search(prev, curr)
        etiquettes.append(1 if mv is not None else 0)
        motion_vectors.append(mv)
        if mv is not None:
            pred = _apply_motion_compensation(prev, mv)
            filtered.append(_subtract_2d(curr, pred))
        else:
            pred = _truncated_53_lift(prev)
            filtered.append(_subtract_2d(curr, pred))
    return filtered, motion_vectors, etiquettes

def _block_match_full_search(ref, curr):
    """Full search block matching with variable window size [G]."""
    # Returns displacement vector (dx, dy) or None if no match found
    return None

def _apply_motion_compensation(ref, mv):
    """Apply motion vector to reference frame [G]."""
    dx, dy = mv
    return [[ref[r+dy][c+dx] for c in range(len(ref[0]))] for r in range(len(ref))]

def _truncated_53_lift(data):
    """Truncated 5/3 lifting prediction step [G]."""
    return [[(data[r][c] + data[r+1][c]) // 4 for c in range(len(data[0]))] for r in range(len(data)-1)]

def _subtract_2d(a, b):
    """Element-wise subtraction of 2D arrays [G]."""
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]

def _encode_spiht(data):
    """Encode sub-bands using 3D SPIHT algorithm [G]."""
    # Standard SPIHT initialization, sorting, and refinement passes [G]
    return []

def _encode_arithmetic(data):
    """Encode data using arithmetic coding [G]."""
    # Standard arithmetic coding interval update [G]
    return []
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The spatial decomposition and inter-slice filtering must handle the boundaries of the volume and the GOS. The source specifies iterating to $z2 + 1$ because it represents the first slice of the next GOS, which is required for the MC_5/3 filter [S1]. If $z2$ is the last slice of the volume, the next slice is undefined; padding or boundary extension is required [G].
- **Precision:** The use of integer wavelet transform 5/3 ensures lossless compression by avoiding floating-point rounding errors through floor division and rounding [G].

## Subtopics

### [MMD2_MC_5/3](23833-mmd2-mc-5-3.md)
MMD2_MC_5/3 is a lossless volumetric compression technique that applies a 2D Multiplicative Multiresolution Decomposition (MMD) for spatial decomposition within each slice, followed by an MC_5/3 filter in the inter-slice direction, and finally encodes the resulting sub-bands using 3D SPIHT. It differs from its sibling [MMD1_MC_5/3](23818-mmd1-mc-5-3.md) by using 2D MMD in both $x$ and $y$ directions for spatial decorrelation, whereas MMD1_MC_5/3 uses 1D MMD in $x$ and 1D integer wavelet transform in $y$.

### MMD1_3D-SPIHT
MMD1_3D-SPIHT is a compression technique applying 1D MMD in the $x$ direction, 1D integer wavelet transform in the $y$ direction, and 1D integer wavelet transform 5/3 in the inter-slice direction, coded with 3D SPIHT [S1]. It differs from [MMD1_MC_5/3](23818-mmd1-mc-5-3.md) by using 1D integer wavelet transform 5/3 in the $z$-direction, whereas MMD1_MC_5/3 uses the MC_5/3 filter in the $z$-direction [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1]
- **Memory Complexity:** Not given in the sources. [S1]
- **Measured Performance:** The technique is evaluated on 3D medical images (CT and MR) with 8-bit pixel values [S1]. It provides lossless compression improvement compared to classic approaches such as 3D SPIHT and JP3D [S1].
- **Strengths:** Exploits redundancies in all dimensions (spatial and inter-slice) [S1]. The use of MMD and MC_5/3 allows for lossless compression with better performance than standard 3D integer wavelet transforms [S1].
- **When to use:** Suitable for lossless compression of 3D medical images where inter-slice and spatial redundancies are exploited [S1].

## Background
The technique was proposed in the context of volumetric medical image compression, aiming to exploit redundancies in all dimensions (spatial and inter-slice) [S1]. It is part of a family of techniques based on the Multiplicative Multiresolution Decomposition (MMD) and wavelet transforms [S1]. The work compares these techniques against standard 3D SPIHT and JP3D, showing improvements in lossless compression [S1].

## Sources
[S1] Multiplicative Multiresolution Decomposition for Lossless Volumetric Medical Images Compression, https://doi.org/10.3311/ppee.20256, fetched 2026-10-30
