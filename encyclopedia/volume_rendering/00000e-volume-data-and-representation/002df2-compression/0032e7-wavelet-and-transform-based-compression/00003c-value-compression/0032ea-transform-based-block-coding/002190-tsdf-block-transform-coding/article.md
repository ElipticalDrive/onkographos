# TSDF Block Transform Coding

Also called: 3D DCT coding, Intra-frame coding, Intra-frame compression

## Overview
TSDF Block Transform Coding is a lossy compression method for Truncated Signed Distance Field (TSDF) volumes, designed for real-time streaming of implicit surfaces [S1]. It partitions the volume into fixed-size blocks, applies a 3D Discrete Cosine Transform (DCT) to concentrate energy in low frequencies, and entropy codes the retained coefficients [S1]. It differs from its siblings by using a fixed, data-independent 3D DCT rather than learned transforms (like KLT) or wavelets, avoiding the overhead of transmitting transform parameters and enabling cross-scene compatibility [S1].

## How it works
**Inputs:** A sparse TSDF volume represented as a set of active voxel blocks. Each block contains $8 \times 8 \times 8$ voxels [S1].
**Outputs:** A bitstream of entropy-coded coefficients [S1].

**Data Structures:**
*   **Active Block List:** A collection of blocks where at least one voxel lies within the truncation band of the observed surface [S1].
*   **Coefficient Stream:** For each retained DCT index $k \in [0, N-1]$, a stream of quantized integers from all active blocks [S1].

**Parameters:**
*   Block size: $8 \times 8 \times 8$ voxels [S1].
*   $N$: Number of retained DCT coefficients. Typical range $N \in [27, 64]$ [S1].
*   $\Delta_{AC}$: Tunable quantization step for AC coefficients [S1].
*   $\Delta_{DC}$: Fixed quantization step for the DC term. Value: $0.001$ [S1].

**Steps:**
1.  **Identify Active Blocks:** Iterate through the voxel grid. A block is "active" if it contains any voxel with a valid TSDF value within the truncation band [S1].
2.  **Transform:** For each active block, apply the 3D DCT to map spatial voxel values to frequency coefficients [S1].
3.  **Select Coefficients:** Sort the DCT coefficients by increasing index sum (Manhattan distance from the DC component $(0,0,0)$). Retain the first $N$ coefficients and set all others to zero [S1].
4.  **Quantize:** Quantize the retained coefficients:
    *   DC term: Quantize using step $\Delta_{DC}$.
    *   AC terms: Quantize using step $\Delta_{AC}$ [S1].
5.  **Group by Index:** Instead of encoding each block as a vector, group the quantized coefficients by their DCT index across all active blocks. This produces $N$ separate streams, one for each index [S1].
6.  **Entropy Code:** Apply lossless range coding to each of the $N$ coefficient streams [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tsdf_block_transform_coding(active_blocks, N, delta_ac, delta_dc):
    """
    Compresses a set of active TSDF blocks using 3D DCT and range coding.
    
    Args:
        active_blocks: List of 8x8x8 numpy arrays containing TSDF values.
        N: Number of low-frequency DCT coefficients to retain.
        delta_ac: Quantization step for AC coefficients.
        delta_dc: Quantization step for DC coefficient.
        
    Returns:
        dict: Mapping from DCT index to encoded bitstream bytes.
    """
    # Precompute 3D DCT basis or use a standard library function for 3D DCT
    # Note: The specific 3D DCT definition follows the standard separable 1D DCT-II
    # applied along x, y, and z axes.
    
    # Step 5: Group coefficients by index
    # Initialize N streams. Each stream will hold a list of integers.
    coefficient_streams = [[] for _ in range(N)]
    
    for block in active_blocks:
        # Step 2: Apply 3D DCT
        # block is 8x8x8. dct_3d returns 8x8x8 frequency coefficients.
        coeffs = apply_3d_dct(block)
        
        # Step 3: Select N lowest-frequency coefficients
        # Flatten coefficients to 1D list with their indices (i, j, k)
        flat_coeffs = []
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    flat_coeffs.append((i + j + k, i, j, k, coeffs[i, j, k]))
        
        # Sort by index sum (Manhattan distance from DC)
        flat_coeffs.sort(key=lambda x: x[0])
        
        # Retain first N
        retained = flat_coeffs[:N]
        
        # Step 4: Quantize
        for _, i, j, k, val in retained:
            if i == 0 and j == 0 and k == 0:
                # DC term
                quantized_val = int(round(val / delta_dc))
            else:
                # AC terms
                quantized_val = int(round(val / delta_ac))
            
            # Add to the stream corresponding to this DCT index
            # The index in the sorted list is not the DCT index.
            # We need the original DCT index (i, j, k) to group correctly.
            # However, the source says "group coefficients by DCT index".
            # So we use (i, j, k) as the key, but since we only keep N,
            # we map the specific retained coefficient to its stream.
            # To simplify, we can just append to the stream for the specific
            # DCT coordinate if we had a map, but the source implies
            # N streams corresponding to the N *selected* coefficients?
            # Re-reading: "group coefficients by DCT index across all active blocks,
            # producing N coefficient streams". This implies the streams are
            # indexed by the DCT basis index (i,j,k) of the retained coefficients.
            # Since we sorted and picked the first N, we know exactly which
            # (i,j,k) are retained.
            pass 
            
        # Correction: The source says "producing N coefficient streams".
        # This likely means one stream per *retained* DCT position.
        # Let's map the retained coefficients to their position in the sorted list (0 to N-1)
        # or their actual DCT index. The text says "group by DCT index".
        # If we group by actual DCT index, we might have gaps if N < 512.
        # But since we only retain N, we can just create N streams indexed 0..N-1
        # corresponding to the sorted order, OR index by the actual DCT coordinate.
        # Given "tighter probability models", grouping by actual frequency content
        # (which correlates with DCT index) is key.
        # Let's assume the streams are indexed by the DCT index (i,j,k) of the retained coeffs.
        
        for rank, (dist, i, j, k, val) in enumerate(retained):
            # We need a consistent key for the stream.
            # The source says "group coefficients by DCT index".
            # So the key is (i, j, k).
            # But we only have N streams? No, we have streams for the N retained indices.
            # Let's store them in a dict keyed by (i,j,k)
            pass

    # Re-implementing the grouping logic clearly:
    # 1. For each block, get N coeffs.
    # 2. For each of the N coeffs, identify its DCT index (i,j,k).
    # 3. Append the quantized value to the list for that (i,j,k).
    
    # Since we only retain N specific indices per block, and N is small (27-64),
    # the number of streams is exactly N.
    
    # Let's rebuild the return structure
    streams = {} # Key: (i,j,k), Value: list of ints
    
    for block in active_blocks:
        coeffs = apply_3d_dct(block)
        flat = []
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    flat.append(((i,j,k), i+j+k, coeffs[i,j,k]))
        flat.sort(key=lambda x: x[1])
        retained = flat[:N]
        
        for (idx, dist, val) in retained:
            i, j, k = idx
            if i==0 and j==0 and k==0:
                q = int(round(val / delta_dc))
            else:
                q = int(round(val / delta_ac))
            
            if idx not in streams:
                streams[idx] = []
            streams[idx].append(q)
            
    # Step 6: Entropy Code
    encoded_streams = {}
    for idx, values in streams.items():
        # Apply lossless range coding
        encoded_streams[idx] = range_encode(values)
        
    return encoded_streams

def apply_3d_dct(block):
    """
    Applies 3D DCT to an 8x8x8 block.
    Implemented as separable 1D DCT-II along each axis.
    """
    # 1D DCT-II
    def dct1d(x):
        N = len(x)
        y = np.zeros(N)
        for k in range(N):
            s = 0
            for n in range(N):
                s += x[n] * np.cos(np.pi * k * (2*n + 1) / (2*N))
            y[k] = s
        # Normalization factor usually sqrt(2/N) or similar, 
        # but for compression, standard orthogonal DCT is used.
        # Standard DCT-II definition:
        # Y[k] = 2 * sum(x[n] * cos(pi*k*(2n+1)/(2N)))
        # With normalization:
        y[0] *= np.sqrt(1/N)
        for k in range(1, N):
            y[k] *= np.sqrt(2/N)
        return y

    # Apply along X
    temp = np.zeros_like(block)
    for y in range(8):
        for z in range(8):
            temp[:, y, z] = dct1d(block[:, y, z])
            
    # Apply along Y
    temp2 = np.zeros_like(temp)
    for x in range(8):
        for z in range(8):
            temp2[x, :, z] = dct1d(temp[x, :, z])
            
    # Apply along Z
    result = np.zeros_like(temp2)
    for x in range(8):
        for y in range(8):
            result[x, y, :] = dct1d(temp2[x, y, :])
            
    return result

def range_encode(values):
    """
    Placeholder for lossless range coding implementation.
    Uses adaptive probability models as described in Adaptive Range Coding.
    """
    # Implementation details of range coding are standard [Martin 1979]
    # but not fully specified in the source for the core method.
    # [G] Standard range encoder logic:
    # Initialize low=0, high=1, range=1.
    # For each symbol, update range based on cumulative frequency.
    # Renormalize when range is small.
    # Return bitstream.
    return b"" # Placeholder
```

**Edge Cases and Pitfalls:**
*   **Non-watertight surfaces:** Global inside/outside signs are ill-defined. Use an unsigned-distance offset fallback to define the signed distance field before TSDF conversion [S1].
*   **Precision:** Quantization step $\Delta_{AC}$ controls the trade-off between distortion and bitrate. Smaller $\Delta_{AC}$ reduces distortion but increases bitrate [S1].
*   **Streaming:** Explicit histogram transmission is avoided to reduce metadata overhead for short streams [S1].

## Subtopics

### Adaptive Range Coding
A lossless entropy coding technique using range coding with adaptive probability models [S1]. The encoder and decoder start from the same fixed initial model and update symbol frequencies online as the stream is encoded/decoded, avoiding explicit histogram transmission [S1]. This avoids the per-stream metadata overhead and complexity of explicit model approaches when producing many short streams [S1].

## Operating characteristics
*   **Time Complexity:** Real-time encoding is supported due to the fixed-size block processing and parallelizable nature of the DCT and entropy coding [S1].
*   **Memory Complexity:** Sparse representation; only active blocks are processed [S1].
*   **Performance:** In the practical operating range $N \in [27, 64]$, cross-scene KLT closely tracks DCT in performance, but DCT is preferred for its lack of parameter transmission overhead [S1].
*   **Strengths:** Real-time streaming capability, cross-scene compatibility, no need to transmit transform parameters [S1].
*   **Limitations:** Requires full reconstruction for visualization in most compositing scenarios (standard for transform-based methods) [S1]. Performance degrades with significant non-rigid motion if not compensated (handled by inter-frame coding, not this intra-frame method) [S1].

## Background
Originated in the work on implicit surface compression using DCT and motion compensation [S1]. The method was developed to enable real-time streaming of implicit surfaces, leveraging the energy compaction properties of the 3D DCT for locally smooth TSDF fields [S1]. It builds on the principles of value compression and transform-based block coding [S1].

## Sources
[S1] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
