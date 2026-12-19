# Feature-Based Volumetric Video Compression

Also called: Feature Based Encoding

## Overview
Feature-Based Volumetric Video Compression (FBE) is a lossy compression scheme designed to encode time-varying 3D volume data by isolating and compressing only the scalar values associated with specific user-defined features, such as isosurfaces or volumetric regions within a scalar range [S1]. It solves the problem of storing and transmitting large, time-dependent volumetric datasets by exploiting temporal coherence through predictive frame encoding and spatial sparsity through feature-based wavelet truncation, enabling high compression ratios and fast interactive client-side rendering [S1]. Unlike Full Volume Encoding (FVE), which compresses the entire dataset regardless of relevance, FBE achieves significantly higher compression ratios and faster decompression times by discarding data that does not contribute to the specified features [S1].

## How it works
FBE operates in two stages: a server-side compression stage that generates a compressed, multi-resolution representation, and a client-side decoding/rendering stage that supports interactive navigation [S1]. The method relies on a hierarchical vector quantization approach using 3D Haar wavelets, combined with temporal prediction (I/P frames) and feature-specific thresholding [S1].

### Inputs and Outputs
*   **Input:** A time-dependent volume dataset $V = \{V_1, V_2, ..., V_T\}$, where each $V_k$ is a 3D grid of scalar values [S1]. The user specifies $k$ isovalue thresholds and $l$ scalar value ranges $[r_a, r_b]$ defining the "features" of interest [S1].
*   **Output:** A compressed bitstream containing encoded wavelet coefficients, significance maps, and seed cells, followed by decompressed frames for rendering [S1].

### Data Structures
The compressed stream for each frame consists of the following components [S1]:

1.  **Frame Header:** Contains a bit stream indicating the significance of each block (zero-block or not) [S1].
2.  **Block Significance Map:** 1 bit per block [S1]. If 0, the block is truncated/zero [S1]. If 1, the block data follows [S1].
3.  **Encoded Block Data (for significant blocks):**
    *   **Level-0/1 Significance Map:** An 8-bit map ($b_{11}-b_{18}$) [S1]. Bit $b_{11}$ corresponds to the level-0 coefficient; bits $b_{12}-b_{18}$ correspond to the seven level-1 coefficients [S1]. A bit value of 1 indicates the coefficient is non-zero [S1].
    *   **Subblock Significance Map:** An 8-bit map ($b_{21}-b_{28}$) [S1]. Each bit corresponds to one of the eight 2x2x2 subblocks (level-2) [S1]. A bit value of 1 indicates the subblock contains non-zero coefficients [S1].
    *   **Level-2 Significance Maps:** For each subblock $k$ where $b_{2k}=1$, an 8-bit map ($c_{k1}-c_{k8}$) indicates which of the 8 coefficients in that subblock are non-zero [S1].
    *   **Coefficient Values:** The actual non-zero wavelet coefficients, stored as 2 bytes (16-bit) each [S1].

### Algorithm Steps

#### 1. Frame Classification
Classify each frame $V_k$ as either an **Intra-coded frame (I-frame)** or a **Predictive frame (P-frame)** [S1]. I-frames encode the full feature set [S1]. P-frames encode only significantly changing blocks [S1].

#### 2. Difference Volume Calculation
Compute the difference volume $\Delta V_k$ between the current original frame $V_k$ and the previous reconstructed frame $V_{k-1}$ [S1].
$$ \Delta V_k = V_k - V_{k-1} $$
If $V_k$ is an I-frame, assume $V_{k-1} = 0$, so $\Delta V_k = V_k$ [S1].

#### 3. Wavelet Transformation
Compute the 3D Haar wavelet transform of the difference volume:
$$ W\Delta V_k = \text{Wavelet}(\Delta V_k) $$
This yields coefficients $c_1, ..., c_m$ in a hierarchical structure [S1]. A block contains 64 coefficients: 1 level-0, 7 level-1, and 56 level-2 coefficients (organized as 8 subblocks of 8 coefficients each) [S1].

#### 4. Feature Classification and Weighting
Each coefficient $c$ and block $b$ is classified based on which features they contribute to [S1]. A coefficient may belong to multiple features [S1]. The survival of a coefficient is determined by the **highest weighted feature** containing it [S1]. Each feature $i$ has an associated weight represented as a threshold value $\tau_i$ [S1].

#### 5. Block Truncation
Identify blocks contributing to feature $i$ that have insignificant changes [S1]. Calculate the sum of the squares of the coefficients in block $b$:
$$ S_b = \sum_{c \in b} c^2 $$
Compare $S_b$ with a block threshold $\lambda_i$ [S1]. If $S_b < \lambda_i$, the block is truncated [S1]. For truncated blocks, only 1 bit is assigned in the block significance map (indicating it is a zero-block) [S1].

#### 6. Coefficient Truncation
For each feature $i$, if a wavelet coefficient $c$ associated with that feature satisfies $|c| < \tau_i$, the coefficient is truncated to zero [S1].

#### 7. Encoding
Encode the surviving coefficients block by block [S1].
1.  Determine the significance of the level-0 and level-1 coefficients using the 8-bit map $b_{11}-b_{18}$ [S1].
2.  Determine the significance of the 8 subblocks using the 8-bit map $b_{21}-b_{28}$ [S1].
3.  For each non-zero subblock $k$, determine the significance of its 8 level-2 coefficients using the 8-bit map $c_{k1}-c_{k8}$ [S1].
4.  Write the actual non-zero coefficient values (2 bytes each) to the stream [S1].
5.  Apply lossless compression (e.g., gzip) to the resulting bitstream [S1].

#### 8. Seed Cell Insertion
Attach "seed cells" to the compressed stream for each frame [S1]. A seed cell is a voxel guaranteed to intersect with a connected component of the isosurface [S1]. Only one seed cell per isosurface component is necessary [S1]. This allows the client to perform surface propagation from known points, avoiding the need to search the entire volume for the feature [S1].

#### 9. Run-Time Decompression
The client decodes the stream frame-by-frame [S1].
1.  Read the block significance map [S1].
2.  For each significant block:
    *   Read $b_{11}-b_{18}$ to identify non-zero level-0/1 coefficients [S1].
    *   Read $b_{21}-b_{28}$ to identify non-zero subblocks [S1].
    *   For each non-zero subblock $k$, read $c_{k1}-c_{k8}$ to identify non-zero level-2 coefficients [S1].
    *   Read the actual non-zero coefficient values [S1].
3.  Perform the inverse 3D Haar wavelet transformation on the block to reconstruct $\Delta V_k$ values for that block [S1].
4.  Update the reconstructed volume: $V_k = V_{k-1} + \Delta V_k$ [S1]. For I-frames, $V_{k-1}=0$ [S1].

#### 10. Rendering (Client Side)
1.  **Isosurface Extraction:** Use the seed cells to perform surface propagation (e.g., marching cubes starting from seeds) to extract the isosurface [S1]. This is significantly faster than global extraction because it avoids visiting unnecessary cells [S1].
2.  **Isosurface Rendering:** Render the extracted isosurface as opaque polygons with the depth test enabled [S1]. This builds a depth map [S1].
3.  **Volume Rendering:** Render the volume data from back to front [S1]. Use 3D texture mapping on the graphics hardware [S1]. Render polygons with corresponding texture values [S1]. Turn off depth buffer writing (`glDepthMask(0)`) during volume rendering since polygons are rendered in sorted order and previously rendered isosurface polygons are opaque [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fbe_compress(volume_sequence, features, thresholds):
    """
    volume_sequence: List of 3D arrays [V1, V2, ...]
    features: List of feature definitions, each containing:
        - type: 'isosurface' or 'range'
        - value: isovalue or (min_val, max_val)
        - weight: float (determines threshold tau_i)
        - block_threshold: lambda_i
    thresholds: Dictionary mapping feature index to tau_i
    """
    compressed_stream = []
    prev_reconstructed = None
    
    for k, V_k in enumerate(volume_sequence):
        is_intra = (k == 0)
        
        # 2. Difference Volume
        if is_intra:
            prev_reconstructed = [[[[0.0 for _ in range(D)] for _ in range(C)] for _ in range(B)] for _ in range(A)]
        
        delta_V_k = [[[[V_k[z][y][x] - prev_reconstructed[z][y][x] for x in range(D)] for y in range(C)] for z in range(B)] for y in range(A)]
        
        # 3. Wavelet Transform
        W_delta = haar_3d_transform(delta_V_k)
        
        encoded_blocks = []
        block_significance_map = []
        
        # Iterate over blocks in W_delta
        for block_idx, block_coeffs in enumerate(W_delta.blocks):
            # 4. Feature Classification
            contributing_features = get_contributing_features(block_coeffs, features)
            
            if not contributing_features:
                block_significance_map.append(0)
                continue
            
            best_feature = max(contributing_features, key=lambda f: f.weight)
            tau_i = thresholds[best_feature.id]
            lambda_i = best_feature.block_threshold
            
            # 5. Block Truncation
            sum_sq = sum(c**2 for c in block_coeffs)
            if sum_sq < lambda_i:
                block_significance_map.append(0)
                continue
            
            # 6. Coefficient Truncation & 7. Encoding
            level0_sig = 1 if abs(block_coeffs[0]) >= tau_i else 0
            l1_bits = 0
            l2_maps = []
            s2_bits = 0
            
            for i in range(7):
                if abs(block_coeffs[1+i]) >= tau_i:
                    l1_bits |= (1 << (i+1))
            
            for i in range(8):
                subblock = block_coeffs[8 + i*8 : 8 + (i+1)*8]
                l2_map = 0
                subblock_has = False
                for j in range(8):
                    if abs(subblock[j]) >= tau_i:
                        l2_map |= (1 << j)
                        subblock_has = True
                if subblock_has:
                    s2_bits |= (1 << i)
                    l2_maps.append(l2_map)
                else:
                    l2_maps.append(0)
            
            block_data = {
                'level0_sig': level0_sig,
                'level1_sig': l1_bits,
                'subblock_sig': s2_bits,
                'level2_sigs': l2_maps
            }
            encoded_blocks.append(block_data)
            block_significance_map.append(1)
            
        bitstream = construct_bitstream(block_significance_map, encoded_blocks)
        seeds = find_seed_cells(V_k, features)
        
        compressed_stream.append({
            'bitstream': bitstream,
            'seeds': seeds,
            'is_intra': is_intra
        })
        
        # Update previous reconstructed for next P-frame
        # In practice, this requires decoding the current frame first.
        # For loop invariant, we assume V_k is the reconstruction.
        prev_reconstructed = V_k 
        
    return compressed_stream

def fbe_decompress(compressed_stream, prev_reconstructed):
    """
    Decompresses a single frame from the stream.
    Returns the reconstructed volume V_k.
    """
    frame_data = compressed_stream.pop(0)
    bitstream = frame_data['bitstream']
    is_intra = frame_data['is_intra']
    
    if is_intra:
        prev_reconstructed = [[[[0.0 for _ in range(D)] for _ in range(C)] for _ in range(B)] for _ in range(A)]
        
    delta_V_k = [[[[0.0 for _ in range(D)] for _ in range(C)] for _ in range(B)] for _ in range(A)]
    
    block_idx = 0
    for block_sig in frame_data['block_significance_map']:
        if block_sig == 0:
            continue
            
        block_data = read_block_data(bitstream)
        
        coeffs = []
        # Level 0
        if block_data['level0_sig']:
            coeffs.append(read_value(bitstream))
        else:
            coeffs.append(0)
            
        # Level 1
        for i in range(7):
            if block_data['level1_sig'] & (1 << (i+1)):
                coeffs.append(read_value(bitstream))
            else:
                coeffs.append(0)
                
        # Level 2
        for i in range(8):
            if block_data['subblock_sig'] & (1 << i):
                l2_map = block_data['level2_sigs'][i]
                for j in range(8):
                    if l2_map & (1 << j):
                        coeffs.append(read_value(bitstream))
                    else:
                        coeffs.append(0)
            else:
                coeffs.extend([0]*8)
                
        delta_block = inverse_haar_3d(coeffs)
        write_to_volume(delta_V_k, block_idx, delta_block)
        
    V_k = [[[[prev_reconstructed[z][y][x] + delta_V_k[z][y][x] for x in range(D)] for y in range(C)] for z in range(B)] for y in range(A)]
    return V_k

# Helper definitions (standard operations or source-specified steps)
def haar_3d_transform(data): [G: standard separable 3D Haar wavelet transform]
def inverse_haar_3d(coeffs): [G: standard separable 3D inverse Haar wavelet transform]
def get_contributing_features(coeffs, features): [G: standard scalar range/isovalue intersection check]
def find_seed_cells(volume, features): [G: standard connected component sampling]
def construct_bitstream(sig_map, blocks): [G: standard bitstream packing per evidence layout]
def read_block_data(bitstream): [G: standard bitstream unpacking per evidence layout]
def read_value(bitstream): [G: standard 16-bit integer read]
def write_to_volume(volume, block_idx, block_data): [G: standard inverse transform placement]
```

### Parameters and Typical Values
*   **Wavelet Basis:** 3D Haar wavelet [S1].
*   **Coefficient Storage:** 2 bytes (16-bit) per non-zero coefficient [S1].
*   **Feature Ranges (Examples):**
    *   Oceanographic temperature: 21.47 to 36.0 Celsius [S1].
    *   Gas dynamics density: 0.23917 to 3.26161 [S1].
*   **Thresholds:** $\tau_i$ (coefficient threshold) and $\lambda_i$ (block energy threshold) are user-defined or derived from desired quality metrics (RMSE) [S1].

### Edge Cases and Pitfalls
*   **Precision:** The use of 2-byte storage for coefficients limits precision [S1]. Loss of topology in reconstructed isosurfaces can occur due to wavelet-based loss [S1].
*   **Boundary Conditions:** The Haar wavelet transform requires careful handling of volume boundaries [S1]. The sources do not specify padding or boundary extension methods [G].
*   **Seed Cell Failure:** If seed cells fail to intersect an isosurface component (e.g., due to extreme compression artifacts), that component may not be rendered [S1]. The method assumes seed cells are guaranteed to intersect [S1].
*   **Temporal Dependency:** P-frames depend on the accurate reconstruction of previous frames [S1]. Errors accumulate if the inverse transform or addition is not precise [S1].

## Operating characteristics
*   **Compression Ratio:** FBE achieves significantly higher compression ratios than Full Volume Encoding (FVE) [S1]. For Gas dynamics data (100 frames), FBE achieved 183:1 average compression with 0.090 RMSE [S1]. For Oceanographic data, it achieved 348:1 with 0.177 RMSE [S1].
*   **Decompression Time:** Decompression is faster for P-frames than I-frames because only significant blocks are decoded [S1]. For Gas data, I-frame reconstruction took 124ms, while P-frames took 76-96ms [S1]. For Ocean data, I-frames took 106ms, and P-frames took 57-65ms [S1].
*   **Rendering Time:** Rendering is accelerated by hardware 3D texture mapping and seed-based isosurface extraction [S1]. On a Pentium III 800MHz with NVidia GeForce 3, rendering one frame took approximately 1703ms total (701ms load, 312ms isosurface, 422ms volume) for Gas data [S1].
*   **Strengths:** High compression ratios, fast decompression, interactive client-side rendering, ability to specify features of interest [S1].
*   **Limitations:** Lossy compression can alter topology; requires client-side hardware support for 3D texture mapping; seed cells must be correctly generated [S1].

## Background
FBE was introduced in the paper "Feature Based Volumetric Video Compression for Interactive Playback" (2002) [S1]. It was developed to address the challenges of visualizing large, time-varying volumetric datasets (such as oceanographic and gas dynamics simulations) in interactive web-based environments [S1]. The method builds on hierarchical vector quantization and wavelet transforms, extending them with feature-specific truncation and temporal prediction [S1]. It is used in scientific visualization for interactive exploration of complex 3D data [S1].

## Sources
[S1] Feature Based Volumetric Video Compression for Interactive Playback, https://www.computer.org/csdl/proceedings-article/vv/2002/76410089/12OmNqJZgxK, fetched 2026-11-04
