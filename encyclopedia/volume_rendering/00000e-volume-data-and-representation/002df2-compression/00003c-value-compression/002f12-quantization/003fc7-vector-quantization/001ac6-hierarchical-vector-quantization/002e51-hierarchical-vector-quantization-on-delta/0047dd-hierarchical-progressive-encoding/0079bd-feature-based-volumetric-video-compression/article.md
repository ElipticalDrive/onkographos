# Feature-Based Volumetric Video Compression

Also called: Feature Based Encoding

## Overview
Feature-Based Volumetric Video Compression (FBE) is a lossy compression scheme for encoding time-varying isosurfaces and amorphous volumetric features specified by scalar value ranges, designed to save storage space, reduce transmission time, and improve interactive visualization performance [S1]. It operates as a two-stage scheme: the server analyzes large time-dependent volume data to generate an intermediate multi-resolution, time-dependent representation of interesting features in a compressed format, while the client decodes and plays back the volumetric video via an interactive visualization browser [S1]. Unlike Full Volume Encoding (FVE), which encodes the entire volume, FBE encodes only values contributing to specified features, resulting in significantly improved decompression time and compression ratios [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A time-dependent volume dataset $V = V_1, V_2, \dots, V_T$. Each frame is classified as either an intra-coded frame (I-frame) or a predictive frame (P-frame) [S1]. The user specifies features to encode, defined as either an isosurface (single isovalue) or a volumetric feature (scalar value range) [S1].
*   **Output:** A compressed bitstream containing encoded blocks, significance maps, and seed cells, followed by lossless compression (e.g., gzip) [S1].

**Data Structures:**
*   **Block Structure:** A block consists of 64 wavelet coefficients classified hierarchically: one level-0 coefficient, seven level-1 coefficients, and $8 \times 7$ level-2 coefficients (subblocks) [S1].
*   **Encoded Block Layout:**
    1.  **Block Significance Map:** 1 bit per block indicating if the block is a zero-block [S1].
    2.  **Level-0/1 Significance Map:** 8-bit map ($b_{11}-b_{18}$) indicating if the level-0 coefficient and seven level-1 coefficients are zero or non-zero [S1].
    3.  **Subblock Significance Map:** 8-bit map ($b_{21}-b_{28}$) indicating if each of the eight 2x2x2 subblocks contains non-zero coefficients [S1].
    4.  **Level-2 Significance Maps:** For each non-zero subblock $k$, an 8-bit map ($c_{k1}-c_{k8}$) indicating which level-2 coefficients are non-zero [S1].
    5.  **Coefficient Values:** Actual values of non-zero wavelet coefficients, stored as 2 bytes per coefficient [S1].
*   **Seed Cells:** A set of cells guaranteed to intersect with a connected component of the isosurface. Only one seed cell per isosurface component is necessary [S1].

**Parameters:**
*   **Thresholds:** Each feature $i$ has a weight represented as a threshold value $\tau_i$ for wavelet coefficients and $\lambda_i$ for blocks [S1].
*   **Encoding Ranges:** Specific scalar ranges are encoded. Examples from sources: Oceanographic temperature 21.47 to 36.0 Celsius; Gas dynamics density 0.23917 to 3.26161 [S1].

**Algorithm Steps:**
1.  **Difference Volume:** Compute $\Delta V_k = V_k - V_{k-1}$, where $V_k$ is the original image of the $k$-th frame and $V_{k-1}$ is the reconstructed image of the compressed volume $V_{k-1}$. If $V_k$ is an intra-coded frame, assume $V_{k-1} = 0$ [S1].
2.  **Wavelet Transformation:** Compute $W\Delta V_k$, the wavelet transformation of $\Delta V_k$. Compute coefficients $c_1 \dots c_m$ representing $\Delta V_k$ in a three-dimensional Haar wavelet basis [S1].
3.  **Classification:** Classify each wavelet coefficient $c$ and block $b$ as either insignificant or significant. Further classify based on which features they contribute to. If $c$ and/or $b$ belong to more than one feature, survival depends on the highest weighted feature containing them [S1].
4.  **Truncation of Blocks:** Identify blocks contributing to the $i$-th feature with insignificant changes. Compare the sum of the square of coefficients with a threshold value $\lambda_i$. If the sum is less than $\lambda_i$, the block is truncated. For encoding the truncated block, assign only one bit in the block significance map [S1].
5.  **Truncation of Wavelet Coefficients:** The $i$-th feature has a weight represented as a threshold value $\tau_i$. If a wavelet coefficient $c$ associated with the $i$-th feature is less than $\tau_i$, the coefficient is truncated into zero [S1].
6.  **Encoding:** Encode surviving coefficients block by block. Store a bit stream in the frame header indicating each block's significance (zero-block or not). Use two bytes for storing a coefficient value [S1].
7.  **Seed Cells Insertion:** Attach seed cells to the compressed stream of each frame. A seed cell is guaranteed to intersect with a connected component of the isosurface [S1].
8.  **Lossless Compression:** Apply gzip for lossless compression of the encoded stream [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_frame(V_k, V_prev_k, features, thresholds):
    # 1. Difference Volume
    if V_k.is_intra_coded:
        V_prev_k = 0
    delta_V = V_k - V_prev_k
    
    # 2. Wavelet Transformation
    W_delta_V = apply_3d_haar_wavelet_transform(delta_V)
    
    encoded_blocks = []
    seed_cells = []
    frame_header_sig_bits = []
    
    for block in W_delta_V.blocks:
        # 3. Classification
        contributing_features = [f for f in features if block_intersects_feature(block, f)]
        if not contributing_features:
            continue
            
        best_feature = max(contributing_features, key=lambda f: f.weight)
        threshold_lambda = best_feature.lambda_threshold
        threshold_tau = best_feature.tau_threshold
        
        # 4. Truncation of Blocks
        sum_sq = sum(c**2 for c in block.coefficients)
        if sum_sq < threshold_lambda:
            frame_header_sig_bits.append(0)
            continue
            
        # 5. Truncation of Wavelet Coefficients
        significant_coeffs = []
        for c in block.coefficients:
            if abs(c) >= threshold_tau:
                significant_coeffs.append(c)
            else:
                significant_coeffs.append(0)
                
        # 6. Encoding
        level0 = significant_coeffs[0]
        level1 = significant_coeffs[1:8]
        level2_blocks = [significant_coeffs[8 + i*7 : 8 + (i+1)*7] for i in range(8)]
        
        b1 = [1 if c != 0 else 0 for c in [level0] + level1]
        b2 = [1 if any(c != 0 for c in subblock) else 0 for subblock in level2_blocks]
        
        c_maps = []
        for subblock in level2_blocks:
            if any(c != 0 for c in subblock):
                c_maps.append([1 if c != 0 else 0 for c in subblock])
            else:
                c_maps.append([0]*8)
                
        values = [c for c in significant_coeffs if c != 0]
        
        encoded_blocks.append({'b1_map': b1, 'b2_map': b2, 'c_maps': c_maps, 'values': values})
        frame_header_sig_bits.append(1)
        
        # Seed cells insertion
        if isosurface_component_detected(block):
            seed_cells.append(get_seed_cell_for_component(block))

    return frame_header_sig_bits, encoded_blocks, seed_cells

def decode_frame(frame_header_sig_bits, encoded_blocks, V_prev_k, seed_cells):
    reconstructed_delta = create_empty_volume_like(V_prev_k)
    idx = 0
    
    for block_sig, block_data in zip(frame_header_sig_bits, encoded_blocks):
        if not block_sig:
            continue
            
        b1 = block_data['b1_map']
        level0_val = block_data['values'][idx] if b1[0] else 0
        idx += 1 if b1[0] else 0
        level1_vals = []
        for i in range(1, 8):
            if b1[i]:
                level1_vals.append(block_data['values'][idx])
                idx += 1
            else:
                level1_vals.append(0)
                
        b2 = block_data['b2_map']
        level2_vals = []
        for k in range(8):
            if b2[k]:
                c_map = block_data['c_maps'][k]
                subblock_coeffs = []
                for j in range(8):
                    if c_map[j]:
                        subblock_coeffs.append(block_data['values'][idx])
                        idx += 1
                    else:
                        subblock_coeffs.append(0)
                level2_vals.extend(subblock_coeffs)
            else:
                level2_vals.extend([0] * 8)
                
        block_coeffs = [level0_val] + level1_vals + level2_vals
        block_data_vals = apply_inverse_3d_haar_wavelet_transform(block_coeffs)
        update_volume_block(reconstructed_delta, block_data_vals)
        
    V_k = V_prev_k + reconstructed_delta
    isosurface = extract_isosurface_from_seeds(V_k, seed_cells)
    return V_k, isosurface
```

**Rendering (Client Side):**
1.  **Isosurface Rendering:** Render the isosurface first with depth test on (opaque). Build up a depth map [S1].
2.  **Volume Rendering:** Render the volume from back to front. Use 3D texture mapping capability of the graphics card. Store volume data in graphics card texture memory. Create polygons through an incremental algorithm making slices through the volume [S1].

## Subtopics

### Feature Chunk Packing
A variant where extracted features are packed into video chunks for transmission, classifying expression features into static and dynamic types to reduce communication overhead [S2]. Static expression coefficients are sent only once per chunk (average value), while dynamic coefficients are transmitted for $N_f \le N$ frames to adhere to rate constraints [S2]. The number of frames with dynamic transmission is determined by $N_f = \frac{\tau R}{Q M_{dyn}} - \frac{M}{M_{dyn}} + 1$, where $Q$ is quantization size, $M$ is total features, $M_{dyn}$ is dynamic features, $\tau$ is latency, and $R$ is communication rate [S2].

## Operating characteristics
*   **Compression Ratio:** FBE achieves significantly higher compression ratios than Full Volume Encoding (FVE). On a PC with Pentium III 800MHz, 512MB RAM, and NVidia GeForce 3, FBE achieved 183:1 compression with 0.090 average RMSE for Gas data (100 frames) and 348:1 compression with 0.177 average RMSE for Ocean data [S1].
*   **Decompression Time:** Decompression time is much lower for P-frames than I-frames because only significantly changing blocks are updated. For Gas data, I-frame reconstruction took 124ms, while P-frames took 76-96ms [S1].
*   **Rendering Performance:** Rendering one frame on the specified hardware took: External Time 1703ms, Load 701ms, Isosurface extraction 312ms, Volume rendering 422ms [S1].
*   **Strengths:** High compression ratios, fast decompression, interactive client-side rendering acceleration using PC graphics hardware [S1].
*   **Limitations:** Lossy compression may cause losses in volumes and topology in reconstructed isosurfaces [S1]. Requires specification of feature ranges/isovales [S1].

## Background
FBE was introduced in a 2002 paper by researchers focusing on interactive playback of time-varying volumetric data [S1]. It addresses the need for compressing large time-varying volume data which has lots of coherence, aiming to save storage space, reduce transmission time, and improve visualization performance [S1].

## Sources
[S1] Feature Based Volumetric Video Compression for Interactive Playback, https://www.computer.org/csdl/proceedings-article/vv/2002/76410089/12OmNqJZgxK, fetched 2026-11-04
[S2] Semantic Communications for 3D Human Face Transmission with Neural Radiance Fields, https://doi.org/10.1109/ISWCS61526.2024.10639144, fetched 2026-10-27
