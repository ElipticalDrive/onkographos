# Residual Updates in Transform Domain

Also called: Inter-frame DCT coding

## Overview
Residual Updates in Transform Domain is a temporal prediction method for volume data that operates in the frequency domain rather than the spatial domain [S1]. It solves the problem of compressing time-variant volumes by encoding the difference between the current frame's transform coefficients and the previously reconstructed frame's coefficients [S1]. Unlike spatial prediction methods, it leverages the energy compaction properties of transforms (specifically DCT) to concentrate residual energy near regions of surface change, improving compressibility for subsequent entropy coding [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Current frame's voxel block data and the previous frame's reconstructed transform coefficients buffer [S1].
*   **Output:** Entropy-coded residuals and block activity flags [S1].

**Data Structures:**
*   **Reference Buffer:** A map keyed by block coordinates $(b)$, storing the reconstructed DCT coefficients $\tilde{\mathbf{c}}_{t-1}^{(b)}$ from the previous frame $t-1$ [S1].
*   **Current Coefficients:** $\mathbf{c}_t^{(b)}$, the retained $N$ coefficients of the 3D DCT representation of the current block $b$ at frame $t$, under a fixed ordering [S1].

**Steps:**
1.  **Initialization:** The encoder sends one intra-coded frame to initialize the decoder's reference buffer [S1].
2.  **Block Processing:** For each block $b$ in the current frame $t$, determine if the block is active [S1]. If block $b$ is absent in the current frame but existed in the reference, treat it as a removal event and set the current coefficients $\mathbf{c}_t^{(b)} = \mathbf{0}$ [S1]. If block $b$ is active, compute its DCT coefficients $\mathbf{c}_t^{(b)}$ [S1].
3.  **Residual Calculation:** Compute the transform-domain residual $\Delta \mathbf{c}_t^{(b)}$ using the reference buffer:
    $$ \Delta \mathbf{c}_t^{(b)} = \mathbf{c}_t^{(b)} - \tilde{\mathbf{c}}_{t-1}^{(b)} $$
    where $\tilde{\mathbf{c}}_{t-1}^{(b)} = \mathbf{0}$ if block $b$ is newly activated at time $t$ [S1].
4.  **Quantization:** Quantize the residual $\Delta \mathbf{c}_t^{(b)}$ using the same quantization steps (handling $\Delta$DC and $\Delta$AC components separately) as used for intra coding [S1].
5.  **Entropy Coding:** Range-encode the resulting integers using the same per-coefficient entropy coding strategy as intra coding [S1].
6.  **Closed-Loop Update:** To prevent encoder-decoder drift, the encoder updates its reference buffer using the reconstructed residual:
    $$ \tilde{\mathbf{c}}_t^{(b)} = \tilde{\mathbf{c}}_{t-1}^{(b)} + Q^{-1}(Q(\Delta \mathbf{c}_t^{(b)})) $$
    where $Q(\cdot)$ is quantization and $Q^{-1}(\cdot)$ is dequantization [S1]. The decoder performs the identical update to maintain synchronization [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_transform_residual(frame_t, reference_buffer, N):
    """
    Encodes temporal residuals in the transform domain.
    frame_t: dict mapping block_id -> list of DCT coefficients
    reference_buffer: dict mapping block_id -> list of reconstructed DCT coefficients from t-1
    N: number of retained DCT coefficients per block
    """
    encoded_data = []
    new_reference = {}

    # Process all blocks present in reference or current frame
    all_blocks = set(frame_t.keys()) | set(reference_buffer.keys())

    for b in all_blocks:
        # Get current coefficients; zero vector if block is new or absent
        c_t = frame_t.get(b, [0.0] * N)
        
        # Get reference coefficients; zero vector if block was absent in t-1
        c_t_minus_1 = reference_buffer.get(b, [0.0] * N)
        
        # Calculate residual
        delta_c = [c_t[i] - c_t_minus_1[i] for i in range(N)]
        
        # Quantize residual using intra coding steps (ΔDC, ΔAC) [G]
        quantized_delta = [round(x / 1.0) for x in delta_c]
        
        # Range-encode the resulting integers using per-coefficient strategy [G]
        encoded_data.append((b, quantized_delta))
        
        # Dequantize and update reference buffer for closed-loop synchronization [G]
        reconstructed_delta = [x * 1.0 for x in quantized_delta]
        new_reference[b] = [c_t_minus_1[i] + reconstructed_delta[i] for i in range(N)]

    return encoded_data, new_reference
```

**Parameters:**
*   **Block Size:** Not given in the sources.
*   **Transform:** 3D DCT.
*   **Quantization:** Same steps as intra coding (handling $\Delta$DC and $\Delta$AC) [S1].

**Edge Cases:**
*   **Block Removal:** If a block existed in the reference but is inactive in the current frame, the encoder must signal this and set $\mathbf{c}_t^{(b)} = \mathbf{0}$ to ensure the decoder correctly removes the block from its reference [S1].
*   **New Block:** If a block is newly activated, the reference is treated as zero, effectively making the residual equal to the current coefficients [S1].

## Subtopics

### Zero-Motion Block Prediction
A specific application of residual updates in transform domain for TSDF (Truncated Signed Distance Field) volumes [S1]. It reuses the previous reconstructed TSDF on the same voxel block grid as a "zero-motion predictor" [S1]. Only blockwise residual updates are encoded, which concentrates residual energy near regions of surface change, improving compressibility for subsequent transform and range encoding [S1]. It requires an initial intra-coded frame to initialize the decoder reference [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of active blocks, assuming fixed block size and transform size [S1]. The transform and inverse transform operations are performed per block [G].
*   **Memory Complexity:** Requires storing the reference coefficient buffer for all active blocks from the previous frame [S1].
*   **Strengths:** Computationally efficient and does not require explicit correspondence tracking often required by explicit geometry codecs [S1]. The regular, indexable structure of voxel blocks makes temporal coding simple [S1].
*   **Limitations:** Assumes temporal coherence (zero motion) [G]. Performance degrades if there is significant motion or if the block grid alignment is not consistent across frames [G].
*   **When to Use:** Time-variant volumes with high temporal coherence, such as animated TSDF fields or slowly evolving volumetric data [G].

## Background
This method is described in the context of implicit surface compression using DCT and motion compensation [S1]. It builds on the principles of predictive and differential coding, specifically applying them in the transform domain to leverage energy compaction [G]. The approach is particularly suited for TSDF representations where blockwise residuals are effective due to the regular structure of the voxel grid [S1].

## Sources
[S1] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
