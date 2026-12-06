# Residual Updates in Transform Domain

Also called: Inter-frame DCT coding

## Overview
Residual Updates in Transform Domain implements temporal prediction by operating directly in the frequency domain rather than the spatial domain. It solves the problem of compressing time-variant volume data (specifically TSDF blocks) by exploiting temporal coherence between consecutive frames. Unlike [Delta Encoding](1096-delta-encoding.md) which operates on raw voxel values, this method subtracts the DCT coefficients of the previously reconstructed frame from the current frame's coefficients. This concentrates residual energy near regions of surface change, improving compressibility for subsequent transform and range encoding [S1].

## How it works
**Inputs and Outputs:**
*   Input: Current frame's DCT coefficients $\mathbf{c}_t^{(b)}$ for each active block $b$; Reference coefficient buffer $\tilde{\mathbf{c}}_{t-1}^{(b)}$ from the previously reconstructed frame.
*   Output: Quantized and entropy-coded residuals $\Delta \mathbf{c}_t^{(b)}$; Updated reference buffer $\tilde{\mathbf{c}}_t^{(b)}$.

**Data Structures:**
*   **Reference Buffer:** A map keyed by block coordinates $(u,v,w)$ storing the reconstructed DCT coefficients $\tilde{\mathbf{c}}_{t-1}^{(b)}$ from the previous time step.
*   **Coefficient Vector:** For a block $b$, the retained $K$ coefficients of the 3D DCT representation, denoted $\mathbf{c}_t^{(b)} \in \mathbb{R}^K$, under a fixed ordering [S1].

**Steps:**
1.  **Initialize:** For the first frame, perform standard intra-coding. Do not use temporal prediction.
2.  **Form Residual:** For each subsequent frame and each block $b$:
    *   If block $b$ exists in the current frame, retrieve its current DCT coefficients $\mathbf{c}_t^{(b)}$.
    *   If block $b$ is absent in the current frame (newly activated), set $\mathbf{c}_t^{(b)} = \mathbf{0}$.
    *   Retrieve the reference coefficients $\tilde{\mathbf{c}}_{t-1}^{(b)}$ from the buffer. If block $b$ did not exist in the previous frame, $\tilde{\mathbf{c}}_{t-1}^{(b)} = \mathbf{0}$.
    *   Compute the transform-domain residual:
        $$ \Delta \mathbf{c}_t^{(b)} = \mathbf{c}_t^{(b)} - \tilde{\mathbf{c}}_{t-1}^{(b)} \quad (10) $$
    *   If block $b$ existed in the reference but is inactive in the current frame, treat it as a removal event by setting $\mathbf{c}_t^{(b)} = \mathbf{0}$ in the calculation above [S1].
3.  **Quantize:** Quantize the residual $\Delta \mathbf{c}_t^{(b)}$ using the same steps ($\Delta DC$, $\Delta AC$) as intra coding [S1].
4.  **Entropy Code:** Range-encode the resulting integers using the same per-coefficient entropy coding strategy as intra coding [S1].
5.  **Closed-Loop Update:** To prevent encoder-decoder drift, update the reference buffer using the reconstructed residual:
    $$ \tilde{\mathbf{c}}_t^{(b)} = \tilde{\mathbf{c}}_{t-1}^{(b)} + Q^{-1}(Q(\Delta \mathbf{c}_t^{(b)})) \quad (11) $$
    where $Q(\cdot)$ is quantization and $Q^{-1}(\cdot)$ is dequantization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_frame_transform_domain(current_dct_coeffs, prev_ref_buffer, quantizer, entropy_coder):
    """
    Encodes a frame using residual updates in the transform domain.
    
    Args:
        current_dct_coeffs: Dict mapping block_id -> numpy array of DCT coefficients c_t^(b)
        prev_ref_buffer: Dict mapping block_id -> numpy array of reconstructed coefficients c_tilde_(t-1)^(b)
        quantizer: Function Q() that quantizes coefficients
        entropy_coder: Function that range-encodes integers
        
    Returns:
        encoded_bits: List of encoded symbols
        new_ref_buffer: Updated reference buffer
    """
    encoded_bits = []
    new_ref_buffer = {}
    
    # Identify all blocks present in either current or previous frame
    all_blocks = set(current_dct_coeffs.keys()) | set(prev_ref_buffer.keys())
    
    for block_id in all_blocks:
        # Get current coefficients, default to zero if absent
        c_t = current_dct_coeffs.get(block_id, np.zeros_like(prev_ref_buffer.get(block_id, np.zeros(1))))
        
        # Get previous reconstructed coefficients, default to zero if absent
        c_tilde_prev = prev_ref_buffer.get(block_id, np.zeros_like(c_t))
        
        # Step 2: Form residual
        # If block is absent in current frame, c_t is already 0.
        # If block is absent in previous frame, c_tilde_prev is already 0.
        residual = c_t - c_tilde_prev
        
        # Step 3: Quantize
        quantized_residual = quantizer(residual)
        
        # Step 4: Entropy Code
        bits = entropy_coder(quantized_residual)
        encoded_bits.extend(bits)
        
        # Step 5: Closed-loop update
        # Dequantize and add to previous reference
        dequantized_residual = quantizer.inverse(quantized_residual)
        c_tilde_curr = c_tilde_prev + dequantized_residual
        
        new_ref_buffer[block_id] = c_tilde_curr
        
    return encoded_bits, new_ref_buffer
```

**Parameters:**
*   **Quantization Step:** Not given in the sources.
*   **DCT Order:** Fixed ordering of retained coefficients $K$ [S1].

**Edge Cases:**
*   **Block Activation/Deactivation:** If a block is newly activated, $\mathbf{c}_t^{(b)} = \mathbf{0}$ is used in the residual calculation (effectively predicting zero from the previous state if it wasn't there, or subtracting the previous state if it was). If a block is removed, it is treated as a removal event by setting $\mathbf{c}_t^{(b)} = \mathbf{0}$ [S1].
*   **Drift:** Without the closed-loop update (Eq. 11), quantization errors would accumulate, causing encoder-decoder drift [S1].

## Subtopics

### Zero-Motion Block Prediction
A temporal prediction method that reuses the previous reconstructed TSDF on the same voxel block grid as a predictor. Only blockwise residual updates are encoded, concentrating residual energy near regions of surface change. It begins by sending one intra-coded frame to initialize the decoder reference. For subsequent frames, it uses the previous reconstructed TSDF as the predictor and encodes only the blockwise residual updates between the current frame and the predictor [S1].

## Operating characteristics
*   **Complexity:** The method is computationally efficient because the regular, indexable structure of voxel blocks makes temporal coding simple and does not require explicit correspondence tracking often required by explicit geometry codecs [S1].
*   **Performance:** By concentrating residual energy near regions of surface change, it improves compressibility for subsequent transform and range encoding [S1].
*   **Strengths:** Avoids the need for explicit motion estimation or correspondence tracking.
*   **Limitations:** Assumes the voxel grid structure remains consistent across frames (zero-motion assumption for the grid itself) [S1].

## Background
This method is described in the paper "Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation" [S1]. It applies motion compensation concepts to implicit surface representations (TSDF) using DCT transforms.

## Sources
[S1] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
