# Delta Encoding
Also called: Differential pulse-code modulation, Heightfield Compression

## Overview
Delta encoding is a predictive compression method for time-varying volume data that exploits temporal coherence by storing the difference (residual) between the current voxel value and a prediction, typically the value from the previous time step [S1]. This approach transforms non-random temporal changes into uniform structures (e.g., zeros for unchanged regions) that are highly compressible via entropy coding [S1]. It is also applied to heightfields where values vary progressively [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of volume datasets at consecutive time steps $t$ and $t-1$, where each voxel has an original value $v_{t}(x,y,z)$ [S1].
*   **Output:** A compressed stream of delta values $\Delta_t(x,y,z)$ and metadata (e.g., brick headers) [S1].

**Data Structures:**
*   **Delta Value:** Stored with the same bit-depth as the original data or reduced if the residual range is small [S1].
*   **Brick/Block:** Data is organized into bricks for efficient compression [S1]. Unchanged regions result in uniform bricks of zero deltas [S1].

**Steps:**
1.  **Prediction:** For each voxel $(x,y,z)$ at time $t$, predict the value $\hat{v}_t(x,y,z)$ using the value from the previous time step:
    $$ \hat{v}_t(x,y,z) = v_{t-1}(x,y,z) $$
    [S1]
2.  **Residual Calculation:** Compute the delta (error) between the actual value and the prediction:
    $$ \Delta_t(x,y,z) = v_t(x,y,z) - \hat{v}_t(x,y,z) = v_t(x,y,z) - v_{t-1}(x,y,z) $$
    [S1]
3.  **Storage:** Store the calculated delta values $\Delta_t(x,y,z)$ [S1]. Regions where the voxel value does not change between time steps result in a delta value of zero, creating uniform bricks that compress efficiently with variable-length coding [S1].
4.  **Decompression (GPU/CPU):** To reconstruct the volume, add the stored delta value to the existing value in the reference volume (the previous time step's data) rather than overwriting it:
    $$ v_t(x,y,z) = \hat{v}_t(x,y,z) + \Delta_t(x,y,z) $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_delta(v_prev, v_curr):
    """
    Encodes the difference between two consecutive volume frames.
    v_prev: 3D array of voxel values at time t-1
    v_curr: 3D array of voxel values at time t
    Returns: 3D array of delta values
    """
    # Step 1 & 2: Calculate delta
    # Assuming v_prev and v_curr are same shape and aligned
    deltas = v_curr - v_prev
    return deltas

def decode_delta(deltas, v_prev):
    """
    Reconstructs the current volume frame from deltas and the previous frame.
    deltas: 3D array of delta values
    v_prev: 3D array of voxel values at time t-1 (reference)
    Returns: 3D array of reconstructed voxel values at time t
    """
    # Step 4: Add delta to reference
    v_curr = v_prev + deltas
    return v_curr
```

**Parameters:**
*   **Prediction Model:** Constant (previous value) is used to exploit temporal coherence [S1].
*   **Bit-depth:** Can be reduced if the residual range is small, as the distribution of delta values will be non-uniform and often does not use the full data range, allowing variable-length coding [S1].

**Edge Cases and Pitfalls:**
*   **Error Accumulation:** Delta encoding is an open-loop prediction if only deltas are stored [G]. Closed-loop reconstruction is required to prevent error accumulation across time steps [G].
*   **Random Access Dependency:** Reconstruction requires the previous frame [S1]. If the previous frame is lost or corrupted, the current frame cannot be reconstructed [G].
*   **Sequential Decoding:** Delta encoding prevents jumping directly to a certain time step because all previous time steps must be read to reconstruct the data [S1]. This can be resolved by saving absolute values in addition to delta values and loading them on demand, at the cost of increased storage [S1].
*   **Access Latency:** Decompressing the whole dataset is required for any data access, which limits practical use in applications requiring efficient queries or traversals, such as real-time visualization [S2, unofficial].

## Subtopics

### [Heightfield Compression with Block-Based Delta Encoding](1116-heightfield-compression-with-block-based-delta-encoding.md)
This method compresses heightfields by partitioning them into equal-sized blocks, where each block is encoded relative to its minimum height value using a reduced bit-depth for the differences. It solves the primary limitation of standard delta encoding—where accessing any single value requires decompressing the entire dataset—by enabling random access with only two reads: one for the block header and one for the block's data.

### [Differences-based Compression](5723-differences-based-compression.md)
Differences-based Compression is a value compression method that stores quantized differences relative to a block base value, expanding them to 16-bit integers during decompression to reconstruct final data. It distinguishes itself from sibling methods by utilizing pre-computed shift patterns to handle variable bit-depths efficiently during SIMD-based decompression, avoiding runtime bit-manipulation overhead.

### Parallelogram Prediction with Diamond Residuals
This variant is used for lossless compression of height fields using linear prediction [S3]. Height values are uniformly quantized to 16 bits [S3]. Parallelogram prediction is used for the z-component (height) [S3]. Vertices are traversed in diagonal rows [S3]. The first three vertices of the first triangle are stored uncompressed [S3]. Subsequent vertices are predicted using a diamond configuration to maximize the number of configurations in which the parallelogram is square, ensuring that the vertices involved in the predictor are as close as possible in the domain [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Requires storage for the reference frame (previous time step) and the delta frame [G]. If keyframes are stored for random access, memory usage increases [S1].
*   **Measured Performance:** Provides good results for data with high temporal coherence, such as heightfields where values vary progressively [S2, unofficial]. Unchanged regions result in zero deltas, which compress very well with entropy coding [S1].
*   **Strengths:** Simple to implement (trivial on GPU/CUDA kernels); effective for data with high temporal coherence; enables efficient compression of unchanged regions [S1].
*   **Limitations:** Prevents random access to time steps without keyframes; requires sequential decoding for full reconstruction [S1].
*   **When to use:** Time-varying volume data with high temporal coherence (e.g., simulation data, heightfields) [S1][S2, unofficial].
*   **When not to use:** Data requiring random access to arbitrary time steps without storing keyframes; data with low temporal coherence [S1][S2, unofficial].

## Background
Delta encoding, also known as Differential Pulse-Code Modulation (DPCM), has been used in various forms for compression of audio, image, and video data [G]. In the context of volume rendering, it was applied to time-varying volume data to exploit temporal coherence [S1]. The method was highlighted in works such as [AABY06] and [FBS07] for predicting voxel values and storing the error [S1]. It is also used in heightfield compression, where its simplicity and effectiveness for progressively varying data are noted [S2, unofficial]. The parallelogram prediction variant is used in terrain compression [S3].

## Sources
[S1] A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data, https://doi.org/10.2312/vg/vg10/109-116, fetched 2026-10-26
[S2] QuadStack: An Efficient Representation and Direct Rendering of Layered Datasets | DCGI, https://dcgi.fel.cvut.cz/publications/2021/graciano-tvcg-quadstack/, fetched 2026-10-29 (unofficial)
[S3] On-the-fly decompression and rendering of multiresolution terrain, https://doi.org/10.1145/1730804.1730815, fetched 2026-11-01
