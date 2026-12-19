# Delta Encoding

Also called: Differential pulse-code modulation, Heightfield Compression

## Overview
Delta Encoding is a predictive compression method for time-varying volume data that exploits temporal coherence by assuming voxel values remain constant between time steps, storing only the difference (residual) between the current and previous values [S1]. It distinguishes itself from sibling methods like [MPEG-like Time-Variant Encoding](13596-mpeg-like-time-variant-encoding.md) by using a simple zero-order predictor (identity) rather than motion vectors or transform-domain residuals, making it computationally trivial to implement but strictly sequential in decoding [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of volume datasets $V_t$ at time steps $t=0, 1, \dots, T$ [S1].
*   **Output:** Raw voxel values for $t=0$, and a compressed stream of delta values $\Delta_t$ for $t > 0$ [S1].

**Data Structures:**
The data is organized into bricks or blocks for efficient entropy coding [S1]. For each brick at time $t$, the output consists of the raw voxel values for $t=0$, followed by a stream of integer differences $\Delta = V_{actual} - V_{pred}$ for subsequent steps [S1].

**Steps:**
1.  **Prediction:** For each voxel in the current time step $t$, predict the value $V_{pred}$ to be equal to the value at the previous time step $t-1$ [S1].
    $$ V_{pred}(x,y,z,t) = V_{reconstructed}(x,y,z,t-1) $$
    Where $V_{reconstructed}$ is the value available to the decoder [G]. In a closed-loop system, the decoder must reconstruct the value before using it for the next prediction to prevent error accumulation [G].
2.  **Residual Calculation:** Compute the delta value $\Delta$ for each voxel [S1].
    $$ \Delta(x,y,z,t) = V_{actual}(x,y,z,t) - V_{pred}(x,y,z,t) $$
3.  **Storage:** Store $\Delta$ [S1]. If the region is unchanged, $\Delta = 0$ [S1]. These zeros form uniform structures that are highly compressible by variable-length coding (e.g., Huffman or Arithmetic coding) [S1].
4.  **Decompression (GPU/CPU):** To reconstruct $V_{actual}$, add the decoded $\Delta$ to the previously reconstructed value [S1].
    $$ V_{reconstructed}(x,y,z,t) = V_{reconstructed}(x,y,z,t-1) + \Delta(x,y,z,t) $$
    On the GPU, this is implemented by reading the existing value in the volume texture/buffer and adding the delta, rather than overwriting it [S1].

**Parameters:**
*   **Bit Depth:** The delta values typically do not use the full data range of the original values, allowing for reduced bit-depth storage or more efficient entropy coding [S1].
*   **Random Access Support:** To allow jumping to arbitrary time steps, absolute values can be stored at keyframes alongside deltas, which increases storage requirements [S1].

**Edge Cases and Pitfalls:**
*   **Sequential Dependency:** Delta encoding prevents jumping directly to a certain time step because all previous time steps must be read to reconstruct the data [S1].
*   **Error Accumulation:** In lossy contexts or if the decoder state diverges, errors can accumulate [G]. A closed-loop decoder is required [G].
*   **Precision:** If the original data is floating-point, deltas must be computed and stored with sufficient precision to avoid quantization artifacts that break the additive reconstruction [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_delta(volume_t, volume_prev):
    """Encode current volume relative to previous reconstructed volume."""
    deltas = []
    for x, y, z in volume_t.coordinates:
        v_actual = volume_t[x, y, z]
        v_pred = volume_prev[x, y, z]
        delta = v_actual - v_pred
        deltas.append(delta)
    return deltas

def decode_delta(deltas, volume_prev):
    """Reconstruct current volume by adding deltas to previous reconstructed volume."""
    volume_curr = {}
    for i, (x, y, z) in enumerate(volume_prev.coordinates):
        v_pred = volume_prev[x, y, z]
        delta = deltas[i]
        v_reconstructed = v_pred + delta
        volume_curr[x, y, z] = v_reconstructed
    return volume_curr
```

## Subtopics

### [Heightfield Compression with Block-Based Delta Encoding](1116-heightfield-compression-with-block-based-delta-encoding.md)
This method compresses heightfields by partitioning them into equal-sized blocks, where each block is encoded relative to its minimum height value using a reduced bit-depth for the differences. It solves the primary limitation of standard delta encoding—where accessing any single value requires decompressing the entire dataset—by enabling random access with only two reads: one for the block header and one for the block's data.

### [Differences-based Compression](5723-differences-based-compression.md)
Differences-based Compression is a value compression method that stores quantized differences relative to a block base value, expanding them to 16-bit integers during decompression to reconstruct final data. It distinguishes itself from sibling methods by utilizing pre-computed shift patterns to handle variable bit-depths efficiently during SIMD-based decompression, avoiding runtime bit-manipulation overhead.

### Parallelogram Prediction with Diamond Residuals
This variant uses linear prediction for height fields, specifically parallelogram prediction for the z-component, with vertices traversed in diagonal rows [S3]. The first three vertices of the first triangle are stored uncompressed [S3]. Subsequent vertices are predicted using parallelogram prediction, with traversal chosen to maximize square parallelogram configurations, ensuring predictor vertices are as close as possible in the domain [S3].

## Operating characteristics
*   **Time Complexity:** Encoding and decoding are $O(N)$ per time step, where $N$ is the number of voxels [S1]. The operation is extremely lightweight, requiring only addition and subtraction [S1].
*   **Memory Complexity:** $O(N)$ for the delta stream [S1]. If keyframes are used for random access, memory usage increases due to the additional storage of absolute values [S1].
*   **Performance:** Highly efficient for data with high temporal coherence [S1]. Compression effectiveness relies on temporal coherence; when changes are not random, the error data exhibits uniform structures that compress efficiently [S1].
*   **Strengths:** Simple implementation; excellent compression ratios for static or slowly evolving regions; GPU-friendly due to coalesced memory access patterns during addition [S1].
*   **Limitations:** No random access to time steps without keyframes; not suitable for highly dynamic or chaotic data [S1].

## Background
Delta Encoding, also known as Differential Pulse-Code Modulation (DPCM), is a classic technique in signal processing applied to volume rendering to exploit temporal coherence [S1]. It was notably used in GPU-supported lossless compression schemes for time-varying volume data, where it was implemented trivially by adding deltas to existing volume textures [S1]. The method is also applied in heightfield compression, such as in QuadStack, where it provides good results because height values usually vary progressively [S2, unofficial].

## Sources
[S1] A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data, https://doi.org/10.2312/vg/vg10/109-116, fetched 2026-10-26
[S2] QuadStack: An Efficient Representation and Direct Rendering of Layered Datasets | DCGI, https://dcgi.fel.cvut.cz/publications/2021/graciano-tvcg-quadstack/, fetched 2026-10-29 (unofficial)
[S3] On-the-fly decompression and rendering of multiresolution terrain, https://doi.org/10.1145/1730804.1730815, fetched 2026-11-01
