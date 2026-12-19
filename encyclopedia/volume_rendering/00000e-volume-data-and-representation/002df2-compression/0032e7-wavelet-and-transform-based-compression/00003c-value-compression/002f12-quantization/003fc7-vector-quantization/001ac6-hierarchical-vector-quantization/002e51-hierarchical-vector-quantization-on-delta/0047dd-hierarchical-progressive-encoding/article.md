# Hierarchical Progressive Encoding

Also called: HPC Encoding, Multi-resolution Residual Encoding

## Overview
Hierarchical Progressive Encoding (HPC) is a compression method for dynamic volumetric video that reduces temporal redundancy by encoding feature grids as residuals relative to previous frames across multiple resolution levels [S1]. It differs from static volume rendering compression by utilizing temporal coherence within Groups of Features (GoFs) and from sibling methods by processing residuals at each resolution level through separate entropy encoders to preserve unique statistical properties [S1]. This approach enables scalable streaming, allowing reconstruction at varying levels of detail based on available bandwidth [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of dynamic volumetric video frames, represented as feature grids $F$ [S1].
*   **Output:** A compressed bitstream $B$ containing entropy-coded residuals and metadata [S1].

**Data Structures:**
*   **Feature Grids:** The large feature grid $F$ is decomposed into $L$ resolution levels: $F = \{F_l \mid l \in [1, L]\}$ [S1]. Higher index $l$ corresponds to higher resolution and finer detail [S1].
*   **Residual Grids:** $R_t$ represents the residual grid for frame $t$ [S1, S2].
*   **Bitstream:** $B_t = \{B_{tl} \mid l \in [1, L]\}$, where $B_{tl}$ is the bitstream for level $l$ of frame $t$ [S1].

**Parameters:**
*   $L$: Number of resolution levels. In experimental setups, $L=6$ [S1].
*   $q$: Quantization parameter. Multiplying residuals by $q$ expands the data range to enhance quantization precision. Adjusting $q$ trades off between reconstruction quality and model storage [S1].
*   $N$: Number of frames in a Group of Features (GoF) [S1].

**Steps:**
1.  **Segmentation:** Divide the video sequence into GoFs of $N$ frames [S1].
2.  **Reference Frame (First Frame of GoF):** For the first frame $t$ in a GoF, store the full $L$-level feature grid as the reference [S1]. No residual encoding is performed for this frame's data; it serves as the base for subsequent P-frames [S1].
3.  **Residual Calculation:** For subsequent frames $t$ in the GoF, compute the residual grid $R_t$ relative to the reconstructed previous frame $\hat{F}_{t-1}$ [S1, S2]. At each resolution level $l$:
    $$R_{tl} = F_{tl} - \hat{F}_{t-1,l}$$
    The full frame is reconstructed as $F_t = \{F_{l,t-1} + R_{l,t} \mid l \in [1, L]\}$ [S1].
4.  **Quantization and Offset Adjustment:** To facilitate compression into uint8 format, residuals are converted to non-negative values [S1]. The quantized residual at level $l$ for frame $t$ is calculated as [S1]:
    $$Q_{tl} = Q(q \cdot R_{tl}) - Q(q \cdot \min(R_{tl}))$$
    Where $Q(\cdot)$ is the quantization operation (rounding to nearest integer) [S1]. The term $Q(q \cdot \min(R_{tl}))$ shifts the data to be non-negative [S1].
5.  **Entropy Encoding:** Encode the quantized residuals at each level $l$ separately using a dedicated entropy encoder $E_l$ [S1]:
    $$B_{tl} = E_l(Q_{tl})$$
    Separate encoders are used because residuals at different resolutions have unique statistical properties [S1].
6.  **Buffer Update:** Store the reconstructed grid $\hat{F}_t$ into the decode buffer for the reconstruction of the next frame [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_progressive_encoding(feature_grids, L, q, N):
    """
    feature_grids: List of frames, each frame is a list of L resolution grids.
    L: Number of resolution levels.
    q: Quantization parameter.
    N: Frames per Group of Features (GoF).
    """
    bitstream = []
    prev_reconstructed = None  # Stores decoded grids for closed-loop prediction

    for t, frame_grids in enumerate(feature_grids):
        frame_in_gof = t % N
        level_output = []

        if frame_in_gof == 0:
            # First frame of GoF: store full L-level feature grid as reference [S1]
            # Sources do not specify exact I-frame entropy coding details [G]
            ref_bits = []
            for l in range(L):
                ref_bits.append(range_encode(frame_grids[l]))
            bitstream.append(ref_bits)
            prev_reconstructed = [grid.copy() for grid in frame_grids]
        else:
            for l in range(L):
                # Calculate residual relative to previous reconstructed frame [S1, S2]
                residual = frame_grids[l] - prev_reconstructed[l]

                # Find minimum value for offset adjustment [S1]
                min_val = min(residual.flatten())

                # Quantize and shift to non-negative values for uint8 compression [S1]
                quantized = round(q * residual)
                offset = round(q * min_val)
                shifted = quantized - offset

                # Encode shifted residuals with level-specific entropy encoder [S1]
                bits = range_encode(shifted)

                # Pack metadata (min_val) with bitstream for decoder [G]
                level_output.append({'bits': bits, 'min_val': min_val})

            bitstream.append(level_output)

            # Closed-loop prediction: simulate decoding to update buffer [S2]
            decoded_residuals = []
            for l in range(L):
                meta = level_output[l]
                decoded_shifted = range_decode(meta['bits'])
                # Reverse offset and quantization: R_hat = (D(B_tl) + Q(q * min(R_tl))) / q [S1]
                decoded_residual = (decoded_shifted + round(q * meta['min_val'])) / q
                decoded_residuals.append(decoded_residual)

            # Update reconstructed grid for next frame [S2]
            prev_reconstructed = [
                prev_reconstructed[l] + decoded_residuals[l] for l in range(L)
            ]

    return bitstream

def range_encode(data):
    """Standard range encoder implementation [G]."""
    return data  # Placeholder for actual arithmetic/range coding logic

def range_decode(data):
    """Standard range decoder implementation [G]."""
    return data  # Placeholder for actual arithmetic/range coding logic
```

**Edge Cases and Pitfalls:**
*   **Precision:** Quantization parameter $q$ affects precision. Too low $q$ loses detail; too high $q$ increases bitrate [S1].
*   **Non-negative Conversion:** Residuals must be shifted to non-negative values for uint8 compression. The minimum value of the residual must be preserved and transmitted/known for correct decoding [S1].
*   **Drift:** Errors in decoding residuals can accumulate if not handled. The source mentions storing the *reconstructed* grid in the buffer, implying a closed-loop prediction to prevent drift [S2].

## Subtopics

### Inter Prediction-Based Dynamic Modeling
A dynamic modeling strategy that eliminates inter-frame redundancy by modeling P-frames as residuals relative to the previous frame's reconstruction, reducing bandwidth requirements for volumetric video [S2]. It differs from static compression by explicitly handling temporal redundancy in dynamic scenes [S2]. It is chosen when streaming dynamic volumetric video with limited bandwidth [S2]. It builds on the residual encoding concept by applying it to feature grids in a group structure (I-frames and P-frames) [S2]. Key details: The sequence is divided into groups where the first frame is an I-frame (modeled independently) and subsequent frames are P-frames (modeled as residuals) [S2]. For a P-frame, the reconstruction grid $\hat{G}_{t-1}$ is retrieved from the decoded buffer, and the residual grid $R_t$ is learned [S2]. The current frame representation is $G_t = \hat{G}_{t-1} + R_t$ [S2]. The reconstructed grid $\hat{G}_t$ is stored in the decode buffer for the next frame [S2]. Frames within the same group share the rendering MLP to reduce bitrate consumption [S2]. An $\mathcal{L}1$ regularization $\mathcal{L}_{reg} = \|R_t\|_1$ is applied to the magnitude of the residual grid to ensure temporal continuity and facilitate compression [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The DNA-Rendering dataset (2048×2448, 48 views) was used for testing [S1]. The framework allows for scalable quality adjustments [S1].
*   **Scaling:** The method supports progressive streaming by merging feature grids from lowest to highest resolution, allowing the scene to be presented at different levels of precision [S1].
*   **Strengths:** Reduces temporal redundancy in extended sequences, offers scalable quality adjustments, and tailors streaming experience to fluctuating network conditions [S1].
*   **Limitations:** Requires storing the full reference grid for the first frame of each GoF [S1].
*   **When to use:** Dynamic volumetric video streaming where bandwidth varies and temporal coherence exists [S1].

## Background
Hierarchical Progressive Encoding was introduced in the context of Neural Residual Radiance Fields (ReRF) for volumetric video compression [S1]. It addresses the inefficiency of transmitting entire radiance fields for each frame by leveraging temporal coherence [S1]. The method was proposed to solve the storage and streaming challenges of dynamic neural radiance fields [S1].

## Sources
[S1] HPC: Hierarchical Progressive Coding Framework for Volumetric Video, https://doi.org/10.1145/3664647.3681107, fetched 2026-10-28
[S2] Rate-aware Compression for NeRF-based Volumetric Video, https://doi.org/10.1145/3664647.3680970, fetched 2026-10-27
