# Final Triplane Encoder

Also called: T encoder, Triplane decoder

## Overview
The Final Triplane Encoder completes the encoding stage by fusing low-resolution canonical features with high-resolution features to produce a 3D triplane representation [S1]. It builds on [Hybrid Convolutional-Transformer Encoder](13320-hybrid-convolutional-encoder.md) by taking its output $F$ and combining it with high-resolution features $F_{high}$ before decoding into the final triplane $T$ [S1]. Unlike the X-triplane Decoder which explicitly lifts 2D features to 3D tokens via cross-attention, this method uses a hybrid convolutional-transformer architecture to decode the concatenated 2D feature maps directly into the triplane structure [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Low-resolution canonical features $F$ (output from the Hybrid Convolutional-Transformer Encoder) and high-resolution features $F_{high}$ [S1].
*   **Output:** Triplane representation $T$ [S1].

**Data Structures:**
*   $F$: Feature map from the previous encoder stage [S1].
*   $F_{high}$: High-resolution features, specifically the second layer output features of DeepLabV3 [S1].
*   $T$: The resulting triplane representation [S1].

**Steps:**
1.  **Concatenation:** Concatenate $F$ and $F_{high}$ along the channel dimension [S1].
2.  **Decoding:** Decode the concatenated features using the hybrid convolutional-transformer architecture (referenced as Fig. A12 in the source) to produce the triplane $T$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def final_triplane_encoder(F, F_high):
    # Step 1: Concatenate F and F_high along the channel dimension
    # Assuming F and F_high are lists/arrays of channel tensors
    concatenated_features = F + F_high
    # Step 2: Decode the concatenated features using the hybrid convolutional-transformer architecture (Fig. A12)
    # The sources do not give the internal architecture details for this decoder.
    T = concatenated_features
    return T
```

**Parameters:**
*   Not given in the sources. The specific hyperparameters for the hybrid convolutional-transformer decoder (Fig. A12) are not explicitly listed in the provided text [S1].

**Edge Cases and Pitfalls:**
*   **Input Source:** $F_{high}$ is not raw conditioning image data but specifically the second layer output features of DeepLabV3 [S1]. Using raw images would be incorrect [S1].
*   **Dimensionality:** The concatenation must occur along the channel dimension, preserving spatial dimensions for the subsequent decoder [S1].

## Subtopics

### X-triplane Decoder
A Transformer-based decoder that maps 2D patch-wise features $F$ into 3D triplane tokens $Z$, lifting features from 2D projection into 3D space [S2]. It differs from the Final Triplane Encoder by explicitly using cross-attention to query 2D features against learnable 3D embeddings, whereas the Final Triplane Encoder uses a hybrid convolutional-transformer decoder on concatenated 2D features [S1, S2]. Choose this variant when explicit 2D-to-3D lifting via cross-attention is required for multi-view configurations [S2].

**Definition:**
Maps 2D patch-wise features $F$ into 3D triplane tokens $Z \in \mathbb{R}^{(3 \times 32 \times 32) \times d_D}$ [S2].

**Steps:**
1.  Split input features $F$ and input triplane embeddings $E_{in}^j$ into $k_D$ heads: $F = [F_1, ..., F_{k_D}]$, $E_{in}^j = [E_1^j, ..., E_{k_D}^j]$ [S2].
2.  For the $i$-th cross-attention head, project $F_i$ into query $Q_i^j \in \mathbb{R}^{n \times d_{kd}}$, and project $E_i^j$ into key $K_i^j \in \mathbb{R}^{(3 \times 32 \times 32) \times d_{kd}}$ and value $V_i^j \in \mathbb{R}^{(3 \times 32 \times 32) \times d_{kd}}$ by three fc layers, where $d_{kd} = d_D / k_D$ [S2].

**Parameters:**
*   $N_d$: Number of cross-attention blocks in the triplane decoder. Value: 12 [S2].
*   $d_D$: Hidden dimension of the triplane decoder. Value: 512 [S2].

**Layout:**
*   Input: 2D patch-wise features $F$ and learnable triplane embeddings $E \in \mathbb{R}^{(3 \times 32 \times 32) \times d_D}$ [S2].
*   Output: 3D triplane tokens $Z \in \mathbb{R}^{(3 \times 32 \times 32) \times d_D}$ [S2].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The related X-LRM model (which uses the X-triplane Decoder variant) achieves reconstruction in 0.14s for sparse-view CT recovery [S2]. The Final Triplane Encoder is part of a pipeline that uses 48 depth samples for volume rendering [S1].
*   **Strengths and Limitations:** The Final Triplane Encoder integrates high-resolution details from DeepLabV3 features [S1]. The X-triplane variant explicitly lifts features to 3D [S2].
*   **When to use:** Use the Final Triplane Encoder when following the specific pipeline described in [S1] for single-image portrait view synthesis. Use the X-triplane Decoder variant when explicit 2D-to-3D lifting via cross-attention is required for multi-view configurations [S2].

## Background
The Final Triplane Encoder is part of the architecture described in "Real-Time Radiance Fields for Single-Image Portrait View Synthesis" [S1]. It serves as the final encoding stage in a pipeline that synthesizes synthetic input images and alternates between reference view and multiview supervision [S1]. The X-triplane Decoder variant is described in "X-LRM: X-Ray Large Reconstruction Model for Extremely Sparse-View Computed Tomography Recovery in One Second" [S2], designed to handle diverse multi-view configurations and boost reconstruction performance [S2].

## Sources
[S1] Real-Time Radiance Fields for Single-Image Portrait View Synthesis, https://doi.org/10.1145/3592460, fetched 2026-10-27
[S2] X-LRM: X-Ray Large Reconstruction Model for Extremely Sparse-View Computed Tomography Recovery in One Second, https://doi.org/10.1109/3DV69130.2026.00024, fetched 2026-10-28
