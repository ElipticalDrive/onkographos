# NeRF with Time Parameter

Also called: NeRF + time, NeRF with Time Parameter Baseline, Time-NeRF

## Overview
This method adapts the static Neural Radiance Field (NeRF) architecture [Parent](3065-nerf-hyperparameters.md) to model dynamic scenes by adding a time parameter to the model inputs [S1]. It addresses the limitation of standard NeRF, which assumes static scenes and cannot represent time-varying geometry and appearance [S1]. It sets itself apart from siblings like [Gear-NeRF](13848-gear-nerf.md) or [ST-NeRF](18515-st-nerf.md) by using the simplest possible modification: a direct concatenation of a positional-encoded time coordinate to the spatial input, without auxiliary latent codes, graph structures, or warping fields [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A query tuple $(\mathbf{x}, t, \mathbf{d})$, where $\mathbf{x} \in \mathbb{R}^3$ is the 3D spatial position, $t \in \mathbb{R}$ is the time coordinate, and $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction [S1].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and view-dependent color $\mathbf{c} \in \mathbb{R}^3$ [G].

**Data Structures:**
The model retains the standard multi-layer perceptron (MLP) architecture of the baseline NeRF [Parent](3065-nerf-hyperparameters.md) [G]. The input vector to the first layer is constructed by concatenating the positional encoding of the spatial coordinates and the time parameter [S1].

**Steps:**
1.  **Positional Encoding of Time:** Compute the positional encoding for the time scalar $t$ [S1]. Let $\gamma_t(t)$ be the positional encoding function applied to $t$ [G].
2.  **Input Concatenation:** Concatenate $\gamma_t(t)$ with the positional encoding of the spatial coordinates $\gamma_x(\mathbf{x})$ to form the augmented spatial-temporal input vector:
    $$ \mathbf{v} = [\gamma_x(\mathbf{x}); \gamma_t(t)] $$
    where $[\cdot; \cdot]$ denotes concatenation [S1].
3.  **Network Forward Pass:** Pass $\mathbf{v}$ through the spatial branch of the NeRF MLP to compute intermediate features [G]. These features are then combined with the view direction $\mathbf{d}$ (typically via concatenation and further MLP layers) to predict density $\sigma$ and color $\mathbf{c}$ [G].
4.  **Rendering:** Render the image using standard volume rendering integration along rays, sampling points at various times $t$ corresponding to the input frames [G].

**Parameters:**
*   **Training Configuration:** Train using the configuration reported for NeRF's real forward-facing experiments [S1].
*   **Time Encoding:** Standard positional encoding is used for $t$, identical in structure to $\gamma_x$ [S1].

**Edge Cases and Pitfalls:**
*   **Blurriness:** The method suffers from blurry predictions and lacks detail compared to more complex dynamic methods [S1].
*   **Dynamic Reasoning:** It fails to reason about scene dynamics explicitly, relying solely on the MLP's capacity to interpolate between time steps [S1].
*   **Ghosting:** While improved over vanilla NeRF, it may still exhibit artifacts if the time resolution is insufficient or if the scene motion is complex [S1].

## Subtopics

### Temporal Compression of NeRF Models
A compression strategy for sequences of NeRF models that exploits temporal redundancy by treating the first model as a key-frame and compressing only the deltas between successive models [S2].
*   **Definition:** Exploits the similarity between neighboring NeRF models in a sequence [S2].
*   **Training Strategy:** Initialize the NeRF for the first frame from scratch [S2]. For subsequent frames, initialize the new NeRF based on the previous frame's trained NeRF weights to encourage temporal redundancy and save training time [S2].
*   **Compression Step:** Calculate the delta between the current frame's NeRF weights and the previous frame's NeRF weights [S2]. Apply exponent-based quantization and Huffman coding to these deltas [S2].
*   **Decoding:** To restore a model, accumulate the decoded deltas to the reference model (the previous frame's model) [S2].

## Operating characteristics
*   **Performance:** Improves quality over vanilla NeRF on dynamic scenes but yields lower metrics (PSNR, SSIM) and higher error (LPIPS, tOF, tLP) compared to methods designed specifically for dynamics, such as Neural Scene Graphs [S1].
*   **Strengths:** Simple to implement; requires no changes to the core NeRF architecture other than input augmentation [G].
*   **Limitations:** Lacks detail; produces blurry predictions; cannot explicitly model or reason about scene dynamics [S1].
*   **When to use:** As a baseline for dynamic NeRF research or when computational resources for complex dynamic models are unavailable [G].
*   **When not to use:** When high-fidelity reconstruction of complex motion is required [G].

## Background
Originated as a baseline modification to demonstrate the limitations of simple input augmentation for dynamic scenes [S1]. The approach was evaluated on the KITTI dataset to show that while adding a time parameter helps, it is insufficient for complex dynamic scenes compared to graph-based or warping-based methods [S1]. The concept of temporal redundancy in NeRF sequences was further explored in the context of volumetric video compression [S2].

## Sources
[S1] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
[S2] Volumetric Video Compression Through Neural-based Representation, https://doi.org/10.1145/3652212.3652220, fetched 2026-11-05
