# Neural Radiance Caching

Also called: NRC, Neural Surface Cache, Neural Radiance Cache, NRC / NVIDIA

## Overview
Neural Radiance Caching (NRC) is a neural rendering technique that predicts photorealistic pixel colors from per-pixel feature buffers containing world-space positions and auxiliary features [S2, unofficial]. It solves the real-time global illumination problem by continuously overfitting a neural network to the current lighting and geometry using sparse light paths spawned from the camera view [S2, unofficial]. Unlike sibling methods that may require scene-specific retraining or lack dynamic support, NRC processes each pixel independently, allowing feature buffers to be treated as per-pixel feature vectors [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Per-pixel feature buffers containing the world-space position $\mathbf{x}$ and additional auxiliary encoded dimensions (e.g., view direction) [S2, unofficial].
*   **Output:** Predicted photorealistic pixel color (RGB) [S2, unofficial].

**Data Structures:**
*   **Feature Buffer:** A per-pixel array storing the concatenated encoded position and auxiliary features [S2, unofficial].
*   **Multi-resolution Hash Encoding:** A data structure mapping input coordinates to feature vectors across multiple grid resolutions [S2, unofficial][S1]. The encoding uses the same representational capacity as Neural Irradiance Volume (NIV) [S1].
*   **MLP:** A non-convolutional network processing each pixel independently [S2, unofficial].

**Parameters:**
*   **MLP Architecture:** 2 hidden layers with 64 neurons each [S2, unofficial].
*   **Training Budget:** 1 millisecond per frame to support animated content [S2, unofficial].
*   **Encoding:** Multi-resolution hash encoding [MESK22] [S1][S2, unofficial].

**Steps:**
1.  **Feature Buffer Construction:** For each pixel, retrieve the world-space position $\mathbf{x}$ and any additional auxiliary features (e.g., view direction) [S2, unofficial].
2.  **Position Encoding:** Encode the world-space position $\mathbf{x}$ using multi-resolution hash encoding [S2, unofficial].
3.  **Feature Concatenation:** Encode the auxiliary features using the same encoding scheme as Müller et al. [2021] and concatenate them with the encoded position [S2, unofficial].
4.  **MLP Inference:** Feed the concatenated vector into the MLP to predict the pixel color [S2, unofficial].
5.  **Online Training:** Continuously update the MLP using sparse light paths spawned from the camera view, adhering to the 1 ms per frame training budget [S2, unofficial].

**Formulas:**
The color prediction follows the standard MLP forward pass:
$$C = \text{MLP}(\text{Encode}(\mathbf{x}) \oplus \text{Encode}(\mathbf{f}))$$
where $C$ is the predicted color, $\mathbf{x}$ is the world-space position, $\mathbf{f}$ represents auxiliary features, $\text{Encode}(\cdot)$ denotes the multi-resolution hash encoding for position and the Müller et al. [2021] encoding for auxiliary features, and $\oplus$ denotes vector concatenation [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate(vectors):
    """Concatenate a list of 1D vectors into a single 1D vector."""
    result = []
    for v in vectors:
        result.extend(v)
    return result

def neural_radiance_caching_pixel(x_world, aux_features, mlp, hash_encoder, aux_encoder):
    """
    Predicts color for a single pixel using Neural Radiance Caching.
    
    Args:
        x_world: World-space 3D position vector.
        aux_features: List of auxiliary feature vectors (e.g., view direction).
        mlp: The trained MLP model.
        hash_encoder: Multi-resolution hash encoder instance.
        aux_encoder: Encoder instance matching Müller et al. [2021] for auxiliary features.
        
    Returns:
        Predicted RGB color.
    """
    # Step 2: Encode position
    encoded_pos = hash_encoder.encode(x_world)
    
    # Step 3: Encode auxiliary features and concatenate
    # The exact auxiliary encoding follows Müller et al. [2021] [S2, unofficial]
    encoded_aux = [aux_encoder.encode(feat) for feat in aux_features]
    input_vector = concatenate([encoded_pos] + encoded_aux)
    
    # Step 4: MLP Inference
    color = mlp.forward(input_vector)
    
    return color

# Step 5 is handled externally by the renderer's online training loop,
# which backpropagates the pixel loss against the MLP and hash encoder
# within the 1 ms per frame budget [S2, unofficial].
```

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Hash collisions cause microstructure artifacts at the finest grid resolution, which do not disappear with longer training times [S2, unofficial].
*   **Model Capacity:** Increasing the MLP capacity reduces bias but does not significantly improve quality because variance is the dominant error source in related deferred variants [S1].
*   **Training Budget:** The 1 ms per frame constraint requires efficient encoding and small network sizes to maintain real-time performance [S2, unofficial].
*   **Dynamic Objects:** The method cannot directly shade objects not part of the training domain (static scene only) [S1]. For unseen dynamic objects, ray tracing is required to defer shading computations to trained static surface locations, which increases variance proportional to the deferred path depth and requires a denoiser [S1].

## Operating characteristics
*   **Time Complexity:** Runtime overhead is approximately 0.7 ms at 1920x1080 resolution, including both training and inference costs [S2, unofficial].
*   **Memory Complexity:** Uses 2 or 4 grid levels, consuming 0.16 to 1.20 MB of memory [S1].
*   **Measured Performance:** Achieves 133 FPS with multi-resolution hash encoding versus 147 FPS with triangle wave encoding at 1920x1080 resolution [S2, unofficial].
*   **Strengths:** Real-time performance, online adaptability to dynamic scenes, and high quality for static scenes [S1][S2, unofficial].
*   **Limitations:** Hash collisions produce persistent microstructure artifacts, the method requires careful budget management to stay within the 1 ms training limit, and handling unseen dynamic objects introduces ray-tracing and denoising overheads of 5-10 ms per frame [S1][S2, unofficial].
*   **When to Use:** Suitable for real-time rendering of scenes with static geometry and dynamic objects where online adaptation is needed [S1][S2, unofficial].
*   **When Not to Use:** Not suitable for scenes where hash collision artifacts are unacceptable, or where the overhead of ray-tracing and denoising for unseen dynamic objects is prohibitive [S1][S2, unofficial].

## Background
Neural Radiance Caching was introduced by Müller et al. in 2021 [S2, unofficial]. It builds on the concept of neural surface caches but adapts it for real-time rendering with online learning [S1][S2, unofficial]. The method was later augmented with multi-resolution hash encoding [MESK22] to improve quality and performance [S1][S2, unofficial]. It is used in real-time rendering applications, particularly within the instant neural graphics primitives framework [S2, unofficial], and is being integrated into Unreal Engine 5, potentially replacing existing techniques like SVOGI or VPL [S3, unofficial].

## Sources
[S1] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
[S2] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S3] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
