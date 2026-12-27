# (2+1)D CNN Radiance Decoder

Also called: 2+1D Convolutional Decoder, Factorized CNN Decoder

## Overview
The (2+1)D CNN Radiance Decoder is a factorized convolutional neural network that predicts the radiance field from a target view frustum volume by applying 2D spatial convolutions followed by 1D depth convolutions [S1]. It solves the problem of efficiently modeling spatial and depth context in multi-view synthesis, balancing the high parameter count of full 3D CNNs and the limited context modeling of MLPs or Ray Transformers [S1]. It sets itself apart from its siblings by explicitly separating spatial and depth processing to reduce parameters by over 50% while maintaining or improving structural sharpness compared to full 3D convolutions [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A target view frustum volume representing the scene geometry and appearance from the reference views [S1].
- **Output:** Predicted radiance field values (color and opacity) for the target view [S1].

**Data Structures:**
The model is a factorized convolutional neural network that applies 2D spatial convolutions followed by 1D depth convolutions [S1].

**Parameters:**
- **Total Parameters:** 10.4 million [S1].

**Steps:**
1. Apply 2D spatial convolutions to the input volume to capture spatial context within each depth slice [S1].
2. Apply 1D depth convolutions along the depth dimension to model context across the frustum depth [S1].
3. Output the final radiance field values [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_2_plus_1d_cnn_decoder(input_volume):
    # input_volume: tensor of shape (batch, channels, depth, height, width)
    # Step 1: Apply 2D spatial convolutions to capture spatial context within each depth slice [S1]
    # [G] Apply stacked Conv2d operations along height and width dimensions
    spatial_features = input_volume
    # Step 2: Apply 1D depth convolutions to model context across the frustum depth [S1]
    # [G] Apply stacked Conv1d operations along the depth dimension
    depth_features = spatial_features
    # Step 3: Output prediction for radiance field values [S1]
    # [G] Apply final output layer to predict color and opacity
    radiance_field = depth_features
    return radiance_field
```

## Subtopics

### [Convolutional Decoder with Ray-Patch Querying](20029-convolutional-decoder-with-ray-patch-querying.md)
The Convolutional Decoder with Ray-Patch Querying is a multi-scale upsampling architecture that generates final image outputs from latent feature representations by integrating Ray-Patch querying. It sets itself apart from its sibling [(2+1)D CNN Radiance Decoder](13823-2-1-d-cnn-radiance-decoder.md) by employing a fixed nearest-neighbour interpolation combined with convolutional blocks and batch normalization, rather than learned up-sampling or attention-based upsamplers.

### Implicit Decoder Architecture
A convolutional network that outputs a full-resolution 2D map corresponding to the camera index [S2]. It concatenates the normalized scalar input index to the CoorDConv layer in the first layer of the decoder, followed by a series of convolutional and upsampling layers using bi-linear interpolation until the desired output resolution is reached [S2]. The number of parameters is controlled using a scalar capacity factor multiplied to a preset of each layer, e.g., $[2c, 4c, 8c]$ where $c$ is the capacity factor [S2]. Depth decoder capacity factors are 10 for 2 inputs, 15 for 3 inputs, and 18 for 4 inputs; opacity decoder capacity factors are 6 for 2 inputs, 10 for 3 inputs, and 12 for 4 inputs [S2].

## Operating characteristics
- **Time and Memory Complexity:** The model uses 10.4M parameters, which is more than 50% fewer than the full 3D CNN (16.6M) [S1].
- **Measured Performance:** Produces similar performance to the full 3D CNN but with significantly fewer parameters [S1]. Consistently outperforms Ray Transformer and MLP [S1].
- **Scaling:** Not given in the sources.
- **Strengths:** Produces sharper structures than Ray Transformer and MLP, and maintains similar performance to full 3D CNN while using 50% fewer parameters [S1].
- **Limitations:** Not given in the sources.
- **When to use:** When efficient modeling of spatial and depth context is required and parameter efficiency is prioritized over the marginal gains of a full 3D CNN [S1].
- **When not:** Not given in the sources.

## Background
The (2+1)D CNN Radiance Decoder was introduced in the MuRF: Multi-Baseline Radiance Fields paper [S1]. It was chosen over a full 3D CNN due to its parameter efficiency (10.4M vs 16.6M) while maintaining similar performance and producing sharper structures than Ray Transformer and MLP [S1].

## Sources
[S1] MuRF: Multi-Baseline Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.01894, fetched 2026-10-27
[S2] CoherentGS: Sparse Novel View Synthesis with Coherent 3D Gaussians, https://doi.org/10.1007/978-3-031-73404-5_2, fetched 2026-10-27
