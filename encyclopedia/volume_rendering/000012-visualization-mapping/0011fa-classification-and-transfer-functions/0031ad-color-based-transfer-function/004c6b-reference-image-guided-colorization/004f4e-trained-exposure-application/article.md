# Trained Exposure Application

Also called: Learned per-image color transform, Per-image color correction

## Overview
Trained Exposure Application applies a learned per-image 3x3 color transform and 3D bias vector to rendered RGB images to match training-time exposure conditions [S1, unofficial]. It builds on [Reference Image Guided Colorization](13231-reference-image-guided-colorization.md) by parameterizing specific color adjustments within a learned framework, unlike [Reinhard Tonemapping for Training](14950-reinhard-tonemapping-for-training.md) which uses a fixed mathematical pipeline [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Rendered RGB image tensor $I_{in}$ of shape $(3, H, W)$ and an exposure tensor $E$ retrieved by image name [S1, unofficial].
- Output: Corrected RGB image tensor $I_{out}$ of shape $(3, H, W)$ [S1, unofficial].

**Data Structures:**
- `exposure`: A tensor of shape $(4, 4)$ or similar [S1, unofficial].
  - `exposure[:3, :3]`: The $3 \times 3$ color transform matrix [S1, unofficial].
  - `exposure[:3, 3]`: The 3D bias vector [S1, unofficial].
  - Other elements are unused.

**Steps:**
1. Retrieve the exposure tensor $E$ using the image name associated with the rendered view [S1, unofficial].
2. Permute $I_{in}$ from $(3, H, W)$ to $(H, W, 3)$ to align with the matrix multiplication dimensions [S1, unofficial].
3. Multiply the permuted image by the $3 \times 3$ transform matrix $E_{3\times3}$ [S1, unofficial].
4. Add the 3D bias vector $E_{3}$ as a broadcasted scalar to each channel [S1, unofficial].
5. Permute the result back to $(3, H, W)$ [S1, unofficial].

**Formula:**
$$I_{out} = (I_{in} \cdot E_{3\times3})^T + E_{3}$$
Where:
- $I_{in}$ is the input image tensor of shape $(H, W, 3)$ after permutation [S1, unofficial].
- $E_{3\times3}$ is the $3 \times 3$ color transform matrix from $E[:3, :3]$ [S1, unofficial].
- $E_{3}$ is the 3D bias vector from $E[:3, 3]$ [S1, unofficial].
- The transpose $(\cdot)^T$ restores the channel-first dimension $(3, H, W)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trained_exposure_application(rendered_image, exposure):
    """
    Applies a learned per-image 3x3 color transform and 3D bias vector.
    
    Args:
        rendered_image: Array of shape (3, H, W).
        exposure: Array of shape (4, 4) or similar, containing the transform and bias.
        
    Returns:
        Array of shape (3, H, W).
    """
    H, W = len(rendered_image[0]), len(rendered_image[0][0])
    
    # Permute from (3, H, W) to (H, W, 3)
    img_hwc = [[[rendered_image[c][r][w] for c in range(3)] for w in range(W)] for r in range(H)]
    
    # Multiply by the 3x3 color transform matrix
    # exposure[:3, :3] is shape (3, 3)
    transformed = [[[sum(img_hwc[r][w][k] * exposure[k][c] for k in range(3)) for c in range(3)] for w in range(W)] for r in range(H)]
    
    # Add the 3D bias vector broadcasted across H and W
    # exposure[:3, 3] is shape (3,)
    corrected = [[[transformed[r][w][c] + exposure[c][3] for c in range(3)] for w in range(W)] for r in range(H)]
    
    # Permute back to (3, H, W)
    return [[[corrected[r][w][c] for r in range(H)] for w in range(W)] for c in range(3)]
```

**Parameters:**
- `exposure`: Learned or retrieved per-image parameters. Typical values depend on the training data distribution [G].

**Edge Cases and Pitfalls:**
- Requires exposure data to be stored and retrievable by image name [S1, unofficial].
- Permutation operations must match tensor dimensions exactly to avoid shape mismatches [S1, unofficial].
- If the exposure tensor is missing or malformed, the method will fail [G].

## Subtopics

### [ExpModel](14212-expmodel.md)
ExpModel is a conditional neural network that applies learned per-image color corrections to rendered RGB images to match training-time exposure conditions. It provides two distinct variants: a White Balance model that scales RGB channels by a temperature condition, and an Exposure model that applies a log-scale adjustment based on an exposure condition. It builds on [Trained Exposure Application](13959-trained-exposure-application.md) by parameterizing these specific color adjustments within a learned framework.

### [Reinhard Tonemapping for Training](14950-reinhard-tonemapping-for-training.md)
This method converts high-dynamic-range (HDR) linear radiance outputs from differentiable renderers into display-referred sRGB images suitable for neural network training. It prevents numerical instabilities and out-of-distribution inputs by compressing unbounded radiance values into a bounded, perceptually plausible range. Unlike [ExpModel](14212-expmodel.md), which applies a learned per-image color transform, this method uses a fixed mathematical pipeline to ensure consistent color representation and prevent saturation during learning.

### Color Correction Model
Learns per-camera bias and gain values to address intensity differences caused by different camera sensors responding differently to the same incident radiance [S2, unofficial]. Without correction, intensity differences are baked into the scene representation, causing the image to unnaturally brighten or darken from certain viewpoints [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(H \times W)$ for the matrix multiplication and addition [G].
- **Memory Complexity:** $O(H \times W)$ for the output tensor [G].
- **Strengths:** Allows the model to learn per-image color variations efficiently without baking them into the scene representation [S2, unofficial].
- **Limitations:** Requires pre-computed or learned exposure parameters for each image [S1, unofficial].
- **When to use:** When rendering images with varying exposure conditions that need to be normalized for training or consistency [S1, unofficial].

## Background
The method originates from the Improved-GS repository, which applies learned per-image color transforms to match training-time exposure conditions [S1, unofficial]. It is used in the context of differentiable rendering and neural radiance fields to handle intensity differences caused by different camera sensors [S2, unofficial]. Without such correction, intensity differences are baked into the scene representation, causing the image to unnaturally brighten or darken from certain viewpoints [S2, unofficial].

## Sources
[S1] Improved-GS, https://github.com/XiaoBin2001/Improved-GS, fetched 2026-10-27 (unofficial)
[S2] PVA: Pixel-aligned Volumetric Avatars, https://doi.org/10.48550/arxiv.2101.02697, fetched 2026-10-30 (unofficial)
