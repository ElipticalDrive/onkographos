# Trained Exposure Application

Also called: Learned per-image color transform, Per-image color correction

## Overview
Trained Exposure Application applies a learned per-image 3x3 color transform and 3D bias vector to rendered RGB images to match training-time exposure conditions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A rendered RGB image tensor $I_{in}$ of shape $(H, W, 3)$ and an exposure tensor $E$ retrieved by image name [S1, unofficial].
*   **Output:** A corrected RGB image tensor $I_{out}$ of shape $(3, H, W)$ [S1, unofficial].

**Data Structures:**
The exposure tensor $E$ is stored with a shape of $(4, 4)$ (or a similar structure where the first 3 rows/columns are relevant) [S1, unofficial].
*   $E[:3, :3]$: A $3 \times 3$ matrix representing the linear color transform [S1, unofficial].
*   $E[:3, 3]$: A 3D vector representing the additive bias [S1, unofficial].

**Steps:**
1.  Retrieve the exposure tensor $E$ using the unique identifier of the rendered image (e.g., `viewpoint_camera.image_name`) [S1, unofficial].
2.  Permute the input image $I_{in}$ from shape $(3, H, W)$ to $(H, W, 3)$ to facilitate matrix multiplication [S1, unofficial].
3.  Apply the linear color transform by multiplying the permuted image by the $3 \times 3$ matrix: $I_{temp} = I_{in}^{permuted} \cdot E[:3, :3]$ [S1, unofficial].
4.  Add the 3D bias vector $E[:3, 3]$ to $I_{temp}$, broadcasting the bias across the spatial dimensions $H$ and $W$ [S1, unofficial].
5.  Permute the result back to the original channel-first shape $(3, H, W)$ [S1, unofficial].

**Formula:**
$$I_{out} = (I_{in} \cdot E_{3\times3})^T + E_{3}$$
Where:
*   $I_{in}$ is the input image tensor of shape $(H, W, 3)$ [S1, unofficial].
*   $E_{3\times3}$ is the $3 \times 3$ color transform matrix extracted from the exposure tensor [S1, unofficial].
*   $E_{3}$ is the 3D bias vector extracted from the exposure tensor [S1, unofficial].
*   The transpose operation $(\cdot)^T$ denotes the permutation back to channel-first layout after the matrix multiplication and bias addition [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def trained_exposure_application(rendered_image: torch.Tensor, exposure: torch.Tensor) -> torch.Tensor:
    """
    Applies a learned per-image 3x3 color transform and 3D bias vector to the rendered RGB image.
    
    Args:
        rendered_image: Tensor of shape (3, H, W).
        exposure: Tensor of shape (4, 4) or similar, containing the color transform and bias.
        
    Returns:
        Corrected image tensor of shape (3, H, W).
    """
    # 1. Permute image to (H, W, 3) for matrix multiplication
    img_permuted = rendered_image.permute(1, 2, 0)
    
    # 2. Extract 3x3 color transform and 3D bias
    color_transform = exposure[:3, :3]
    bias = exposure[:3, 3]
    
    # 3. Apply color transform: (H, W, 3) @ (3, 3) -> (H, W, 3)
    transformed = torch.matmul(img_permuted, color_transform)
    
    # 4. Add bias: broadcast bias (3,) to (H, W, 3)
    corrected = transformed + bias
    
    # 5. Permute back to (3, H, W)
    result = corrected.permute(2, 0, 1)
    
    return result
```

**Parameters and Edge Cases:**
*   **Exposure Data:** Requires that exposure data is stored and retrievable by image name [S1, unofficial].
*   **Shape Mismatch:** Permutation operations must match tensor dimensions exactly; failure to do so results in shape mismatches during matrix multiplication or addition [S1, unofficial].
*   **Precision:** Standard floating-point precision is assumed for the matrix operations [G].

## Subtopics

### [ExpModel](14212-expmodel.md)
ExpModel is a conditional neural network that applies learned per-image color corrections to rendered RGB images to match training-time exposure conditions. It provides two distinct variants: a White Balance model that scales RGB channels by a temperature condition, and an Exposure model that applies a log-scale adjustment based on an exposure condition. It builds on [Trained Exposure Application](13959-trained-exposure-application.md) by parameterizing these specific color adjustments within a learned framework.

### [Reinhard Tonemapping for Training](14950-reinhard-tonemapping-for-training.md)
This method converts high-dynamic-range (HDR) linear radiance outputs from differentiable renderers into display-referred sRGB images suitable for neural network training. It prevents numerical instabilities and out-of-distribution inputs by compressing unbounded radiance values into a bounded, perceptually plausible range. Unlike [ExpModel](14212-expmodel.md), which applies a learned per-image color transform, this method uses a fixed mathematical pipeline to ensure consistent color representation and prevent saturation during learning.

## Operating characteristics
**Time and Memory Complexity:**
The operation is $O(H \times W)$ for the matrix multiplication and addition, which is linear with respect to the number of pixels [S1, unofficial]. Memory overhead is minimal, requiring only the storage of the exposure tensor per image [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** It effectively aligns rendered images with training-time exposure conditions, reducing domain shift between training and inference data [S1, unofficial].
*   **Limitations:** It relies on the availability of pre-computed or learned exposure parameters for each image and does not handle global scene lighting changes dynamically but rather corrects per-image statistical properties [S1, unofficial].

## Background
The method originates from implementations in the Improved-GS repository [S1, unofficial]. It addresses the issue of intensity differences caused by different camera sensors or exposure settings, which, if uncorrected, can lead to unnatural brightening or darkening in novel views [S2, unofficial].

## Sources
[S1] Improved-GS, https://github.com/XiaoBin2001/Improved-GS, fetched 2026-10-27 (unofficial)
[S2] PVA: Pixel-aligned Volumetric Avatars, https://doi.org/10.48550/arxiv.2101.02697, fetched 2026-10-30 (unofficial)
