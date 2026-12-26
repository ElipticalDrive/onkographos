# Occluder simulation augmentation

Also called: Transient occluder simulation

## Overview
Occluder simulation augmentation is a data augmentation technique that overlays randomly positioned and colored squares on training images to test and improve model robustness to in-the-wild transient occlusions [S1]. It sets itself apart from standard augmentation by explicitly simulating the physical presence of temporary objects that obscure underlying geometry, forcing the neural radiance field to learn to ignore or represent these artifacts as non-permanent features [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of training images $\{I_i\}$ for a static scene [S1].
*   **Output:** An augmented dataset $\{I'_i\}$ where transient occluders are simulated [S1].

**Data Structures:**
*   **Occluder:** A rectangular region defined by its top-left coordinate $(x, y)$, width $w$, and height $h$ in pixel space [S1].
*   **Stripes:** The occluder is composed of 10 vertical stripes [S1]. Each stripe has a random color $C_j \in \mathbb{R}^3$ (RGB) [S1].

**Steps:**
1.  **Reference Image:** Leave the first training image $I_0$ untouched to serve as a reference for evaluation [S1].
2.  **Iteration:** For each subsequent training image $I_i$ ($i > 0$):
    a.  **Position Selection:** Randomly select a position $(x, y)$ for the occluder square within the image boundaries [S1].
    b.  **Color Generation:** Generate 10 random colors $\{C_1, ..., C_{10}\}$ for the vertical stripes [S1].
    c.  **Overlay:** Draw a square at $(x, y)$ filled with the 10 vertical stripes of the generated colors [S1].
    d.  **Result:** The resulting image $I'_i$ contains the occluder [S1].

**Parameters:**
*   **Stripes per Occluder:** 10 [S1].
*   **Occluder Shape:** Square [S1].
*   **Occluder Position:** Random [S1].
*   **Occluder Color:** Random [S1].

**Edge Cases and Pitfalls:**
*   **Consistency:** The occluders must not have a consistent 3D location across images [S1]. If they do, the model represents them as colored fog in 3D space rather than transient noise [S1].
*   **Evaluation Bias:** Standard metrics like PSNR, MS-SSIM, and LPIPS are unable to ignore transient objects [S1]. Evaluating against reference images that contain occluders will yield poor scores because the NeRF model is designed to generate clean scenes without such occlusions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import numpy as np

def apply_occluder_augmentation(image: np.ndarray) -> np.ndarray:
    """
    Applies transient occluder simulation to a single training image.
    
    Args:
        image: Input training image (H, W, 3) in RGB.
        
    Returns:
        Augmented image with a random occluder.
    """
    augmented_image = image.copy()
    h, w, _ = augmented_image.shape
    
    # Square size not specified in sources [G]
    square_size = max(1, int(min(h, w) * 0.1))
    x = random.randint(0, w - square_size)
    y = random.randint(0, h - square_size)
    
    num_stripes = 10
    stripe_width = max(1, square_size // num_stripes)
    
    for j in range(num_stripes):
        color = np.random.randint(0, 256, size=3, dtype=np.uint8)
        stripe_x_start = x + j * stripe_width
        stripe_x_end = min(x + (j + 1) * stripe_width, x + square_size)
        if j == num_stripes - 1:
            stripe_x_end = x + square_size
            
        y_start = max(0, y)
        y_end = min(h, y + square_size)
        x_start = max(0, stripe_x_start)
        x_end = min(w, stripe_x_end)
        
        if x_end > x_start and y_end > y_start:
            augmented_image[y_start:y_end, x_start:x_end] = color
            
    return augmented_image

def augment_dataset(images: list) -> list:
    """
    Augments a list of training images.
    The first image is left untouched.
    """
    augmented_images = []
    for i, img in enumerate(images):
        if i == 0:
            augmented_images.append(img)
        else:
            augmented_images.append(apply_occluder_augmentation(img))
    return augmented_images
```

## Subtopics

### Differentiable Augmentation Layer
A training technique to promote robustness against image attacks by applying differentiable augmentations to the fully rendered image before passing it to a watermark decoder [S2]. Unlike occluder simulation which modifies input training data, this method modifies the output of the renderer [S2]. It selects a random pair of augmentations from a set including brightness, contrast, color jiggle, gaussian blur, gaussian noise, hue, posterize, RGB shift, saturation, median blur, box blur, motion blur, sharpness, and differentiable JPEG compression [S2]. This ensures the embedded watermark survives typical image processing attacks [S2].

## Operating characteristics
*   **Performance Impact:** On the Lego dataset, this variation reduces NeRF's PSNR by 14 dB on average [S1].
*   **Reason for Degradation:** NeRF and NeRF-A represent occluders as colored fog in 3D space, thereby causing the underlying geometry (e.g., the Lego figure) to be obscured [S1].
*   **Strengths:** Tests model robustness to in-the-wild occlusions [S1].
*   **Limitations:** Standard evaluation metrics (PSNR, MS-SSIM, LPIPS) are biased against this augmentation because they compare against clean reference images, while the model is trained to ignore the occluders [S1].

## Background
Originated in the context of "NeRF in the Wild" (NeRF-W), where unconstrained photo collections contain transient objects like people and vehicles [S1]. The technique was introduced to test model robustness to in-the-wild occlusions, as standard image comparison metrics are unable to ignore transient objects [S1]. It is a component of the Aug-NeRF framework, which injects worst-case perturbations into the NeRF pipeline [Aug-NeRF](10294-aug-nerf.md).

## Sources
[S1] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S2] MultiNeRF: Multiple Watermark Embedding for Neural Radiance Fields, https://doi.org/10.1109/iccvw69036.2025.00163, fetched 2026-10-26
