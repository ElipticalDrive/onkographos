# Progressive training by scales of Gaussians

Also called: Progressive scaling

## Overview
This method prevents rendering artifacts caused by 3D Gaussians shrinking below a single pixel during optimization by enforcing a minimum projected area through covariance regularization [S1]. It differs from standard 3D Gaussian Splatting by introducing a scale-dependent low-pass filter that focuses training on low-frequency details in early stages, ensuring coarse scene structure is learned efficiently before fine details are resolved [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussian parameters (position, covariance $\Sigma'_i$, opacity, color), image dimensions ($H, W$), total Gaussian count ($N$), and iteration counter [S1].
*   **Output:** Regularized covariance matrix $\Sigma_{reg}$ and updated Gaussian parameters [S1].

**Data Structures:**
*   **Covariance Matrix ($\Sigma'_i$):** A $3 \times 3$ symmetric positive-definite matrix representing the spatial extent of the $i$-th Gaussian [S1].
*   **Scale Parameter ($s$):** A scalar diagonal offset applied to the covariance matrix [S1].

**Numbered Steps:**
1.  **Initialization:** Start optimization with only 20% of the 3D points from the Structure-from-Motion (SfM) initialization that have the lowest reconstruction error [S1].
2.  **Covariance Regularization:** Replace the raw covariance matrix $\Sigma'_i$ with $\Sigma_{reg} = \Sigma'_i + sI$ by adding $s$ to the diagonal elements, where $I$ is the identity matrix [S1].
3.  **Scale Scheduling:** Progressively change $s$ during optimization to control the low-pass filter in the rasterization stage [S1]. Using a larger $s$ initially allows Gaussians to receive gradients from a wider area, efficiently learning coarse structure [S1].
4.  **Training Phases:** Use Adaptive Bitwise Encoding (ABE) split and progressive scale strategies for the first 10,000 iterations [S1]. Enable standard densification every 100 iterations from iteration 10,000 to 15,000 [S1].

**Formulas:**
*   Covariance regularization: $\Sigma_{reg} = \Sigma'_i + sI$ [S1].
*   Minimum projected area constraint: Area $> 9\pi s$ [S1].
*   Theoretical pixel-coverage lower bound: $s_{min} = \frac{HW}{9\pi N}$ [S1].

**Parameters:**
*   $s$: Diagonal offset for covariance regularization [S1]. It is progressively changed during optimization and is lower bounded by a default value of 0.3 as $N$ increases [S1]. The exact progressive schedule function is not specified in the sources [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure $s$ does not remain excessively large in later stages, as it would blur fine details and defeat the progressive low-pass filtering intent [S1].
*   **Boundary:** The regularization value $s$ is strictly lower bounded by 0.3, preventing it from dropping below this threshold regardless of $N$ [S1].
*   **Degenerate Input:** If SfM provides no points or all errors are equal, the 20% selection is arbitrary; fallback to random selection or all points [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_regularized_covariance(covariance_matrix, num_gaussians, image_height, image_width):
    """
    Computes the regularized covariance matrix for a single Gaussian.
    
    Args:
        covariance_matrix: 3x3 list of lists, the raw covariance matrix Sigma'_i.
        num_gaussians: Total number of active Gaussians N.
        image_height: Image height H.
        image_width: Image width W.
        
    Returns:
        Regularized 3x3 covariance matrix.
    """
    # Theoretical minimum s to ensure projected area > 9*pi*s
    s_min = (image_height * image_width) / (9 * math.pi * num_gaussians)
    
    # The exact progressive schedule for s is not specified in the sources [G]
    # A standard implementation uses a linear or cosine decay from a high initial value down to the lower bound
    s = max(s_min, 0.3)  # Fallback to lower bound when schedule is not provided [G]
    
    # Add s to diagonal elements: Sigma_reg = Sigma'_i + sI
    regularized_covariance = [
        [covariance_matrix[r][c] + (s if r == c else 0.0) for c in range(3)]
        for r in range(3)
    ]
    
    return regularized_covariance

def initialize_training_points(sfm_points, sfm_errors):
    """
    Selects initial 3D points for optimization.
    
    Args:
        sfm_points: List of 3D points from SfM.
        sfm_errors: List of reconstruction errors corresponding to sfm_points.
        
    Returns:
        Subset of sfm_points (lowest 20% error).
    """
    sorted_indices = sorted(range(len(sfm_errors)), key=lambda k: sfm_errors[k])
    num_points = len(sfm_points)
    num_selected = int(num_points * 0.2)
    selected_indices = sorted_indices[:num_selected]
    return [sfm_points[i] for i in selected_indices]
```

## Subtopics

### [Scale Decay](10043-scale-decay.md)
A technique to balance rendering quality and speed by gradually reducing the scale of Gaussians during training, which reduces the final Gaussian count and improves performance at a slight cost to visual quality.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Trick-GS achieves a PSNR of 27.16, SSIM of 0.802, LPIPS of 0.245, storage of 830 MB, training time of 222 minutes, inference FPS of 696, and a maximum Gaussian count of 1369K on MipNeRF 360, compared to baseline PSNR of 25.18, storage of 1409 MB, time of 33.36 minutes, FPS of 70, and 5958K Gaussians [S1].
*   **Strengths:** Prevents pixel-sized artifacts; improves efficiency by starting with fewer points; balances quality and speed [S1].
*   **Limitations:** Requires careful tuning of the progressive schedule for $s$; slight cost to visual quality if scale reduction is too aggressive [S1, Subtopics].
*   **When to use:** When training stability is an issue due to small Gaussians; when computational resources are limited [S1].

## Background
This method is part of the Trick-GS framework, introduced in 2025 by the authors of "Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting" [S1]. It builds on the observation that unregularized Gaussians can shrink below pixel size, causing aliasing and artifacts [S1]. The technique is inspired by prior work that suggested adding a small value to the covariance diagonal [S1].

## Sources
[S1] Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting, https://doi.org/10.1109/icassp49660.2025.10889395, fetched 2026-10-30
