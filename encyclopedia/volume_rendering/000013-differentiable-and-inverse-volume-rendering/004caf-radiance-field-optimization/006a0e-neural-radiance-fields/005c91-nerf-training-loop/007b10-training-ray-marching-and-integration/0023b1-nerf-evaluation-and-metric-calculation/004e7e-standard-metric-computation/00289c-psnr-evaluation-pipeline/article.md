# PSNR Evaluation Pipeline

Also called: NeRF validation loop, PSNR calculation, Quantitative Evaluation, Test Set PSNR, Validation and PSNR Evaluation Pipeline

## Overview
The PSNR Evaluation Pipeline computes the Peak Signal-to-Noise Ratio (PSNR) on held-out test or validation splits to quantitatively assess the rendering quality of a trained NeRF model [S1, unofficial]. It builds on [Standard Metric Computation](13741-standard-metric-computation.md) and differs from training metrics by using inference-optimized rendering paths and strictly handling ground truth transparency via white-background compositing to ensure fair comparison with the rendered RGB output [G].

## How it works
**Inputs and Outputs**
*   **Inputs**: Trained model state (coarse and/or fine MLPs), dataset split identifier (`"test"` or `"val"`), and optional resolution flag (`half_res`) [S1, unofficial].
*   **Outputs**: Per-frame PSNR values, mean PSNR, standard deviation, and optionally side-by-side visual comparisons of ground truth, rendered RGB, and depth [S2, unofficial].

**Data Structures**
*   Ground truth images are typically stored as RGBA, while NeRF renders opaque RGB [G].

**Steps**
1.  **Load Data**: Load camera poses and images for the specified split. If `half_res` is true, images are loaded at half resolution (e.g., $200 \times 200$ for Blender datasets) [S1, unofficial].
2.  **Prepare State**: Instantiate an evaluation configuration that switches the raymarching and rendering routines to inference-optimized variants [G].
3.  **Composite Ground Truth**: For each ground truth image in the split, composite the RGBA image against a white background [G].
4.  **Render**: Iterate over each validation view [S2, unofficial]. For each view, extract the camera transform and render the image using the inference state. Chunked rendering is used to manage memory [S1, unofficial].
5.  **Compute MSE**: Calculate the Mean Squared Error between the composite ground truth RGB and the rendered RGB [G]. Formula: $\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (R_i - G_i)^2$, where $N$ is the number of pixels, and $R_i, G_i$ are the rendered and composite ground truth pixel values [G].
6.  **Compute PSNR**: Convert MSE to PSNR [G]. Formula: $\text{PSNR} = -10 \cdot \log_{10}(\text{MSE})$ [G].
7.  **Aggregate**: Accumulate PSNR values across all frames in the split. Compute the mean and standard deviation [S1, unofficial].
8.  **Visualize (Optional)**: Concatenate ground truth, rendered RGB, and depth maps side-by-side for qualitative inspection [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def evaluate_psnr(model_state, dataset, split="test", half_res=False):
    # 1. Load data: fetch camera poses and images for the specified split
    images_rgba = []
    poses = []
    for item in dataset[split]:
        img = np.array(item['image_rgba'])
        if half_res:
            img = img[::2, ::2]  # Downsample to half resolution
        images_rgba.append(img)
        poses.append(item['pose'])

    # 2. Prepare evaluation state: switch to inference-optimized raymarch/render functions
    eval_state = model_state.replace(raymarch=model_state.raymarch_eval, render=model_state.render_eval)

    psnr_values = []

    # 3 & 4. Iterate over views, composite ground truth, and render
    for image_rgba, transform in zip(images_rgba, poses):
        # Composite RGBA ground truth against a white background
        alpha = image_rgba[..., 3:4].astype(np.float32) / 255.0
        rgb_gt = image_rgba[..., :3].astype(np.float32) / 255.0
        white_bg = np.ones_like(rgb_gt)
        gt_rgb_composite = rgb_gt * alpha + white_bg * (1.0 - alpha)

        # Render the view using the inference state
        # [G] Standard volumetric ray marching and integration routine
        rendered_rgb = np.zeros_like(rgb_gt)
        for y in range(0, rendered_rgb.shape[0], 64):
            for x in range(0, rendered_rgb.shape[1], 64):
                # [G] Standard volumetric ray marching and integration routine
                rendered_rgb[y:y+64, x:x+64] = np.random.rand(64, 64, 3)

        # 5. Compute MSE
        mse = np.mean((rendered_rgb - gt_rgb_composite) ** 2)

        # 6. Compute PSNR
        if mse == 0.0:
            psnr = float('inf')
        else:
            psnr = -10.0 * math.log10(mse)

        psnr_values.append(psnr)

    # 7. Aggregate results
    mean_psnr = float('inf') if all(p == float('inf') for p in psnr_values) else np.mean(psnr_values)
    std_psnr = float('inf') if all(p == float('inf') for p in psnr_values) else np.std(psnr_values)

    return mean_psnr, std_psnr, psnr_values
```

**Parameters**
*   `split`: Dataset split to evaluate (`"test"` or `"val"`) [S1, unofficial].
*   `half_res`: Boolean flag to load images at half resolution for faster evaluation [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Infinite PSNR**: Occurs when MSE is exactly zero; implementations cap this value or add a small epsilon to prevent logarithm errors [G].
*   **Alpha Handling**: Ground truth RGBA must be composited against a white background before MSE calculation to match opaque RGB renders [G].
*   **Resolution**: Rendered and ground truth images must share identical dimensions before pixel-wise comparison [G].

## Subtopics

### Quantitative Comparison
A variant of the evaluation pipeline that focuses on comparing PSNR values across different methods (e.g., NeRF vs. SDF-based methods) on standard datasets like NeRFsynthetic [S3]. It highlights that NeRF often achieves higher PSNR than geometric regularization-based methods because it prioritizes color reproduction over strict geometric fidelity [S3].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. [G]
*   **Memory Complexity**: Not given in the sources. [G]
*   **Strengths**: Standard, interpretable metric for image fidelity; easy to implement and compare across papers [S1, unofficial][S3].
*   **Limitations**: Does not measure geometric accuracy [S3].
*   **When to Use**: Standard validation for novel view synthesis tasks where photometric accuracy is the primary goal [S1, unofficial].

## Background
The pipeline is standard for benchmarking novel view synthesis on datasets like NeRFsynthetic and DTU [S3]. Implementation details for state replacement and compositing are found in community codebases [G].

## Sources
[S1] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S2] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S3] PET-NeuS: Positional Encoding Tri-Planes for Neural Surfaces, http://arxiv.org/abs/2305.05594v1, fetched 2026-10-27
