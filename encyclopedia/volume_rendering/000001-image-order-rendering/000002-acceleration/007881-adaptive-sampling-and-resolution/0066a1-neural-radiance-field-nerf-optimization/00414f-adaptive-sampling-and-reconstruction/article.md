# Adaptive sampling and reconstruction
Also called: Weiss et al

## Overview
An end-to-end pipeline that uses neural networks to predict where high sample density is needed, convert importance values to adaptive sample positions, and reconstruct full-resolution images from sparse samples [S1, unofficial]. It differs from uniform sampling by allocating computational resources based on visual importance, achieving high fidelity with significantly fewer samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 128×128 low-resolution view of the volume data [S1, unofficial].
*   **Output:** A full-resolution reconstructed image [S1, unofficial].

**Data Structures:**
*   Three jointly trained neural networks: an importance network, a differentiable sampler, and a reconstruction network [S1, unofficial].
*   Exact field layouts, sizes, and bit packing are Not given in the sources.

**Steps:**
1.  Train an importance network to predict where high sample density is needed from a 128×128 input [S1, unofficial].
2.  Use a differentiable sampler to convert importance values to adaptive sample positions via a soft-max approximation [S1, unofficial].
3.  Use a reconstruction network that combines pull-push inpainting with a residual CNN to reconstruct full-resolution images from sparse samples [S1, unofficial].

**Formulas and Parameters:**
*   **Soft-max approximation:** The sampler uses a soft-max approximation with parameter $\alpha \approx 50$ to convert importance values to sample positions [S1, unofficial].
*   **Sample Density:** 5–10% of uniform samples for isosurfaces, and 10% for direct volume rendering (DVR) [S1, unofficial].
*   **Training Losses:** Image losses including PSNR, SSIM, and LPIPS are applied to the final reconstruction quality [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling_and_reconstruction(volume_data, rendering_type, target_resolution):
    # Step 1: Downsample volume to 128x128 for the importance network
    low_res_input = bilinear_downsample(volume_data, 128, 128)

    # Step 2: Predict importance map
    importance_map = importance_network_forward(low_res_input)

    # Step 3: Convert importance to adaptive sample positions
    alpha = 50.0
    sample_positions = softmax_sample(importance_map, alpha)

    # Step 4: Determine sample density based on rendering type
    if rendering_type == "isosurface":
        sample_ratio = 0.05 + 0.05 * random.uniform(0.0, 1.0)
    else:
        sample_ratio = 0.10

    # Step 5: Generate sparse samples at predicted positions
    sparse_samples = volume_raycast(volume_data, sample_positions, sample_ratio)

    # Step 6: Reconstruct full-resolution image
    reconstructed_image = reconstruction_network_forward(sparse_samples, target_resolution)

    return reconstructed_image

# Helper definitions (standard operations or noted gaps):
def bilinear_downsample(data, h, w):
    # Standard bilinear interpolation to target resolution
    return standard_bilinear_interpolation(data, h, w)

def importance_network_forward(x):
    # Forward pass of the trained importance network
    # (exact architecture not specified in sources)
    return standard_neural_network_forward(x)

def softmax_sample(importance_map, alpha):
    # Differentiable sampling: draw positions proportional to softmax(importance_map * alpha)
    return standard_differentiable_sampling(importance_map, alpha)

def volume_raycast(volume, positions, ratio):
    # Cast rays at positions, sampling volume along ray with given density ratio
    return standard_volume_raycast(volume, positions, ratio)

def reconstruction_network_forward(sparse_data, resolution):
    # Forward pass of the trained reconstruction network
    # (exact architecture not specified in sources)
    return standard_neural_network_forward(sparse_data)
```

**Edge Cases and Pitfalls:**
*   **Overhead:** Reconstruction network overhead is approximately 90ms regardless of volume size [S1, unofficial]. This makes the approach slower than optimized ray casting for volumes smaller than $1024^3$ or images smaller than $1024^2$ [S1, unofficial].
*   **Generalization:** Quality degrades when test transfer functions use color ranges absent from training [S1, unofficial].
*   **Complex Textures:** Networks struggle with small-scale color variations from complex transfer functions, leading to uniform sampling and poor reconstruction in textured regions [S1, unofficial].

## Operating characteristics
*   **Performance:** Achieves PSNR > 30 dB and SSIM > 0.95 with only 5–10% of samples [S1, unofficial].
*   **Speedup:** Demonstrates 1.5–2× speedup for large volumes ($2048^3$) at high resolutions ($\ge 1536^2$) [S1, unofficial].
*   **Limitations:** Not suitable for small volumes ($< 1024^3$) or small images ($< 1024^2$) due to fixed reconstruction overhead [S1, unofficial]. Performance suffers with unseen transfer function color ranges or complex small-scale textures [S1, unofficial].

## Background
This method was proposed by Weiss et al. [156] to address the inefficiency of uniform sampling in volume visualization [S1, unofficial]. It represents an end-to-end learned optimization approach for rendering pipelines [S1, unofficial].

## Sources
[S1] Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
