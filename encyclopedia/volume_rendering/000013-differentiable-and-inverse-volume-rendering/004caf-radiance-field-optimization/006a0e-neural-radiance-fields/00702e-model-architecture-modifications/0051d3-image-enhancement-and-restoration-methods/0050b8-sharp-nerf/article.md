# Sharp-NeRF


## Overview
Sharp-NeRF is a grid-based NeRF framework that renders clean, sharp images from input blurry images by utilizing discrete learnable kernels and a sharpness prior [S1]. It distinguishes itself from sibling methods like Deblur-NeRF and DP-NeRF, which rely on Multi-Layer Perceptrons (MLPs) to generate blur kernels, by eliminating the neural network kernel generator entirely [S1]. This architectural choice significantly reduces computational cost and training time, allowing for the rendering of sharp novel views within approximately half an hour, compared to the lengthy training times required by MLP-based alternatives [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of blurry training images [S1].
*   **Outputs:** A continuous volumetric scene representation (grid-based) and a set of discrete blur kernels [S1]. At inference, the output is a sharp, deblurred image [S1].

**Data Structures:**
1.  **Grid Representation:** A decomposed-grid representation for neural fields is used to store density ($\sigma$) and color ($\mathbf{c}$) [S1]. The specific grid dimensions and resolution are not given in the sources [G].
2.  **Sharpness Level Map ($L$):** A per-pixel map where each value is an integer index in the range $[0, N_k - 1]$, representing the quantized sharpness level of that pixel [S1].
3.  **Discrete Blur Kernels ($B$):** A set of $N_k$ learnable 2D convolution kernels [S1]. The kernel size is not explicitly defined, but the method applies convolution over patches [S1].
4.  **Ray Patches:** During training, inputs are not single rays but patches of rays corresponding to a $K \times K$ spatial region in the image plane [S1].

**Preprocessing (Offline):**
1.  Compute a defocus map (sharpness level) for each training view using a sharpness measure operator [S1].
2.  Quantize the continuous defocus map into $N_k$ discrete values to create the sharpness level map $L$ [S1]. This step is performed once before training and is not part of the differentiable graph [S1].

**Training Procedure:**
1.  **Patch Sampling:** Sample a ray patch corresponding to a $K \times K$ region in the image with stride 1 [S1].
2.  **Backbone Rendering:** Pass the ray patch inputs through the grid-based backbone neural fields to render a sharp and clean image patch $I_c'$ [S1].
3.  **Kernel Indexing:** For each pixel in the patch, use the preprocessed sharpness level map $L$ to index into the set of learned discrete blur kernels $B$ [S1]. This yields a per-pixel kernel selection $w_x$ [S1].
4.  **Blurring Synthesis:** Apply a convolution operation over the patch using the kernel selected by $w_x$ to produce the final blurred image patch $I_b$ [S1]. The sources describe this as a weighted sum of the per-pixel weights and the rendered sharp patch [S1].
5.  **Loss Calculation:** Compare the synthesized blurred patch $I_b$ with the ground-truth blurry input image patch [S1].

**Inference:**
At inference time, the blur kernel module is bypassed [S1]. The grid-based backbone renders the sharp image $I_c$ directly, which is used as the final deblurred outcome [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parameters
Nk = None  # Number of discrete blur kernels [S1]
K = None   # Patch spatial dimension [S1]

# Data Structures
grid_model = {}  # Decomposed-grid representation for density and color [S1]
kernels = []     # List of Nk learnable 2D convolution kernels [S1]
L = []           # Sharpness level map [S1]

def compute_sharpness(image):
    # Standard sharpness measure operator (e.g., variance of Laplacian) [G]
    return variance_of_laplacian(image)

def volume_render(ray_patch, grid_model):
    # Standard alpha compositing along rays [G]
    return render_rays(ray_patch, grid_model)

def conv2d(patch, kernel):
    # Standard 2D convolution operation [G]
    return apply_convolution(patch, kernel)

def mse_loss(pred, target):
    # Mean squared error [G]
    return mean_squared_error(pred, target)

def train(blurry_images, Nk, K):
    grid_model = initialize_grid()
    kernels = initialize_kernels(Nk)
    
    # Preprocessing: compute and quantize sharpness maps [S1]
    L_maps = []
    for img in blurry_images:
        sharpness = compute_sharpness(img)
        L_maps.append((sharpness * Nk).astype(int))
        
    for epoch in range(max_epochs):
        for img, L_map in zip(blurry_images, L_maps):
            # Sample ray patch with stride 1, size K x K [S1]
            ray_patch = sample_ray_patch(img, K)
            I_c_prime = volume_render(ray_patch, grid_model)
            L_patch = extract_patch(L_map, ray_patch)
            gt_patch = extract_patch(img, ray_patch)
            
            # Kernel indexing and blurring synthesis [S1]
            I_b = zeros_like(I_c_prime)
            for k in range(Nk):
                mask = (L_patch == k)
                if mask.any():
                    convolved = conv2d(I_c_prime, kernels[k])
                    I_b[mask] = convolved[mask]
                    
            loss = mse_loss(I_b, gt_patch)
            update_parameters(grid_model, kernels, loss)
            
    return grid_model, kernels
```

**Parameters:**
*   $N_k$: The number of discrete blur kernels used to quantize sharpness levels [S1].
*   $K$: The size of the ray patch ($K \times K$) [S1].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Retaining blur kernels for every individual pixel is impractical due to high-resolution and multi-view images [S1]. This is mitigated by quantizing sharpness levels into a few discrete kernels ($N_k$) [S1].
*   **Training Time:** Rendering multiple neighboring pixels (5 or 6) to render one pixel increases training time proportionally [S1]. This is handled by rendering a patch and applying convolution over the patch, which reduces training time while maintaining quality [S1].
*   **Quantization Artifacts:** The sharpness level map $L$ is discrete [S1]. The quantization step must be robust to avoid artifacts at sharp boundaries in the scene [G].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to MLP-based methods [S1]. The sources state training takes approximately half an hour [S1]. The use of grid-based representation and patch-based convolution contributes to this efficiency [S1].
*   **Memory Complexity:** Lower than MLP-based methods due to the absence of a kernel-generating neural network [S1]. The memory footprint is dominated by the grid representation and the small set of discrete kernels [S1].
*   **Strengths:** Fast training time; high-quality sharp novel views with vivid colors and fine details; handles spatially varying blur effectively via the sharpness prior [S1].
*   **Limitations:** Requires preprocessing to compute the sharpness level map; relies on the assumption that blur can be modeled by a small set of discrete kernels [S1].
*   **When to use:** When training time is a constraint and the input data consists of blurry images with spatially varying defocus blur [S1].

## Background
Sharp-NeRF was proposed to address the high computational cost of MLP-based NeRF methods for image deblurring, such as Deblur-NeRF and DP-NeRF, which suffer from long training times [S1]. It builds on the grid-based neural fields architecture [5] to accelerate training [S1]. The method was introduced in the paper "Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior" [S1]. It is part of the family of image enhancement and restoration methods for NeRFs, alongside Deblur-NeRF and DP-NeRF [S1].

## Sources
[S1] Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior, https://doi.org/10.1109/wacv57701.2024.00367, fetched 2026-10-27
