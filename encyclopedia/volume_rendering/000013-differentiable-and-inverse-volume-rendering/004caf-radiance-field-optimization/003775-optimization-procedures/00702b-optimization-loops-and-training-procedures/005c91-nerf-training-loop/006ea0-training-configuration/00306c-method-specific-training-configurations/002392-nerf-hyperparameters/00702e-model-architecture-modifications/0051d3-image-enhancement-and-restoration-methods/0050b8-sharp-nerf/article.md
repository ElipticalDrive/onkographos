# Sharp-NeRF


## Overview
Sharp-NeRF is a grid-based NeRF framework that renders clean, sharp images from input blurry images by utilizing discrete learnable kernels and a sharpness prior [S1]. It distinguishes itself from sibling methods like DeblurNeRF and IE-NeRF, which rely on Multi-Layer Perceptrons (MLPs) to generate blur kernels, by eliminating the neural network kernel generator entirely [S1]. This architectural choice significantly reduces computational cost and training time, allowing for the rendering of sharp novel views within approximately half an hour, compared to the lengthy training times required by MLP-based alternatives [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of blurry training images; camera poses and intrinsics for each view [S1].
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
3.  **Kernel Indexing:** For each pixel in the patch, use the preprocessed sharpness level map $L$ to index into the set of learned discrete blur kernels $B$ [S1]. This yields a per-pixel weight or kernel selection $w_x$ [S1].
4.  **Blurring Synthesis:** Perform a weighted sum of the per-pixel weights $w_x$ and the rendered sharp image patch $I_c'$ to produce the final blurred image patch $I_b$ [S1]. The sources describe this as applying a learned discrete kernel to the patch [S1].
5.  **Loss Calculation:** Compare the synthesized blurred patch $I_b$ with the ground-truth blurry input image patch [S1].

**Inference:**
At inference time, the blur kernel module is bypassed [S1]. The grid-based backbone renders the sharp image $I_c$ directly, which is used as the final deblurred outcome [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
Nk = number of discrete blur kernels
K = patch spatial dimension

# Data Structures
grid_model = GridNeRF() # Stores density and color [G]
kernels = Tensor(Nk, H_k, W_k) # Learnable discrete blur kernels [S1]
L = Tensor(H, W, dtype=int) # Sharpness level map [S1]

def preprocess(blurry_images):
    L_maps = []
    for img in blurry_images:
        sharpness = variance_of_laplacian(img) # Standard sharpness measure [G]
        L_map = floor(sharpness * Nk).astype(int) # Quantize to [0, Nk-1] [G]
        L_maps.append(L_map)
    return L_maps

def render_sharp_patch(ray_patch, grid_model):
    # Standard volume rendering: alpha compositing along rays [G]
    return volume_render(ray_patch, grid_model)

def synthesize_blurred_patch(I_c_prime, L_patch, kernels):
    I_b = zeros_like(I_c_prime)
    for k in range(Nk):
        mask = (L_patch == k)
        if any(mask):
            # Apply kernel k to the sharp patch pixels selected by mask
            # Standard 2D convolution operation [G]
            I_b[mask] = conv2d(I_c_prime[mask], kernels[k])
    return I_b

def train(blurry_images, poses, L_maps):
    grid_model = init_grid()
    kernels = init_kernels(Nk)
    for epoch in range(max_epochs):
        for img, pose, L_map in zip(blurry_images, poses, L_maps):
            ray_patch = sample_rays(pose, K) # Stride 1, KxK region [G]
            I_c_prime = render_sharp_patch(ray_patch, grid_model)
            L_patch = extract_patch(L_map, ray_patch)
            I_b = synthesize_blurred_patch(I_c_prime, L_patch, kernels)
            gt_patch = extract_patch(img, ray_patch)
            loss = mse_loss(I_b, gt_patch)
            step(grid_model, kernels, loss)
```

**Parameters:**
*   $N_k$: The number of discrete blur kernels used to quantize sharpness levels [S1].
*   $K$: The size of the ray patch ($K \times K$) [S1].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Retaining blur kernels for every individual pixel is impractical due to high-resolution and multi-view images [S1]. This is mitigated by quantizing sharpness levels into a few discrete kernels ($N_k$) [S1].
*   **Training Time:** Rendering multiple neighboring pixels (5 or 6) to render one pixel increases training time proportionally [S1]. This is handled by rendering a patch and applying convolution over the patch, which reduces training time while maintaining quality [S1].
*   **Precision:** The sharpness level map $L$ is discrete [S1]. The quantization step must be robust to avoid artifacts at sharp boundaries in the scene [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to MLP-based methods [S1]. The sources state training takes approximately half an hour [S1]. The use of grid-based representation and patch-based convolution contributes to this efficiency [S1].
*   **Memory Complexity:** Lower than MLP-based methods due to the absence of a kernel-generating neural network [S1]. The memory footprint is dominated by the grid representation and the small set of discrete kernels [S1].
*   **Strengths:** Fast training time; high-quality sharp novel views with vivid colors and fine details; handles spatially varying blur effectively via the sharpness prior [S1].
*   **Limitations:** Requires preprocessing to compute the sharpness level map; relies on the assumption that blur can be modeled by a small set of discrete kernels [S1].
*   **When to use:** When training time is a constraint and the input data consists of blurry images with spatially varying defocus blur [S1].
*   **When not to use:** When the blur is not spatially varying or when extremely high precision in kernel generation is required beyond what discrete kernels can provide [S1].

## Background
Sharp-NeRF was proposed to address the high computational cost of MLP-based NeRF methods for image deblurring, such as Deblur-NeRF and DP-NeRF, which suffer from long training times [S1]. It builds on the grid-based neural fields architecture [5] to accelerate training [S1]. The method was introduced in the paper "Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior" [S1]. It is part of the family of image enhancement and restoration methods for NeRFs, alongside DeblurNeRF and IE-NeRF [S1].

## Sources
[S1] Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior, https://doi.org/10.1109/wacv57701.2024.00367, fetched 2026-10-27
