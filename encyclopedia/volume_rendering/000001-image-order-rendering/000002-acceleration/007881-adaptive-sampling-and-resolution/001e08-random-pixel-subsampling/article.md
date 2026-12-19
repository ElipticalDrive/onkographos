# Random Pixel Subsampling

Also called: Pixel Subsampling, Random Pixel Sampling, Random Ray Sampling

## Overview
Random Pixel Subsampling is a training optimization technique that selects a random subset of pixel coordinates from a full image grid for each iteration, rather than rendering the entire image [S3, unofficial]. It solves the problem of excessive GPU memory consumption during the backward pass of neural volume rendering and NeRF optimization, where storing intermediate tensors for all pixels exceeds hardware limits [S3, unofficial][S7]. Unlike [Resolution Adaptation](3063-resolution-adaptation.md), which varies the spatial resolution of the output, or [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md), which biases selection based on error metrics, this method selects pixels uniformly at random [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
*   `image_size`: Tuple $(W, H)$ representing the width and height of the target image [S2, unofficial].
*   `n_pixels`: Integer specifying the number of pixels to sample per iteration [S2, unofficial].
*   `camera`: Camera object used to map pixel coordinates to ray origins and directions [S1, unofficial].

**Outputs:**
*   `selected_pixels`: Tensor of shape $(n\_pixels, 2)$ containing the $(x, y)$ coordinates of the sampled pixels [S1, unofficial][S2, unofficial].
*   `rays`: Corresponding ray bundles (origins and directions) for the selected pixels [S1, unofficial].

**Data Structures:**
*   **Pixel Grid:** A tensor of shape $(W \times H, 2)$ containing all valid pixel coordinates in Normalized Device Coordinates (NDC) or image space [S1, unofficial]. In standard implementations, coordinates range from $[-1, 1]$ [S1, unofficial].
*   **Index Permutation:** A 1D tensor of integers representing a random permutation of indices $[0, W \times H - 1]$ [S1, unofficial].

**Steps:**
1.  **Generate Full Grid:** Create a tensor containing coordinates for every pixel in the image. In NDC, generate coordinates ranging from $-1$ to $1$ for both axes [S1, unofficial].
2.  **Flatten & Unsqueeze:** Reshape the grid to shape $(W \times H, 1, 2)$ to treat each pixel as a single element in a 1D list [S1, unofficial].
3.  **Permute:** Generate a random permutation of indices from $0$ to $W \times H - 1$ using a uniform random number generator (e.g., `torch.randperm`) [S1, unofficial][S2, unofficial].
4.  **Select:** Slice the first `n_pixels` indices from the permutation [S1, unofficial][S2, unofficial].
5.  **Reshape:** Gather the selected coordinates and reshape the tensor to $(n\_pixels, 2)$ [S1, unofficial].
6.  **Ray Generation:** Pass the selected coordinates to a ray generation function (e.g., `get_rays_from_pixels`) to compute ray origins and directions based on the camera intrinsics and extrinsics [S1, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def get_random_pixels_from_image(image_size, n_pixels):
    """
    Selects a random subset of pixel coordinates from a full image grid.
    
    Args:
        image_size: Tuple (W, H)
        n_pixels: int, number of pixels to sample
        
    Returns:
        selected_pixels: Tensor of shape (n_pixels, 2)
    """
    W, H = image_size
    
    # Step 1: Generate full pixel grid in NDC coordinates [-1, 1]
    x_coords = torch.linspace(-1, 1, W)
    y_coords = torch.linspace(-1, 1, H)
    xx, yy = torch.meshgrid(x_coords, y_coords, indexing='xy')
    pixel_grid = torch.stack([xx, yy], dim=-1)  # (H, W, 2)
    
    # Step 2: Flatten and unsqueeze to [W*H, 1, 2]
    pixel_grid_flat = pixel_grid.view(-1, 1, 2)
    
    # Step 3: Generate random permutation of indices
    num_total_pixels = W * H
    indices = torch.randperm(num_total_pixels, device=pixel_grid_flat.device)
    
    # Step 4: Select first n_pixels indices
    selected_indices = indices[:n_pixels]
    
    # Step 5: Gather and reshape to [n_pixels, 2]
    selected_pixels = pixel_grid_flat[selected_indices].squeeze(1)
    
    return selected_pixels
```

**Parameters:**
*   `n_pixels`: The number of rays/pixels to process per iteration. Typical values depend on GPU memory capacity [G].
*   `cfg.training.batch_size`: In some frameworks, `n_pixels` is controlled by the training batch size configuration [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Limits:** If `n_pixels` is too large, the backward pass will OOM (Out Of Memory) [S3, unofficial][S7].
*   **Gradient Estimation:** Standard random sampling does not guarantee spatial continuity [S7].
*   **Coordinate System Mismatch:** Ensure the pixel coordinate system (NDC vs. integer pixel indices) matches the camera model's expectation [G].

## Subtopics

### [Frequency-aware Mask Generation](2537-frequency-aware-mask-generation.md)
Frequency-aware Mask Generation produces binary spatial masks to guide neural rendering training by highlighting frequency-specific structures in rendered images. It distinguishes between coarse structures (prioritized in early training) and fine structures (prioritized in late training) to improve high-frequency detail reconstruction. The method weights the reconstruction loss based on the spectral content of the ground truth image, allowing the model to adaptively focus optimization on relevant spatial frequencies. Two distinct implementations exist in the literature: a spectral Difference-of-Gaussians (DoG) method for importance scoring and a parametric random sampling method for acceleration.

### [Input Pixel Sampling for SGD](23434-input-pixel-sampling-for-sgd.md)
This method facilitates convergence in Sparse Voxel Octree (SVO) optimization by simultaneously optimizing the scene at multiple levels of detail. It addresses the slow convergence of standard Stochastic Gradient Descent (SGD) in early reconstruction stages by combining Gaussian pyramid subsampling with importance sampling based on photo consistency error. Unlike [Random Pixel Subsampling](1668-random-pixel-subsampling.md), which selects pixels uniformly from a single resolution, this method leverages coarser pixels to optimize higher-level SVO nodes and finer pixels for detailed structures, while prioritizing pixels with high reconstruction error.

### Ray Sampling with Precropping
Ray Sampling with Precropping is a random pixel sampling strategy that restricts coordinate selection to the image center during early training iterations to stabilize optimization, then expands to the full image [S4, unofficial].
*   **Steps:** If iteration $i < \text{precrop\_iters}$, compute crop margins $d_H = \lfloor H/2 \times \text{precrop\_frac} \rfloor$ and $d_W = \lfloor W/2 \times \text{precrop\_frac} \rfloor$ [S4, unofficial]. Create a coordinate grid using `tf.meshgrid` with ranges $[H/2 - d_H, H/2 + d_H)$ and $[W/2 - d_W, W/2 + d_W)$, using `indexing='ij'` to match $(y, x)$ layout [S4, unofficial]. Else, create the full grid using `tf.range` [S4, unofficial]. Reshape coordinates to $[-1, 2]$, randomly sample $N_{rand}$ indices without replacement via `np.random.choice`, and gather ray origins/directions and target colors using `tf.gather_nd` [S4, unofficial].
*   **Parameters:** `precrop_iters` (typical: 10,000), `precrop_frac` (typical: 0.5, sampling the center 50%) [S4, unofficial].
*   **Pitfall:** Coordinate indexing mismatch. Resolved by using `indexing='ij'` in `meshgrid` to ensure the grid layout matches the $(y, x)$ indexing expected by `gather_nd` [S4, unofficial].

### Pixel Shuffle Sampling
Pixel Shuffle Sampling is a pixel distribution algorithm based on Fibonacci numbers that progressively adds or removes pixels to maintain low discrepancy [S5, unofficial]. It is used to select which pixels are present/missing in compressive rendering, offering a progressive property that Poisson disk sampling lacks [S5, unofficial].
*   **Comparison:** Random distribution leads to inhomogeneous regions. Pixel shuffle provides low discrepancy (LD) and uniform distribution, leading to better recovery results [S5, unofficial]. Poisson disk sampling achieves LD and blue-noise distribution but is not progressive (high coverage does not contain low coverage) [S5, unofficial]. Pixel shuffle is progressive, allowing for progressive image updates [S5, unofficial].

### Ray Subsampling for Optimization
Ray Subsampling for Optimization is a technique to accelerate editing by sampling a small subset of user-specified rays during optimization, reducing problem size and allowing faster convergence [S6].
*   **Parameters:** For color editing, 64 rays are randomly sampled. For shape editing, 8,192 rays are randomly sampled [S6].
*   **Performance:** This method yields a 24× speedup for color edits and a 2.9× speedup for shape edits [S6].

### Subset Ray Sampling with Finite Difference Gradient Estimation
Subset Ray Sampling with Finite Difference Gradient Estimation reduces GPU memory usage during training by sampling a subset of pixels per iteration while enabling image gradient computation for the loss function [S7].
*   **Steps:** In each training iteration, sample a subset of pixels from the entire image [S7]. If a pixel at coordinates $(x, y)$ is sampled, also sample pixels at $(x+1, y)$ and $(x, y+1)$ [S7]. Compute image gradients in both $x$ and $y$ directions using finite differences on the sampled triplet [S7].
*   **Parameters:** Number of sampled triplets: 2,667, resulting in 8,001 total samples per iteration [S7].

## Operating characteristics
*   **Time Complexity:** $O(n\_pixels \cdot N\_samples)$ per iteration, where $N\_samples$ is the number of points sampled per ray [G].
*   **Memory Complexity:** $O(n\_pixels \cdot N\_samples \cdot C)$, where $C$ is the number of intermediate tensors per sample (e.g., gradients, activations) [G].
*   **Scaling:** The method scales linearly with the number of sampled pixels. Convergence speed depends on the ratio of sampled pixels to total pixels [G].
*   **Strengths:** Simple to implement; highly effective for memory-constrained environments; unbiased estimator of the full image gradient in expectation [S1, unofficial][S3, unofficial].
*   **Limitations:** Does not prioritize informative pixels; may miss fine details if $n\_pixels$ is too low; requires modification for gradient-based losses that rely on spatial continuity [S7].
*   **When to use:** Early stages of NeRF training where memory is the bottleneck; large-resolution scenes; editing tasks where only a subset of rays needs optimization [S6][S7].
*   **When not to use:** When high-frequency detail preservation is critical without additional mechanisms; when spatial continuity of gradients is required for the loss function without triplet sampling [S7].

## Background
Random Pixel Subsampling originated as a practical necessity in the development of Neural Radiance Fields (NeRF) and related neural volume rendering techniques [S4, unofficial]. The seminal NeRF paper by Mildenhall et al. (2020) popularized the use of random ray sampling to manage GPU memory during the optimization of continuous volumetric scenes [S4, unofficial]. The technique was further refined in subsequent works addressing memory constraints in real-time view synthesis (e.g., NeX) and compressive rendering [S5, unofficial][S7]. It remains a standard baseline for training efficiency in neural rendering pipelines [S1, unofficial][S2, unofficial].

## Sources
[S1] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S2] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S3] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S4] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S5] Compressive Volume Rendering, https://doi.org/10.11575/prism/25391, fetched 2026-10-27 (unofficial)
[S6] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S7] NeX: Real-time View Synthesis with Neural Basis Expansion, https://doi.org/10.1109/cvpr46437.2021.00843, fetched 2026-10-26
