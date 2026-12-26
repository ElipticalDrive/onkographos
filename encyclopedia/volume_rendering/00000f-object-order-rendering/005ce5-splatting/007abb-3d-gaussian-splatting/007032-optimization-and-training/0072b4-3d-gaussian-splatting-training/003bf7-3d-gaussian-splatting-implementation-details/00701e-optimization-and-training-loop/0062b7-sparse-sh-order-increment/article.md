# Sparse SH Order Increment

Also called: SOI, Sparse Order Increment of SH

## Overview
Sparse SH Order Increment (SOI) is a training-time optimization strategy for 3D Gaussian Splatting that reduces GPU memory consumption and storage overhead by selectively assigning higher-order spherical harmonic (SH) coefficients [S1]. Unlike standard 3D Gaussian Splatting, which typically initializes all Gaussians with full 3rd-order SH, SOI initializes all Gaussians with SH order 0 and incrementally promotes specific Gaussians to higher orders based on their view-dependent color error [S1]. This approach exploits the redundancy in SH representations, allowing the system to maintain high rendering quality while significantly lowering memory peaks and final file sizes [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** The set of 3D Gaussians $\{g_k\}$, their current SH coefficients, the rendered colors $C_p$ for all training views, the ground truth colors $C_p^{gt}$, and the sparse rate parameter $r_s$ [S1].
- **Outputs:** Updated SH orders for the Gaussians, where a subset of Gaussians has their SH order incremented by 1 [S1].

**Data Structures:**
Each Gaussian $g_k$ stores its SH coefficients [S1]. In the standard 3DGS implementation, these are stored as a vector of coefficients for each RGB channel [G]. For SH order $L$, the number of coefficients per channel is $(L+1)^2$ [G]. SOI modifies the effective order $L_k$ associated with each Gaussian $g_k$ [S1]. The memory layout for SH coefficients is typically a contiguous array or tensor of shape $[N, 3, (L_{max}+1)^2]$, but SOI effectively treats unused higher-order coefficients as zero or ignores them during rendering for Gaussians with lower $L_k$ [G].

**Parameters:**
- $r_s$: The sparse rate, representing the percentage of Gaussians selected for order increment. Typical value: 0.2 (20%) [S1].
- Iteration steps: SOI is executed a total of 3 times during training [S1]. For small scenes (30,000 total iterations), steps are 16,000, 17,000, and 18,000 [S1]. For large scenes (60,000 total iterations), steps are scaled proportionately [S1].

**Algorithm Steps:**
1. **Initialization:** At the start of training, set the SH order $L_k = 0$ for all Gaussians $g_k$ [S1].
2. **Pruning:** Before the first SOI operation, perform Gaussian pruning to remove redundant Gaussians [S1]. This minimizes GPU memory overhead before increasing the complexity of the remaining Gaussians [S1].
3. **Error Calculation:** For each Gaussian $g_k$, calculate the view-based color difference $d_k$ across all training images [S1]. This metric quantifies how much the Gaussian's contribution to the final image deviates from the ground truth, weighted by its contribution strength [S1].
4. **Sorting:** Sort all Gaussians in descending order based on their calculated difference $d_k$ [S1].
5. **Selection:** Select the top $r_s \times 100\%$ of Gaussians from the sorted list [S1]. These are the Gaussians deemed to have the highest demand for higher-order SH to represent complex view-dependent color variations [S1].
6. **Increment:** Increment the SH order $L_k$ by 1 for the selected Gaussians [S1]. The new higher-order coefficients are initialized to zero and learned via gradient descent in subsequent steps [G].
7. **Iteration:** Repeat steps 2-6 for the specified iteration steps (3 times total) [S1]. Note that pruning is performed before each SOI step to manage memory [S1].

**Formula:**
The view-based color difference $d_k$ for the $k$-th Gaussian $g_k$ is calculated as [S1]:

$$
d_k = \frac{1}{N \cdot H \cdot W} \sum_{p} \mathbb{1}(k \in \mathcal{N}_p) \cdot w_k^p \cdot |C_p - C_p^{gt}|
$$

Where:
- $N$ is the number of training images [S1].
- $H$ and $W$ are the image height and width [S1].
- The summation iterates over all pixels $p$ across the $N$ training images [S1].
- $\mathbb{1}(k \in \mathcal{N}_p)$ is an indicator function that equals 1 if Gaussian $k$ overlaps pixel $p$ (i.e., contributes to the pixel's color) and 0 otherwise [S1].
- $w_k^p$ is the contribution weight of Gaussian $k$ to pixel $p$ during alpha blending [S1].
- $C_p$ is the rendered color at pixel $p$ [S1].
- $C_p^{gt}$ is the ground truth color at pixel $p$ [S1].
- $|C_p - C_p^{gt}|$ is the absolute color difference [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sparse_sh_order_increment(gaussians, training_data, current_iteration, total_iterations, r_s=0.2):
    """
    Perform Sparse SH Order Increment if the current iteration matches a scheduled step.
    
    Args:
        gaussians: List of Gaussian objects, each with attributes:
                   - sh_coeffs: Tensor of shape [3, (order+1)^2]
                   - order: Current SH order (integer)
                   - id: Unique identifier
        training_data: Object containing:
                       - images: List of ground truth images (H, W, 3)
                       - cameras: List of camera poses
                       - render(): Function to render the scene from a camera pose
                       - get_gaussian_contributions(): Function returning weights and overlap masks
        current_iteration: Current training iteration number
        total_iterations: Total number of training iterations
        r_s: Sparse rate (float, 0.0 to 1.0)
        
    Returns:
        Updated gaussians list with potentially incremented SH orders
    """
    
    # Determine if SOI should be executed this step
    scale_factor = total_iterations / 30000.0
    small_scene_steps = [16000, 17000, 18000]
    large_scene_steps = [int(step * scale_factor) for step in small_scene_steps]
    
    if current_iteration not in large_scene_steps:
        return gaussians
        
    # [G] Pruning logic is defined in the parent article; call parent pruning routine here.
    gaussians = prune_gaussians(gaussians, training_data)
    
    differences = []
    N = len(training_data.images)
    H, W = training_data.images[0].shape[:2]
    normalization_factor = N * H * W
    
    for g in gaussians:
        total_diff = 0.0
        for img_idx in range(N):
            gt_image = training_data.images[img_idx]
            camera = training_data.cameras[img_idx]
            rendered_image = training_data.render(camera, gaussians)
            
            # [G] Standard rasterization step to get per-pixel weights and overlap mask for Gaussian g
            mask, weights = training_data.get_gaussian_contributions(g, rendered_image.shape)
            error_map = np.sum(np.abs(rendered_image - gt_image), axis=2)
            weighted_error = np.sum(mask * weights * error_map)
            total_diff += weighted_error
            
        differences.append((g, total_diff / normalization_factor))
        
    sorted_gaussians = sorted(differences, key=lambda x: x[1], reverse=True)
    num_to_increment = int(len(sorted_gaussians) * r_s)
    selected_gaussians = [x[0] for x in sorted_gaussians[:num_to_increment]]
    
    for g in selected_gaussians:
        if g.order < 3:
            prev_num_coeffs = (g.order + 1)**2
            new_num_coeffs = (g.order + 2)**2
            new_coeffs = np.zeros((3, new_num_coeffs))
            new_coeffs[:, :prev_num_coeffs] = g.sh_coeffs
            g.sh_coeffs = new_coeffs
            g.order += 1
            
    return gaussians
```

**Edge Cases and Pitfalls:**
- **Memory Peaks:** Although SOI reduces overall storage, the peak GPU memory during training can still be high if not combined with pruning [S1]. Pruning must be executed before SOI to mitigate this [S1].
- **Initialization:** New SH coefficients for incremented orders must be initialized to zero [G]. If initialized randomly, it may cause instability in the early stages of learning the new coefficients [G].
- **Convergence:** For large scenes, the iteration steps for SOI must be scaled proportionately to the total number of iterations to ensure convergence [S1]. Incorrect execution timing degrades overall performance [S1].

## Subtopics

### Gaussian Pruning
Removes redundant Gaussians to reduce memory overhead before SOI [S1]. It differs from densification by removing primitives rather than adding them [G]. Choose it when GPU memory limits are reached during training [G]. See [Gaussian Pruning](link).

### Selective Densification
Adds new Gaussians only where needed to manage scene complexity [G]. It differs from uniform densification by targeting high-error regions [G]. Choose it when reconstruction quality degrades in complex areas [G]. See [Selective Densification](link).

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** SOI significantly reduces storage overhead and peak GPU memory consumption compared to full 3rd-order SH for all Gaussians [S1]. For example, on the Mip-NeRF360 dataset, storage dropped from 742MB to 98MB with $r_s=0.2$ [S1]. Peak GPU memory also decreased from 12.8GB to 8.8GB in ablation studies [S1].
- **Time:** Training time is reduced compared to vanilla 3DGS because fewer parameters are optimized for most Gaussians [S1]. On Mip-NeRF360, training time was 19m41s for SOI ($r_s=0.2$) compared to 25m57s for the baseline [S1].

**Measured Performance:**
- On Mip-NeRF360, SOI with $r_s=0.2$ achieved SSIM 0.817, PSNR 27.38, and LPIPS 0.216, with FPS 218 [S1].
- Random selection of Gaussians for SH increment yields lower quality (SSIM 0.812, PSNR 27.02) compared to the deviation-based selection (SSIM 0.815, PSNR 27.27) for $r_s=0.1$ [S1].
- When $r_s=0.5$, the quality is comparable to full SH (SSIM 0.819, PSNR 27.46), proving that SH redundancy is high [S1].

**Strengths and Limitations:**
- **Strengths:** Reduces storage and GPU memory significantly, enabling training of larger scenes [S1]. Training time is reduced due to fewer parameters optimized per Gaussian [S1].
- **Limitations:** Execution timing must be scaled proportionately for large scenes; incorrect timing degrades overall performance [S1]. The method assumes that view-dependent color errors are a good proxy for SH order demand [S1].

**When to Use:**
- Use SOI when GPU memory is limited or when training large-scale scenes [S1].

## Background
Sparse SH Order Increment was proposed in the EfficientGS paper, which aims to streamline Gaussian Splatting for large-scale high-resolution scene representation [S1]. The method initializes all Gaussians with SH order 0 and selectively increases the order based on per-Gaussian color deviation from ground truth across views [S1]. The authors demonstrated that this approach significantly reduces storage and GPU memory overhead while maintaining high rendering quality [S1].

## Sources
[S1] EfficientGS: Streamlining Gaussian Splatting for Large-Scale High-Resolution Scene Representation, https://doi.org/10.1109/mmul.2025.3543224, fetched 2026-10-30
