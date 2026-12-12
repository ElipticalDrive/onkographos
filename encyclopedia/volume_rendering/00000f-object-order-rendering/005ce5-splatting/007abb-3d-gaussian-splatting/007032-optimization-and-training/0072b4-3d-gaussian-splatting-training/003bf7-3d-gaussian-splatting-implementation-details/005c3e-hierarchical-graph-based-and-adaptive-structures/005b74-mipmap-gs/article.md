# Mipmap-GS

Also called: Mipmap-Gaussian Splatting

## Overview
Mipmap-GS is a test-time adaptation method that deforms pre-trained 3D Gaussians into scale-adaptive primitives to eliminate aliasing artifacts (zoom-in spikes and zoom-out thickness) caused by fixed Gaussian distributions at varying zoom factors [S1]. Unlike sibling methods that apply post-processing filters or hierarchical level-of-detail selection, Mipmap-GS self-adjusts primitive properties (color, shape, size) and distribution (position) by optimizing against scale-specific mipmap-like pseudo ground-truth, ensuring the 3D representation explicitly matches the 2D pixel coverage at the target resolution [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of single-scale trained base 3D Gaussians $G = \{G_k\}_{k=1}^K$, where each $G_k$ contains position, covariance (or scale/rotation), opacity, and spherical harmonic coefficients; a set of novel view viewpoints $V = \{v_j\}$; and a target zoom factor $N$ [S1].
*   **Output:** A set of optimized, scale-adaptive Gaussians $G^{opt} = \{G^{opt}_k\}_{k=1}^K$ [S1].

**Data Structures:**
The method operates on the standard 3D Gaussian representation [S1]. No new complex data structures (like trees or graphs) are introduced; the adaptation modifies the parameters of the existing flat list of Gaussians [S1].

**Algorithm:**
The optimization is performed iteratively for $S$ iterations (typically 1,000) [S1].

1.  **Base Rendering:** For a randomly selected viewpoint $v_j$, render the base Gaussians $G$ to obtain an image $\hat{x}_j$ at the basic scale ($\times 1$) [S1].
2.  **Pseudo-GT Construction:** Apply a mipmap resizing function $r(\cdot)$ to $\hat{x}_j$ to generate the scale-specific pseudo ground-truth $r(\hat{x}_j)$ [S1].
    *   For **zoom-in** (upsampling), $r(\cdot)$ uses a super-resolution method (e.g., SwinIR) to upsample by a factor of $N$ [S1].
    *   For **zoom-out** (downsampling), $r(\cdot)$ uses bilinear interpolation to downsample by a factor of $1/N$ [S1].
3.  **Adaptive Rendering:** Render the current optimized Gaussians $G^{i}_k$ (initialized as $G$) to the new scale to produce image $x_j$ [S1].
4.  **Loss Calculation:** Compute the scale-aware guidance loss $L(x_j, r(\hat{x}_j))$ [S1].
5.  **Optimization Step:** Update the Gaussians using gradient descent:
    $$G^{i+1} = G^i - \beta \nabla L(x_j, r(\hat{x}_j))$$
    where $\beta$ is the learning rate [S1].
6.  **Pruning/Densification:** If the iteration index $i$ is a multiple of 100, perform active pruning (and densification if necessary) to maintain a compact representation [S1].
7.  **Repeat:** Continue until $i = S$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mipmap_gs_optimize(base_gaussians, viewpoints, zoom_factor, S=1000, beta=0.001):
    """
    Deforms base 3D Gaussians to be adaptive for a specific zoom scale.
    
    Args:
        base_gaussians: List of Gaussian primitives with position, scale, rotation, opacity, SH coefficients.
        viewpoints: List of camera viewpoints to sample during optimization.
        zoom_factor: Target scale factor N. >1 for zoom-in, <1 for zoom-out.
        S: Number of optimization iterations (default 1000).
        beta: Learning rate.
        
    Returns:
        optimized_gaussians: Deformed Gaussian primitives.
    """
    # Initialize optimized Gaussians as a copy of base Gaussians
    current_gaussians = [gaussian.copy() for gaussian in base_gaussians]
    
    # Determine zoom direction and target scale factor
    zoom_in = zoom_factor > 1
    scale = zoom_factor if zoom_in else 1.0 / zoom_factor
    
    for i in range(S):
        # 1. Select viewpoint randomly
        view = viewpoints[i % len(viewpoints)]
        
        # 2. Render base Gaussians at basic scale (x1)
        base_image = render_gaussians(current_gaussians, view)
        
        # 3. Construct mipmap-like pseudo-GT
        if zoom_in:
            pseudo_gt = super_resolution_upsample(base_image, scale)
        else:
            pseudo_gt = bilinear_downsample(base_image, scale)
            
        # 4. Render current (deforming) Gaussians to the new scale
        target_image = render_gaussians(current_gaussians, view, target_shape=pseudo_gt.shape)
        
        # 5. Calculate L2 Loss
        loss = l2_loss(target_image, pseudo_gt)
        
        # 6. Optimize Gaussians via gradient descent
        gradients = compute_gradients(loss, current_gaussians)
        current_gaussians = apply_gradient(current_gaussians, gradients, beta)
        
        # 7. Active Pruning/Densification every 100 iterations
        if i % 100 == 0:
            current_gaussians = active_pruning(current_gaussians)
            
    return current_gaussians

# Helper functions (self-contained definitions)
def render_gaussians(gaussians, view, target_shape=None):
    # Standard 3DGS rasterization: project Gaussians to 2D, sort, and accumulate colors [G]
    pass

def super_resolution_upsample(image, factor):
    # Applies super-resolution network (e.g., SwinIR) to upsample by factor [G]
    pass

def bilinear_downsample(image, factor):
    # Applies bilinear interpolation to downsample by factor [G]
    pass

def l2_loss(pred, target):
    return ((pred - target) ** 2).mean()

def compute_gradients(loss, gaussians):
    # Computes gradients of loss w.r.t. Gaussian parameters via backpropagation [G]
    pass

def apply_gradient(gaussians, gradients, lr):
    # Updates Gaussian parameters: G_new = G_old - lr * grad
    return [g - lr * g_grad for g, g_grad in zip(gaussians, gradients)]

def active_pruning(gaussians):
    # Removes low-opacity Gaussians and densifies high-error regions [G]
    pass
```

**Parameters:**
*   **Iterations ($S$):** 1,000 iterations are sufficient for convergence [S1].
*   **Zoom Factor ($N$):** Defines the target scale. $N > 1$ for zoom-in, $N < 1$ for zoom-out [S1].
*   **Learning Rate ($\beta$):** Not given in the sources.
*   **Pruning Interval:** Every 100 iterations [S1].

**Edge Cases and Pitfalls:**
*   **Zoom-in Spikes:** Caused by varying shrinkage bias during accumulation when sampling rates change [S1].
*   **Zoom-out Thickness:** Caused by constant dilation leading to excessively wide coverage and thick structures when the pixel footprint increases [S1].
*   **High-Frequency Loss:** Unlike Mip-Splatting which uses 3D/2D smoothing filters that suppress high-frequency components, Mipmap-GS preserves details by deforming the Gaussians themselves [S1].

## Operating characteristics
*   **Time Complexity:** The method adds a test-time optimization phase that converges within 1,000 iterations, which is approximately 3% of the iterations required for training from scratch [S1].
*   **Memory Complexity:** Memory usage is comparable to standard 3DGS, but active pruning throughout the optimization process results in a more compact representation, particularly for zoom-out scenarios where fewer Gaussians are needed [S1].
*   **Performance:** On the NeRF Synthetic dataset, Mipmap-GS outperforms standard 3DGS by an average of 9.25 dB in PSNR for zoom-in and 10.40 dB for zoom-out [S1]. At $\times 1/2$ zoom-out on NeRF Synthetic, it achieves SSIM 0.971, PSNR 32.71, and LPIPS 0.026, compared to 3DGS's 0.951, 27.14, and 0.031 respectively [S1]. On the Mip-NeRF 360 dataset at $\times 1/2$ zoom-out, it achieves SSIM 0.854 and PSNR 28.57, compared to 3DGS's 0.774 and 26.66 [S1].
*   **Strengths:** Plug-in compatibility with any 3DGS model; no need to retrain from scratch; preserves fine details better than filtering-based methods; actively manages Gaussian count for compactness [S1].
*   **Limitations:** Requires test-time optimization per zoom level; relies on the quality of the super-resolution/downsampling function for pseudo-GT generation [S1].

## Background
Mipmap-GS was introduced to address the severe aliasing and blurriness in 3D Gaussian Splatting (3DGS) when zooming in or out [S1]. Standard 3DGS suffers from mismatched pixel coverage because it uses a fixed Gaussian distribution and constant dilation, which does not adapt to varying sampling rates [S1]. Previous attempts like Mip-Splatting used heuristic 2D/3D filters, and Octree-GS used hierarchical Level-of-Detail (LoD), but these either suppressed high frequencies or suffered from inaccurate level selection [S1]. Mipmap-GS proposes a unified optimization method that treats the Gaussian primitives as deformable, adjusting them to fit arbitrary scales using scale-specific mipmap-like pseudo ground-truth [S1].

## Sources
[S1] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
