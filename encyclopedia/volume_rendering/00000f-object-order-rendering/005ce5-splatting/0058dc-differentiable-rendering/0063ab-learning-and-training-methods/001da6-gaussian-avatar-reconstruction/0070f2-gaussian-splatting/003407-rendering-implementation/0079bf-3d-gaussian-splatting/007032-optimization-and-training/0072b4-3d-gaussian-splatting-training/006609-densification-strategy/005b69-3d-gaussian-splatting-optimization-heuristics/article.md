# 3D Gaussian Splatting Optimization Heuristics

Also called: 3DGS densification, 3DGS pruning

## Overview
This method manages the population of 3D Gaussian primitives during the training of a Gaussian Splatting scene by periodically adding, removing, or modifying Gaussians based on optimization progress [S1, unofficial]. It solves the problem of static primitive counts failing to capture complex geometry: too few primitives cause under-reconstruction, while too many or poorly scaled primitives cause over-reconstruction and visual artifacts [S1, unofficial].

## How it works
The method operates as a periodic post-processing step on the set of Gaussian primitives $\mathcal{G}$, triggered every $N_{densify}$ iterations [S1, unofficial]. It relies on the accumulated positional gradient $|\nabla_{\mathbf{p}} L_k|$ for each Gaussian $g_k$, which measures how sensitive the loss $L$ is to changes in the Gaussian's position [S1, unofficial].

### Inputs and Outputs
*   **Input:** The current set of Gaussians $\mathcal{G} = \{g_1, \dots, g_M\}$, where each $g_k$ has position $\mathbf{p}_k$, scale/rotation, opacity $\alpha_k$, and spherical harmonic coefficients for color, along with accumulated positional gradient magnitudes $|\nabla_{\mathbf{p}} L_k|$ [S1, unofficial].
*   **Output:** A modified set of Gaussians $\mathcal{G}'$ with updated count and parameters [S1, unofficial].

### Data Structures
Not given in the sources. Standard GPU implementations use contiguous arrays for positions, scales, rotations, opacities, gradients, and spherical harmonic coefficients [G].

### Parameters
*   $N_{densify}$: Densification interval. Typical value: 400 iterations [S1, unofficial].
*   $N_{reset}$: Alpha reset interval. Typical value: 3,000 iterations [S1, unofficial].
*   $\epsilon_{transparency}$: Transparency threshold for pruning. If a Gaussian's transparency is smaller than this epsilon, it is removed because it is almost completely transparent and contributes nothing [S1, unofficial].
*   $\epsilon_{size}$: Size threshold for pruning. If a Gaussian is too large, it is removed because it is likely not meaningful or the right Gaussian for the geometry [S1, unofficial].
*   $\epsilon_{clone}$: Scale threshold for cloning. If a Gaussian's scale is small (below this threshold), it is cloned [S1, unofficial].
*   $\epsilon_{split}$: Scale threshold for splitting. If a Gaussian's scale is large (above this threshold), it is split [S1, unofficial].
*   Loss Function: L1 loss between rendered and target image, combined with Structural Similarity Index Measure (SSIM) [S1, unofficial].
*   Optimizer: Adam [S1, unofficial].

### Steps

1.  **Alpha Reset:** If current iteration $t$ is a multiple of $N_{reset}$, set the alpha transparency parameter to zero for all Gaussians [S1, unofficial]. This forces the optimizer to re-evaluate relevance; Gaussians that do not recover opacity are subsequently pruned [S1, unofficial].

2.  **Pruning:** Every $N_{densify}$ iterations, remove Gaussians that satisfy either the transparency threshold (transparency $< \epsilon_{transparency}$) or the size threshold (scale exceeds $\epsilon_{size}$) [S1, unofficial].

3.  **Densification:** If $t$ is a multiple of $N_{densify}$, identify Gaussians with high positional gradient $|\nabla_{\mathbf{p}} L_k|$ [S1, unofficial].
    *   **Cloning (Under-reconstruction):** If a Gaussian has a high positional gradient and its scale is small (below $\epsilon_{clone}$), it is cloned along its positional gradient direction to add another Gaussian in the under-reconstructed area [S1, unofficial].
    *   **Splitting (Over-reconstruction):** If a Gaussian has a high positional gradient and its scale is large (above $\epsilon_{split}$), it is split into two smaller Gaussians to capture finer details [S1, unofficial]. The new Gaussians inherit parameters from the parent but with adjusted scales and positions [S1, unofficial].

4.  **Optimization Continuation:** The modified set $\mathcal{G}'$ is used for subsequent gradient descent steps using the Adam optimizer [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_gaussians_step(gaussians, iteration, N_densify=400, N_reset=3000, 
                            eps_transparency=0.005, eps_size_large=0.1, 
                            eps_clone=0.01, eps_split=0.1, eps_grad_high=0.0001):
    """
    Perform one step of the 3D Gaussian Splatting optimization heuristics.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
            - p: position (3,)
            - scale: scale (3,)
            - alpha: opacity scalar
            - grad: accumulated positional gradient magnitude scalar
            - grad_dir: normalized gradient direction (3,)
        iteration: Current training iteration number.
        
    Returns:
        Updated list of Gaussians.
    """
    import copy
    
    # Step 1: Alpha Reset
    if iteration % N_reset == 0:
        for g in gaussians:
            g.alpha = 0.0
            
    # Step 2: Pruning
    surviving_gaussians = []
    for g in gaussians:
        transparency = 1.0 - g.alpha
        is_transparent = transparency < eps_transparency
        is_too_large = any(s > eps_size_large for s in g.scale)
        
        if not is_transparent and not is_too_large:
            surviving_gaussians.append(g)
            
    gaussians = surviving_gaussians
    
    # Step 3: Densification
    if iteration % N_densify == 0:
        new_gaussians = []
        for g in gaussians:
            if g.grad > eps_grad_high:
                if any(s < eps_clone for s in g.scale):
                    # Cloning: Under-reconstruction
                    new_g = copy.deepcopy(g)
                    new_g.p = g.p + 0.001 * g.grad_dir
                    new_g.grad = 0.0
                    new_gaussians.append(new_g)
                    
                    g.grad = 0.0
                    new_gaussians.append(g)
                    
                elif any(s > eps_split for s in g.scale):
                    # Splitting: Over-reconstruction
                    new_scale = g.scale * 0.5
                    new_g1 = copy.deepcopy(g)
                    new_g2 = copy.deepcopy(g)
                    
                    new_g1.scale = new_scale
                    new_g2.scale = new_scale
                    
                    # Offset positions along principal axes [G]
                    offset = 0.001 * g.scale[0]
                    new_g1.p = g.p + [offset, 0, 0]
                    new_g2.p = g.p - [offset, 0, 0]
                    
                    new_g1.grad = 0.0
                    new_g2.grad = 0.0
                    
                    new_gaussians.append(new_g1)
                    new_gaussians.append(new_g2)
                    
                else:
                    g.grad = 0.0
                    new_gaussians.append(g)
            else:
                g.grad = 0.0
                new_gaussians.append(g)
                
        gaussians = new_gaussians
        
    return gaussians
```

### Edge Cases and Pitfalls
*   **Anisotropy:** Using anisotropic Gaussians (different scales along different axes) is critical to avoid observable blobs that result from isotropic Gaussians [S1, unofficial].
*   **Gradient Accumulation:** Accumulating gradients requires care to avoid overflow or underflow over many iterations [G].
*   **Memory Layout:** Buffer compaction or flag-based marking is required to maintain contiguous memory access for the rasterizer after removal [G].

## Operating characteristics
*   **Time Complexity:** Densification and pruning are $O(M)$ per step, where $M$ is the number of Gaussians [G]. The overhead is periodic, so average cost per iteration is low [G].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians [G]. Pruning reduces memory, while densification increases it [G]. Peak memory occurs after densification before the next pruning step [G].
*   **Measured Performance:** The method enables high-quality reconstruction with fewer primitives than point-based methods, but requires careful tuning of thresholds [S1, unofficial].
*   **Strengths:** Adapts to scene complexity; removes irrelevant primitives; captures fine details [S1, unofficial].
*   **Limitations:** Requires tuning of hyperparameters ($N_{densify}$, thresholds); can introduce instability if thresholds are too aggressive [S1, unofficial].
*   **When to use:** When training 3D Gaussian Splatting models for novel view synthesis or reconstruction [G].
*   **When not to use:** For static scenes where the primitive count is fixed and known, or when real-time inference without training is required [G].

## Background
The method originates from the 3D Gaussian Splatting paper by Kerbl et al. (2023) [S1, unofficial]. It was developed to address the limitations of static Gaussian populations in capturing complex 3D scenes [S1, unofficial]. The use of L1 loss and SSIM, along with the Adam optimizer, is standard in deep learning-based rendering [S1, unofficial]. The implementation in PyTorch with custom CUDA kernels is a key part of its efficiency [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting | Guest Lecture for "Computer Graphics in the AI Era", https://www.youtube.com/watch?v=MBVmQSA24Yk, fetched 2026-10-27 (unofficial)
