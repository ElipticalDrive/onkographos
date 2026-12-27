# NeRF-MIR

Also called: Neural Radiance Fields for Masked Image Restoration

## Overview
NeRF-MIR is the first method designed to reconstruct 3D scenes from masked images, specifically targeting the restoration of scenes corrupted by interferers such as snow, rain, clutter, and pedestrians [S1]. It sets itself apart from standard NeRF training by integrating a self-training approach that progressively restores masked regions using a dynamically weighted loss and a ray-emitting strategy based on patch-based image entropy [S1]. Unlike standard NeRF which assumes clean input, NeRF-MIR actively mitigates the interference of invalid pixels while leveraging unmasked context to hallucinate plausible geometry and texture for masked areas [S1].

## How it works
NeRF-MIR extends the standard NeRF pipeline by integrating three key components: Patch-based Entropy Ray Emitting (PERE), a Dynamically Weighted Loss ($\mathcal{L}_{DW}$), and Progressively Iterative Restoration (PIRE) [S1].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images $\{I_1, \dots, I_N\}$ with corresponding camera poses $\{P_1, \dots, P_N\}$ [G].
*   A binary mask $M_i$ for each image $I_i$, indicating corrupted or occluded regions (e.g., snow, defoliation) [S1]. Masks are typically generated via object detection (e.g., YOLOv5) or synthetic masking [S1].
*   The underlying NeRF model parameters $\theta$ (MLP weights and feature grid) [G].

**Outputs:**
*   A restored NeRF model capable of rendering clean novel views [S1].
*   Restored versions of the input views [S1].

### Data Structures
The method relies on the standard NeRF data structures:
*   **Ray Bundle:** A set of rays $\mathbf{r}_i = (\mathbf{o}_i, \mathbf{d}_i)$ sampled according to the PERE strategy [S1].
*   **Sampling Points:** For each ray, a set of 3D points $\mathbf{x}_j$ along the ray, sampled according to a distribution determined by PERE [S1].
*   **Mask Map:** A 2D mask $M \in \{0, 1\}^{H \times W}$ aligned with the image plane, where 1 indicates a masked/corrupted pixel [S1].

### Algorithm Steps

#### 1. Patch-based Entropy Ray Emitting (PERE)
NeRF-MIR uses a ray-emitting strategy based on patch-based image entropy to determine sampling frequency and enhance sampling efficiency during training [S1].

1.  Divide the image into non-overlapping patches of size $K \times K$ [S1]. The sources note that $K=10 \times 10$ is used in experiments, balancing GPU memory and performance [S1].
2.  Calculate the entropy $E_p$ for each patch $p$:
    $$ E_p = -\sum_{v} p(v) \log p(v) $$
    Where $p(v)$ is the probability of pixel intensity value $v$ in the patch [G]. High entropy indicates complex texture; low entropy indicates smooth or uniform regions [G].
3.  Use the calculated entropy to determine the number of rays sampled from each patch [S1]. Patches with higher entropy or those containing masked regions are sampled more frequently to ensure sufficient information for restoration [S1].
4.  Sample rays $\mathbf{r}$ from the image plane based on this distribution [S1].

#### 2. Rendering and Loss Calculation
For each ray $\mathbf{r}$, render the color $C$ and depth $D$ using the NeRF MLP $\mathcal{F}_\theta$:
$$ C(\mathbf{r}) = \sum_{j=1}^n T_j \alpha_j c_j, \quad T_j = \prod_{k=1}^{j-1} (1 - \alpha_k) $$
Where $c_j, \alpha_j$ are the color and opacity at point $j$ [G].

The total loss combines the image reconstruction loss and the dynamically weighted loss [S1]:
$$ \mathcal{L}_{total} = \mathcal{L}_{img} + \lambda \mathcal{L}_{DW} $$

**Image Loss ($\mathcal{L}_{img}$):**
Standard MSE loss is computed only on unmasked pixels:
$$ \mathcal{L}_{img} = \frac{1}{|\Omega|} \sum_{i \in \Omega} \| C_i - I_i \|^2 $$
Where $\Omega$ is the set of unmasked pixel indices [G].

**Dynamically Weighted Loss ($\mathcal{L}_{DW}$):**
This loss acts as a regularization constraint to prevent error accumulation in masked regions [S1]. It weights the loss based on the confidence or consistency of the prediction [G]. The exact formula for $\mathcal{L}_{DW}$ is not provided in the sources [S1]. It is applied to guide restoration and prevent false information in masked regions from dominating the gradient [S1].

#### 3. Progressively Iterative Restoration (PIRE)
PIRE is a self-training approach that restores masked images progressively [S1]. It addresses the issue where false information in masked regions interferes with the NeRF model as training epochs increase [S1].

1.  Train the NeRF model on the masked dataset for a set number of epochs [S1].
2.  For iteration $t = 1$ to $T_{max}$: [S1]
    a. Render the current NeRF model to generate pseudo-ground truth for masked regions [G].
    b. Retrain the NeRF model using the rendered context and the combined loss $\mathcal{L}_{total}$ [S1].
    c. The parameter $t$ controls the number of PIRE iterations for black dot elimination [S1]. The sources specify that $t=1$ leaves visible black dots, $t=5$ significantly decreases them, and $t=10$ achieves complete elimination [S1]. Metrics are nearly invariant for $t \ge 5$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_nerf_mir(images, masks, poses, epochs=50000, patch_size=10, pire_iterations=10):
    """
    Train NeRF-MIR on masked images.
    """
    nerf = initialize_nerf()
    
    # Initial training on unmasked regions
    for epoch in range(epochs):
        rays = sample_rays_uniform(images, poses)
        colors, _ = render_rays(nerf, rays)
        loss = compute_mse_loss(colors, images, masks, unmasked_only=True)
        update_nerf(nerf, loss)
        
    # PIRE Loop
    for t in range(1, pire_iterations + 1):
        # Step 1: Render pseudo-ground truth for masked regions
        rendered_images = []
        for img, mask, pose in zip(images, masks, poses):
            rays = sample_rays_per_e(img, pose, patch_size)
            colors, _ = render_rays(nerf, rays)
            restored_img = apply_mask(img, mask, colors)
            rendered_images.append(restored_img)
            
        # Step 2: Retrain with restored context
        for epoch in range(epochs):
            rays = sample_rays_per_e(images, poses, patch_size)
            colors, _ = render_rays(nerf, rays)
            
            loss_img = compute_mse_loss(colors, images, masks, unmasked_only=True)
            # [S1] Dynamically weighted loss L_DW is applied but exact formula not provided in sources
            total_loss = loss_img
            update_nerf(nerf, total_loss)
            
        if t >= 10:
            break
            
    return nerf

def sample_rays_per_e(images, poses, patch_size):
    rays = []
    for img, pose in zip(images, poses):
        patches = divide_into_patches(img, patch_size)
        entropies = [calculate_entropy(p) for p in patches]
        total_entropy = sum(entropies)
        if total_entropy == 0:
            total_entropy = 1.0
        probs = np.array(entropies) / total_entropy
        
        for i, prob in enumerate(probs):
            num_rays = max(1, int(prob * patch_size * patch_size))
            rays.extend(sample_rays_from_patch(patches[i], pose, num_rays))
    return rays

def calculate_entropy(patch):
    hist, _ = np.histogram(patch.flatten(), bins=256, range=(0, 255))
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def initialize_nerf(): return {} # [G] Standard NeRF MLP initialization
def sample_rays_uniform(images, poses): return [] # [G] Standard uniform ray sampling
def render_rays(nerf, rays): return np.zeros((len(rays), 3)), np.zeros(len(rays)) # [G] Standard volume rendering
def compute_mse_loss(colors, images, masks, unmasked_only=True): return 0.0 # [G] Standard MSE computation
def update_nerf(nerf, loss): pass # [G] Standard optimizer step
def divide_into_patches(img, size): return [img[i:i+size, j:j+size] for i in range(0, img.shape[0], size) for j in range(0, img.shape[1], size)] # [G] Standard patch division
def apply_mask(img, mask, rendered): return np.where(mask == 1, rendered, img) # [G] Standard mask application
def sample_rays_from_patch(patch, pose, num_rays): return [] # [G] Standard ray generation per patch
```

### Parameters
*   **Patch Size:** $10 \times 10$ pixels [S1].
*   **PIRE Iterations ($t$):** 10 is recommended for complete elimination of black dots; 5 is sufficient for significant reduction; metrics are invariant for $t \ge 5$ [S1].
*   **Training Epochs:** 50,000 epochs for datasets with few views (e.g., Lego with 9 views); 100,000 epochs for ablation studies on LLFF-M [S1].
*   **Mask Size:** Inverse relationship with GPU memory; $10 \times 10$ is a practical default [S1].

### Edge Cases and Pitfalls
*   **Large Fixed Regions:** NeRF-MIR fails to restore large fixed regions in each view because there is insufficient information within the masked areas [S1].
*   **Ambiguity with Full Views:** Training NeRF with all available images (e.g., 360-degree views) on a masked dataset with limited epochs results in ambiguous outputs because the model cannot resolve the large invalid regions [S1].
*   **Invalid Patches:** Patches extracted from invalid regions do not contribute to restoring masked regions, unlike in clean Blender datasets [S1].
*   **Performance Degradation:** Without PIRE, NeRF performance degrades as epochs increase because false information in masked regions interferes with the model [S1].
*   **Black Dots:** With only one iteration ($t=1$) in PIRE, visible black dots remain in the restored images [S1].

## Operating characteristics
*   **Time Complexity:** The overhead of PIRE is primarily due to the iterative refinement process [S1]. Masking and entropy calculation for a $378 \times 504$ image take 1.008s and 0.309s respectively [S1]. PIRE rendering/updates for the same image take 9.306s [S1]. For a $756 \times 1008$ image, PIRE takes 37.283s [S1].
*   **Memory Complexity:** GPU memory usage scales with image resolution and mask size [S1]. A $378 \times 504$ image uses 8GB GPU memory; a $756 \times 1008$ image uses 16GB GPU memory [S1].
*   **Performance:** NeRF-MIR achieves significant improvements over Inpainting-NeRF (12.7% avg PSNR gain) and masked NeRF (9.4% avg PSNR gain) on 25% LLFF-M dataset [S1]. It outperforms learning-based methods HiFill and ZITS++ in PSNR, SSIM, and LPIPS [S1].
*   **Strengths:** Effective at removing real-world distractors (snow, defoliation) and restoring high-quality novel views from masked inputs [S1].
*   **Limitations:** High computational cost (common to NeRFs); struggles with large fixed masked regions; relies on the accuracy of distractor detection (e.g., YOLOv5) for real-world scenarios [S1].

## Background
NeRF-MIR was introduced as the first method for reconstructing 3D scenes from masked images [S1]. It addresses the problem of scene restoration in the presence of interferers like snow, rain, and clutter, which are common in autonomous driving and real-world photography [S1]. The method builds on the principles of differentiable volume rendering and integrates concepts from image inpainting and progressive refinement [S1].

## Sources
[S1] NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields., https://doi.org/10.1109/tnnls.2026.3651302, fetched 2026-10-27
