# Grid-based Blur Kernel

Also called: Sharpness-indexed Blur Kernels, Trainable Grid-based Blur Kernels

## Overview
Grid-based Blur Kernels address the challenge of modeling spatially-varying blurriness in radiance field optimization by replacing MLP-generated blur kernels with a set of learnable, indexed grid kernels [S1]. Unlike [Negative Gaussian Splatting](9152-negative-gaussian-splatting.md) which modifies primitive attributes, or [Scaffold-GS](9186-scaffold-gs.md) which constrains geometry, this method injects a differentiable blur convolution into the rendering pipeline to explicitly deblur or model defocus [S1]. It sets itself apart from previous works that use MLPs to generate kernels by allowing expressivity improvements via grid size expansion without additional computational cost for kernel generation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training views (images), a precomputed sharpness level map $L$, and the number of blur kernels $N_k$ [S1].
*   **Outputs:** A blurred image $I_b$ that approximates the ground truth $I_{gt}$, and optimized blur kernels $\mathcal{B}$ [S1].

**Data Structures:**
*   **Blur Kernel Tensor $\mathcal{B}$:** A tensor of shape $\mathbb{R}^{N_{img} \times N_k \times K \times K \times C}$ [S1].
    *   $N_{img}$: Number of training views.
    *   $N_k$: Number of unique sharpness groups (blur kernels).
    *   $K$: Kernel size (spatial dimension).
    *   $C$: Number of color channels.
    *   *Note:* The channel dimension $C$ is often omitted for brevity in formulas [S1].
*   **Sharpness Level Map $L$:** A map where each pixel is assigned an integer value from $0$ to $N_k-1$, indicating its sharpness group [S1].
*   **Cropped Image $I'_c$:** A tensor of shape $P' \times P' \times (K+1) \times (K+1)$ (plus channels) derived from the clean image $I_c$ [S1].

**Parameters:**
*   $K$: Kernel size. Typical value: 11 [S1].
*   $N_k$: Number of blur kernels. Typical value: 400 [S1].
*   Learning Rate: 0.05 for the kernel [S1].
*   Initialization: 2D Gaussian distribution [S1].
*   $P'$: Patch size dimension. Typical value: 22 (patch size $P=22$) [S1].

**Numbered Steps:**
1.  **Preprocessing (Sharpness Prior):** Estimate a spatially varying defocus map for every training view using a Defocus Map Estimation Network (DMENet) [S1]. Quantize this map uniformly into $N_k$ values to create the sharpness level map $L$ [S1]. Optionally, segment the scene based on depth information (e.g., from MIDAS) to assess focus levels within segments [S1]. This step is performed once before training, taking less than a couple of minutes [S1].
2.  **Kernel Indexing:** For each pixel $x$ in a training view, determine its sharpness level $L_x$ from the map $L$. Map this level to a specific blur kernel $w_x$ from the grid $\mathcal{B}$ using a mapping function $F$:
    $$ w_x = F(\mathcal{B}, L, x) $$
    Here, $F$ simply indexes $\mathcal{B}$ using the view index and the sharpness level $L_x$ [S1].
3.  **Image Cropping:** Crop the clean image $I_c$ along height and width with stride 1 to obtain $I'_c$ of shape $P' \times P' \times (K+1) \times (K+1)$ [S1]. This creates a local neighborhood window for each pixel in the target patch [S1].
4.  **Blurred Image Convolution:** Compute the blurred image $I_b$ at pixel coordinates $(h, w)$ by convolving the cropped clean image with the indexed kernel $w_x$:
    $$ I_b[h,w] = \sum_{i=0}^{K} \sum_{j=0}^{K} I'_c[h,w,i,j] w_x[h,w,i,j] $$
    where $h, w$ are indices along the height and width of the image and blur kernels, respectively [S1].
5.  **Optimization:** Optimize both the blur kernels $\mathcal{B}$ and the underlying neural fields (e.g., NeRF) jointly using the reconstruction loss:
    $$ \mathcal{L}_{recon} = ||I_b - I_{gt}||_2 $$
    where $I_{gt}$ is the ground truth image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_based_blur_rendering(I_c, L, B, K, Nk, I_gt, HIGH_SHARPNESS_GROUPS):
    """
    I_c: Clean image tensor, shape (H, W, C).
    L: Sharpness level map, shape (H, W) with integers in [0, Nk-1].
    B: Blur kernel tensor, shape (Nk, K+1, K+1, C).
    K: Kernel size.
    Nk: Number of blur kernels.
    I_gt: Ground truth image tensor, shape (H, W, C).
    HIGH_SHARPNESS_GROUPS: Set of sharpness levels to skip convolution [S1].
    """
    H, W, C = I_c.shape
    P_prime = H  # Assuming square patches where P' = H [S1]
    
    # Step 3: Crop I_c with stride 1 to gather (K+1)x(K+1) neighborhoods
    I_c_prime = [[[[] for _ in range(K + 1)] for _ in range(K + 1)] for _ in range(P_prime)]
    for h in range(P_prime):
        for w in range(P_prime):
            for i in range(K + 1):
                for j in range(K + 1):
                    ph = min(max(h - K // 2 + i, 0), H - 1)
                    pw = min(max(w - K // 2 + j, 0), W - 1)
                    I_c_prime[h][w][i][j] = I_c[ph][pw]
    
    I_b = [[[0.0] * C for _ in range(P_prime)] for _ in range(P_prime)]
    
    # Step 4: Convolution with indexed kernels
    for h in range(P_prime):
        for w in range(P_prime):
            sharpness_level = L[h][w]
            if sharpness_level in HIGH_SHARPNESS_GROUPS:
                # Skip convolution for pixels in high sharpness groups [S1]
                continue
                
            # Step 2: Index blur kernel
            w_x = B[sharpness_level]  # Shape: (K+1, K+1, C)
            
            # Convolution: I_b[h,w] = sum_{i=0}^{K} sum_{j=0}^{K} I'_c[h,w,i,j] * w_x[i,j]
            acc = [0.0] * C
            for i in range(K + 1):
                for j in range(K + 1):
                    for c in range(C):
                        acc[c] += I_c_prime[h][w][i][j][c] * w_x[i][j][c]
            I_b[h][w] = acc
    
    # Step 5: Optimization
    loss = mse_loss(I_b, I_gt)
    # Standard gradient descent updates B and neural fields [G]
    return I_b, loss

def mse_loss(pred, target):
    """Computes Mean Squared Error loss."""
    total = 0.0
    count = 0
    for h in range(len(pred)):
        for w in range(len(pred[0])):
            for c in range(len(pred[0][0])):
                diff = pred[h][w][c] - target[h][w][c]
                total += diff * diff
                count += 1
    return total / count
```

**Edge Cases and Pitfalls:**
*   **High Sharpness Groups:** Pixels in groups with high sharpness values (clear regions) skip convolution to save computation. The method skips convolution for pixels in 100 groups of each view with high sharpness values [S1].
*   **Boundary Conditions:** The cropping operation requires handling image boundaries. The sources do not specify a padding strategy, so standard practice involves zero-padding or replication [G].
*   **Initialization:** Blur kernels are initialized with a 2D Gaussian distribution to provide a reasonable starting point for optimization [S1].

## Subtopics

### Sharpness Prior with Defocus Map Estimation
This variant refers to the preprocessing step used to generate the sharpness level map $L$ [S1]. It estimates a spatially varying defocus map for every training view using DMENet, an end-to-end CNN framework [S1]. The defocus map is quantized uniformly into $N_k$ values to create the sharpness level map $L$, which divides pixels into $N_k$ groups based on their degree of sharpness [S1]. Additionally, the method may segment the scene based on depth information (from MIDAS) to assess the focus level within each segment, improving the extraction of sharp regions [S1]. This step is generic and can use any operator that reliably measures sharpness, but DMENet and MIDAS are the specific tools cited [S1].

### Learnable Degradation Kernel
A technique to predict a degradation kernel that accounts for differences between rendered and reference image patches, used to handle blur artifacts and defective training data [S2]. It grayscales and flattens rendered and reference patches, concatenates them, and feeds them into a shallow MLP to predict a kernel $B_p$ and a blending weight $\omega_p$ [S2]. The final degradation kernel is computed as $B_{final} = \omega_p B_p + (1 - \omega_p) B_I$, where $B_I$ is an identity kernel [S2]. Choose this variant when training data contains defects or view-dependent inconsistencies that degrade rendering quality [S2]. It adds approximately 0.5 hours to a 200K iteration training run and yields a 0.5 PSNR improvement on the 'LivingRoom' dataset compared to pre-defined kernels [S2].

## Operating characteristics
*   **Time Complexity:** The method reduces the number of required neighboring rays per ray compared to random ray sampling in NeRF, due to random patch sampling [S1]. The sharpness prior computation takes less than a couple of minutes and does not affect training or testing times [S1].
*   **Memory Complexity:** The blur kernel tensor $\mathcal{B}$ has size $N_{img} \times N_k \times K \times K \times C$ [S1].
*   **Performance:** The method successfully renders clean images even from harshly defocused regions [S1]. It improves expressivity by increasing grid size without extra cost for kernel generation [S1].
*   **Strengths:** Joint optimization with neural fields allows rapid convergence [S1]. The grid-based approach allows expressivity improvements via grid size expansion without additional computational cost for kernel generation [S1].
*   **Limitations:** Requires a preprocessing step for sharpness estimation [S1]. Performance depends on the accuracy of the defocus map estimation [S1].

## Background
The method originates from "Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior" [S1]. It was proposed to address the limitations of NeRF and its derivatives in handling defocus blur by leveraging a sharpness prior and grid-based blur kernels [S1]. The work contrasts with previous methods that used MLPs to generate blur kernels, offering a more scalable and expressive alternative [S1].

## Sources
[S1] Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior, https://doi.org/10.1109/wacv57701.2024.00367, fetched 2026-10-27
[S2] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
