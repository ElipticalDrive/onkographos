# Joint Loss for Sparse-View 3D Gaussian Splatting Denoising

Also called: Composite Perceptual Loss, Denoise-GS Joint Loss

## Overview
This method defines the composite objective function applied during the second round of training to refine denoised images in sparse-view 3D Gaussian Splatting (3DGS) pipelines [S1]. It balances low-frequency agreement with high-frequency fidelity to enhance detail sharpness and texture fidelity while preserving structural consistency [S1]. It sets itself apart from sibling methods like [U-Net Based Denoising](12307-u-net-based-denoising.md) by explicitly decoupling the loss into coarse structural preservation and fine-grained perceptual detail terms, directly addressing the trade-off between noise suppression and over-sharpening of high-frequency textures [S1].

## How it works
The joint loss is applied during the second round of training, building on the appearance baseline established in the first round (typically unsupervised denoising) [S1]. The goal is to refine the network's output by jointly constraining the relationship between the denoised output and the rendered result under geometric reference [S1].

### Inputs and Outputs
*   **Inputs:** The reference input image $x$ (typically the output from the first round of denoising) and the current network prediction $\hat{x}$ [S1].
*   **Outputs:** A scalar loss value $L(\theta)$ used to update network parameters $\theta$ [S1].

### Data Structures
The loss operates on 2D image tensors $x$ and $\hat{x}$ over the pixel domain $\Omega$ [S1]. No volumetric data structures are required within the loss function itself [S1].

### Parameters
*   $\alpha \in [0,1]$: Weight balancing the coarse and fine loss terms. Typical value: $0.35$ [S1].
*   $\lambda_1$: Coefficient for overall pixel fidelity (robust distance). Typical value: $0.25$ [S1].
*   $\lambda_2$: Coefficient for structural similarity. Typical value: $0.5$ [S1].
*   $\lambda_3$: Coefficient for gradient consistency. Typical value: $0.15$ [S1].
*   $\lambda_4$: Coefficient for chroma consistency. Typical value: $0.05$ [S1].
*   $\lambda_5$: Coefficient for Total Variation regularization. Typical value: $0.05$ [S1].
*   $\epsilon$: Small constant for numerical stability in Charbonnier loss. Value not given in the sources.
*   $\sigma$: Standard deviation for Gaussian smoothing kernel $G_\sigma$. Value not given in the sources.

### Formulas
The total loss is a weighted sum of a low-frequency consistency term ($L_{coarse}$) and a detail consistency term ($L_{fine}$) [S1]:

$$
L(\theta) = \alpha L_{coarse}(\theta) + (1-\alpha) L_{fine}(\theta)
$$

**1. Low-Frequency Consistency Loss ($L_{coarse}$)**
This term compares the input and output after Gaussian smoothing to preserve tone and large-scale structure, preventing damage to global appearance [S1]. It uses the Charbonnier loss $\rho$ to suppress outlier noise influence [S1]:

$$
L_{coarse} = \frac{1}{|\Omega|} \sum_{p \in \Omega} \rho(G_\sigma(\hat{x})(p) - G_\sigma(x)(p))
$$

Where the Charbonnier loss $\rho$ is defined as:

$$
\rho(\delta) = \sqrt{\delta^2 + \epsilon^2}
$$

**2. Detail Consistency Loss ($L_{fine}$)**
This term focuses on preserving image details, textures, and edges while avoiding over-sharpening [S1]. It consists of five sub-terms:

$$
L_{fine} = \lambda_1 \rho(\hat{x} - x) + \lambda_2 (1 - SSIM(\hat{x}, x)) + \lambda_3 \|\nabla \hat{x} - \nabla x\| + \lambda_4 \|Chr(\hat{x}) - Chr(x)\| + \lambda_5 TV(\hat{x})
$$

*   $\rho(\hat{x} - x)$: Pixel-level robust distance (Charbonnier loss) for overall fidelity [S1].
*   $SSIM(\hat{x}, x)$: Structural Similarity Index Measure, measuring structural agreement [S1].
*   $\nabla \hat{x} - \nabla x$: Gradient consistency term, preserving edge direction and strength [S1].
*   $Chr(\hat{x}) - Chr(x)$: Chroma consistency term, reducing color shifts caused by viewpoint changes [S1].
*   $TV(\hat{x})$: Total Variation regularizer, acting as a balancer to limit high-frequency oscillation without over-weakening true edges [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mean(arr):
    """Compute arithmetic mean of a flat list."""
    return sum(arr) / len(arr)

def norm(vec):
    """Compute L2 norm of a flat list."""
    return math.sqrt(sum(v**2 for v in vec))

def gaussian_filter(image, sigma):
    """Apply 2D Gaussian smoothing [G]."""
    h, w = len(image), len(image[0])
    kernel_size = int(2 * math.ceil(3 * sigma) + 1)
    center = kernel_size // 2
    kernel = [[math.exp(-((i-center)**2 + (j-center)**2)/(2*sigma**2)) 
               for j in range(kernel_size)] for i in range(kernel_size)]
    k_sum = sum(sum(row) for row in kernel)
    kernel = [[c/k_sum for c in row] for row in kernel]
    
    padded = [[0.0]*(w+kernel_size-1) for _ in range(h+kernel_size-1)]
    for i in range(h):
        for j in range(w):
            padded[i+center][j+center] = image[i][j]
            
    out = [[0.0]*w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            val = 0.0
            for ki in range(kernel_size):
                for kj in range(kernel_size):
                    val += kernel[ki][kj] * padded[i+ki][j+kj]
            out[i][j] = val
    return out

def compute_ssim(img1, img2, window_size=11):
    """Compute Structural Similarity Index [G]."""
    h, w = len(img1), len(img1[0])
    C1, C2 = 1e-4, 1e-4
    ssim_val = 0.0
    count = 0
    for i in range(h - window_size + 1):
        for j in range(w - window_size + 1):
            win1 = [img1[i+di][j+dj] for di in range(window_size) for dj in range(window_size)]
            win2 = [img2[i+di][j+dj] for di in range(window_size) for dj in range(window_size)]
            mu1 = mean(win1); mu2 = mean(win2)
            var1 = mean([x**2 for x in win1]) - mu1**2
            var2 = mean([x**2 for x in win2]) - mu2**2
            cov = mean([x*y for x,y in zip(win1, win2)]) - mu1*mu2
            num = (2*mu1*mu2 + C1) * (2*cov + C2)
            den = (mu1**2 + mu2**2 + C1) * (var1 + var2 + C2)
            ssim_val += num / den
            count += 1
    return ssim_val / count

def compute_gradient(image):
    """Compute horizontal and vertical gradients via finite differences [G]."""
    h, w = len(image), len(image[0])
    gx = [[0.0]*w for _ in range(h)]
    gy = [[0.0]*w for _ in range(h)]
    for i in range(h):
        for j in range(w-1):
            gx[i][j] = image[i][j+1] - image[i][j]
    for i in range(h-1):
        for j in range(w):
            gy[i][j] = image[i+1][j] - image[i][j]
    return gx, gy

def extract_chroma(image):
    """Extract chroma representation (flattened image for 2D grayscale) [G]."""
    return [val for row in image for val in row]

def compute_total_variation(image):
    """Compute L1 Total Variation [G]."""
    h, w = len(image), len(image[0])
    tv = 0.0
    for i in range(h):
        for j in range(w-1):
            tv += abs(image[i][j+1] - image[i][j])
    for i in range(h-1):
        for j in range(w):
            tv += abs(image[i+1][j] - image[i][j])
    return tv

def joint_loss(x, x_hat, alpha=0.35, lambda_1=0.25, lambda_2=0.5, 
               lambda_3=0.15, lambda_4=0.05, lambda_5=0.05, 
               epsilon=1e-3, sigma=1.0):
    """
    Computes the Joint Loss for sparse-view 3DGS denoising.
    
    Args:
        x: Input reference image (list of lists of floats).
        x_hat: Denoised output image (list of lists of floats).
        alpha: Weight for coarse loss.
        lambda_1 to lambda_5: Weights for fine loss components.
        epsilon: Stability constant for Charbonnier loss.
        sigma: Standard deviation for Gaussian smoothing.
        
    Returns:
        Total loss scalar.
    """
    # 1. Low-Frequency Consistency Loss (L_coarse)
    x_smooth = gaussian_filter(x, sigma)
    x_hat_smooth = gaussian_filter(x_hat, sigma)
    
    diff_coarse = [x_hat_smooth[i][j] - x_smooth[i][j] 
                   for i in range(len(x)) for j in range(len(x[0]))]
    rho_coarse = [math.sqrt(d**2 + epsilon**2) for d in diff_coarse]
    L_coarse = mean(rho_coarse)
    
    # 2. Detail Consistency Loss (L_fine)
    
    # 2a. Pixel-level robust distance
    diff_fine = [x_hat[i][j] - x[i][j] for i in range(len(x)) for j in range(len(x[0]))]
    rho_fine = [math.sqrt(d**2 + epsilon**2) for d in diff_fine]
    term_pixel = lambda_1 * mean(rho_fine)
    
    # 2b. Structural Similarity (SSIM)
    ssim_val = compute_ssim(x_hat, x)
    term_ssim = lambda_2 * (1 - ssim_val)
    
    # 2c. Gradient Consistency
    gx_hat, gy_hat = compute_gradient(x_hat)
    gx, gy = compute_gradient(x)
    grad_diff = [gx_hat[i][j] - gx[i][j] for i in range(len(x)) for j in range(len(x[0]))]
    grad_diff += [gy_hat[i][j] - gy[i][j] for i in range(len(x)) for j in range(len(x[0]))]
    term_grad = lambda_3 * norm(grad_diff)
    
    # 2d. Chroma Consistency
    chr_hat = extract_chroma(x_hat)
    chr_x = extract_chroma(x)
    chr_diff = [u1-u2 for u1,u2 in zip(chr_hat, chr_x)]
    term_chroma = lambda_4 * norm(chr_diff)
    
    # 2e. Total Variation (TV) Regularization
    tv_val = compute_total_variation(x_hat)
    term_tv = lambda_5 * tv_val
    
    L_fine = term_pixel + term_ssim + term_grad + term_chroma + term_tv
    
    # 3. Total Joint Loss
    L_total = alpha * L_coarse + (1 - alpha) * L_fine
    
    return L_total
```

### Edge Cases and Pitfalls
*   **Low-Frequency Consistency Loss ($L_{coarse}$)**: Compares input and output after Gaussian smoothing to preserve tone and large-scale structure, preventing damage to global appearance [S1].
*   **Coefficient Imbalance**: Over-reliance on a single loss term may cause loss of detail or color shift; coefficients must be numerically balanced to trade off sharpness and stability [S1].
*   **High-Frequency Texture Artifacts**: In scenes with rich high-frequency textures (e.g., fern leaves), selecting viewpoints based on maximum Laplacian variance (sharpness) may cause local textures to become too abrupt, negatively affecting SSIM and LPIPS scores [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Preserves global appearance and tone while enhancing local detail sharpness and texture fidelity [S1]. The Charbonnier loss suppresses outlier noise influence, and TV regularization prevents noise reappearance [S1].
*   **Limitations:** May over-sharpen high-frequency details in specific scenes (e.g., ferns) if viewpoint selection is not robust [S1]. Requires careful tuning of $\alpha$ and $\lambda$ coefficients [S1].
*   **When to use:** Suitable for the second round of training in sparse-view 3DGS denoising where structural consistency and detail refinement are critical [S1].
*   **When not to use:** Not suitable for the first round of unsupervised denoising, which typically uses different objectives (e.g., N2V) [S1].

## Background
The Joint Loss was introduced in the "Denoise-GS" method, a self-supervised denoising approach for sparse-view 3D Gaussian Splatting [S1]. It was developed to refine first-round denoised images by balancing low-frequency agreement with high-frequency fidelity [S1]. The method builds on a two-round training strategy: the first round performs unsupervised denoising (e.g., using N2V-UNet), and the second round refines the output using this joint perceptual loss [S1]. The approach was evaluated on the LLFF dataset, comparing against 3DGS, Mip-Splatting, Scaffold-GS, and InstantSplat [S1].

## Sources
[S1] Denoise-GS: Self-Supervised Denoising for Sparse-View 3D Gaussian Splatting., https://doi.org/10.3390/s26020651, fetched 2026-10-26
