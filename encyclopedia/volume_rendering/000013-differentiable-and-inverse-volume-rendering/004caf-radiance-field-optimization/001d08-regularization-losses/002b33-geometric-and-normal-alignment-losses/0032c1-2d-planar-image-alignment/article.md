# 2D Planar Image Alignment

Also called: Joint optimization of 2D image content and per-patch homography warps

## Overview
2D Planar Image Alignment is a simplified joint optimization framework for aligning overlapping 2D image patches by simultaneously learning a continuous 2D image field and per-patch homography transformations [S1][S2, unofficial]. It serves as a simpler example of joint optimization to study pose-content coupling without the overhead of 3D ray marching or non-Lambertian surface complexities [S1][S2, unofficial][S3, unofficial]. It differs from its siblings by operating strictly in 2D planar space with homography warps rather than 3D volumetric or neural field representations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $L_{2d}$ overlapping image patches $\mathcal{I}_{2d} = \{I_1, \dots, I_{L_{2d}}\}$ cropped from a ground truth image [S2, unofficial].
*   **Outputs:** A learned 2D image field $F_{2d}: \mathbb{R}^2 \rightarrow \mathbb{R}^2$ and a set of homography parameters $\mathcal{P}_{2d} = \{P_1, \dots, P_{L_{2d}}\}$ [S2, unofficial].

**Data Structures:**
1.  **Homography Parameters ($\mathcal{P}_{2d}$):** Each $P_i$ is parameterized using the Lie algebra $\mathfrak{sl}(3)$ [S1][S2, unofficial]. Initialization is set to zero vector $\vec{0}$ [S2, unofficial].
2.  **Image Field Representation ($F_{2d}$):** Represented by a 2D decomposed low-rank tensor $\mathcal{T}_{2d} \in \mathbb{R}^{h \times w}$, where $h, w$ are the image dimensions [S1][S2, unofficial]. The tensor is decomposed into $R$ components:
    $$ \mathcal{T}_{2d} = \sum_{r=1}^{R} v_r^X \otimes v_r^Y $$
    where $v_r^X \in \mathbb{R}^w$ and $v_r^Y \in \mathbb{R}^h$ are 1D vectors, and $\otimes$ denotes the outer product [S1][S2, unofficial].
3.  **Gaussian Kernel ($\mathcal{N}_{2d}$):** A 2D Gaussian kernel used to filter the tensor to prevent overfitting [S1][S2, unofficial]. It is constructed as the outer product of two 1D kernels:
    $$ \mathcal{N}_{2d}(\sigma) = \mathcal{N}_{1d}(\sigma) \otimes \mathcal{N}_{1d}(\sigma) $$
    where $\mathcal{N}_{1d}(\sigma) \in \mathbb{R}^{L_N}$ is discretely sampled from a continuous Gaussian distribution and clamped to a maximum value of 1.0 [S2, unofficial].

**Numbered Steps:**
1.  **Initialize:** Set homography parameters $\mathcal{P}_{2d}$ to zero vectors [S2, unofficial]. Initialize the low-rank tensor components $v_r^X, v_r^Y$ for the image field [S2, unofficial].
2.  **Construct Kernel:** Generate the 1D Gaussian kernel $\mathcal{N}_{1d}(\sigma)$ based on the current bandwidth $\sigma$ [S2, unofficial]. If $\sigma < 0.001$, assign $\mathcal{N}_{1d}(\sigma)$ to a discrete impulse function $\delta$ to avoid numerical instability [S2, unofficial]. Construct $\mathcal{N}_{2d}(\sigma)$ via outer product [S2, unofficial].
3.  **Filter Tensor:** Compute the continuous image field $F_{2d}(x)$ by convolving the tensor $\mathcal{T}_{2d}$ with the 2D Gaussian kernel $\mathcal{N}_{2d}$ [S1][S2, unofficial]:
    $$ F_{2d}(x) = (\mathcal{N}_{2d} *_{2d} \mathcal{T}_{2d})(x) $$
    This operation is performed via component-wise linear interpolation of the decomposed tensor followed by convolution [S1][S2, unofficial].
4.  **Warp Coordinates:** For each patch $i$ and pixel coordinate $u \in \mathcal{U}_{2d}$ (the set of all 2D coordinates in the patch), compute the warped coordinate:
    $$ u' = W_{2d}(P_i, u) $$
    where $W_{2d}$ maps the coordinate $u$ on the ground truth image into the transformed coordinate on patch $I_i$ using the homography $P_i \in \mathfrak{sl}(3)$ [S2, unofficial].
5.  **Compute Loss:** Calculate the reconstruction loss $\mathcal{L}_{2d}$ by comparing the sampled field value at the warped coordinate against the input patch pixel color $I_{i,u}$:
    $$ \mathcal{L}_{2d}(F_{2d}, \mathcal{P}_{2d}) = \sum_{i=1}^{L_{2d}} \sum_{u \in \mathcal{U}_{2d}} \| F_{2d}(W_{2d}(P_i, u)) - I_{i,u} \|_2^2 $$
    [S1][S2, unofficial].
6.  **Optimize:** Perform gradient-based optimization to minimize $\mathcal{L}_{2d}$ with respect to both the tensor components (defining $F_{2d}$) and the homography parameters $\mathcal{P}_{2d}$ [S1][S2, unofficial].

**Formulas:**
*   **Reconstruction Loss:**
    $$ \mathcal{L}_{2d}(F_{2d}, \mathcal{P}_{2d}) = \sum_{i=1}^{L_{2d}} \sum_{u \in \mathcal{U}_{2d}} \| F_{2d}(W_{2d}(P_i, u)) - I_{i,u} \|_2^2 $$
    [S1][S2, unofficial].
*   **Image Field Definition:**
    $$ F_{2d}(x) = \left(\mathcal{N}_{2d} *_{2d} \sum_{r=1}^{R} v_r^X \otimes v_r^Y \right)(x) $$
    [S1][S2, unofficial].
*   **1D Kernel Sampling:**
    $$ \mathcal{N}_{1d}(\sigma)[x] = \begin{cases} \min\left(1, \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{x^2}{2\sigma^2}}\right) & \text{if } \sigma > 0.0001 \\ 2 \cdot \mathcal{N}_{1d}(\sigma) & \text{otherwise} \end{cases} $$
    [S2, unofficial]. Note: The source specifies a numerical instability guard at $\sigma < 0.001$ that overrides the fallback rule by assigning the kernel to a discrete impulse function $\delta$ [S2, unofficial].

**Parameters:**
*   **Kernel Bandwidth ($\sigma$):** Controls the filtering strength [S2, unofficial]. A coarse-to-fine training schedule may change $\sigma$ continuously [S2, unofficial].
*   **Rank ($R$):** Number of components in the low-rank decomposition [S1][S2, unofficial].

**Pitfalls:**
*   **Numerical Instability:** When $\sigma < 0.001$, the Gaussian sampling becomes numerically unstable [S2, unofficial]. The source specifies assigning $\mathcal{N}_{1d}(\sigma)$ to the discrete impulse function $\delta$ in this regime [S2, unofficial].
*   **Overfitting:** Naive application of low-rank tensors lacks internal bias, limiting the spectrum of the learned signal [S1][S2, unofficial]. Filtering with the Gaussian kernel is required to avoid overfitting [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def convolve_1d(signal, kernel):
    """Standard 1D convolution with 'same' padding."""
    out_len = len(signal)
    k_len = len(kernel)
    pad = k_len // 2
    padded = np.pad(signal, (pad, pad), mode='edge')
    result = np.zeros(out_len)
    for i in range(out_len):
        result[i] = np.sum(padded[i:i+k_len] * kernel)
    return result

def generate_1d_kernel(sigma, L_N):
    """Generates a 1D Gaussian kernel of size L_N. Handles numerical instability for small sigma."""
    if sigma < 0.001:
        kernel = np.zeros(L_N)
        center = L_N // 2
        kernel[center] = 1.0
        return kernel
    
    x = np.arange(-L_N // 2 + 1, L_N // 2 + 1)
    val = (1.0 / np.sqrt(2 * np.pi * sigma**2)) * np.exp(-x**2 / (2 * sigma**2))
    return np.minimum(1.0, val)

def generate_2d_kernel(sigma, L_N):
    """Generates 2D kernel as outer product of two 1D kernels."""
    n1d = generate_1d_kernel(sigma, L_N)
    return np.outer(n1d, n1d)

def exp_map_sl3_to_homography(P_i):
    """[G] Computes the 3x3 homography matrix from sl(3) Lie algebra parameters.
    Standard implementation uses the matrix exponential exp(P_i) or a Taylor series approximation."""
    # Placeholder for standard Lie group exponential map
    return np.eye(3) 

def warp_coordinate_homography(u, P_i):
    """Warps 2D coordinate u using homography P_i."""
    H = exp_map_sl3_to_homography(P_i)
    u_homo = np.array([u[0], u[1], 1.0])
    u_warped_homo = H @ u_homo
    return u_warped_homo[:2] / u_warped_homo[2]

def sample_field(v_X, v_Y, x, sigma, L_N):
    """Samples the filtered 2D image field F_2d(x) at continuous coordinate x."""
    n1d = generate_1d_kernel(sigma, L_N)
    v_X_filt = convolve_1d(v_X, n1d)
    v_Y_filt = convolve_1d(v_Y, n1d)
    filtered_tensor = np.outer(v_X_filt, v_Y_filt)
    
    x_int, x_frac = np.divmod(x[0], 1.0)
    y_int, y_frac = np.divmod(x[1], 1.0)
    x_int, y_int = int(x_int), int(y_int)
    
    x1, y1 = min(x_int, filtered_tensor.shape[0]-2), min(y_int, filtered_tensor.shape[1]-2)
    x2, y2 = x1 + 1, y1 + 1
    
    val = ((1-x_frac)*(1-y_frac)*filtered_tensor[x1, y1] +
           x_frac*(1-y_frac)*filtered_tensor[x2, y1] +
           (1-x_frac)*y_frac*filtered_tensor[x1, y2] +
           x_frac*y_frac*filtered_tensor[x2, y2])
    return val

def compute_loss(patches, P_2d, T_2d_components, sigma, L_N):
    """Computes L_2d(F_2d, P_2d) over all patches and pixels."""
    loss = 0.0
    L_2d = len(patches)
    
    for i in range(L_2d):
        I_i = patches[i]
        P_i = P_2d[i]
        h, w = I_i.shape[:2]
        
        for y in range(h):
            for x in range(w):
                u = np.array([x, y])
                u_warped = warp_coordinate_homography(u, P_i)
                
                field_val = 0.0
                for r in range(len(T_2d_components)):
                    v_X, v_Y = T_2d_components[r]
                    field_val += sample_field(v_X, v_Y, u_warped, sigma, L_N)
                
                I_gt = I_i[y, x]
                diff = field_val - I_gt
                loss += np.sum(diff**2)
                
    return loss
```

## Subtopics

### 2D Image Field Homography Estimation
A 2D variant of radiance field estimation designed for homography-based panorama stitching [S3, unofficial]. It uses a 2D coordinate network to render a stitched image and aligns training patches by warping pixels to a randomly selected reference crop using composed homographies $H'_{ri} = H_r^{-1} \cdot H_i$ [S3, unofficial]. Unlike the basic alignment loss which minimizes pixel-wise L2 error, this variant penalizes color constancy of backward warps to the reference crop using a Huber function, minimized alongside rendering MSE [S3, unofficial]. It is chosen when the goal is panorama stitching with unknown camera poses, discarding 3D occlusion complexities [S3, unofficial]. Evaluation uses scale noise $H \in \{0.05, 0.1, 0.15\}$ and fixed translation noise of 0.2 [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of patches $L_{2d}$, patch resolution, and the rank $R$ of the tensor decomposition [S1][S2, unofficial]. The convolution and warping operations are performed per pixel per iteration [S2, unofficial].
*   **Memory Complexity:** Proportional to the size of the low-rank tensor components ($R \times (h + w)$) and the storage of the image patches [S1][S2, unofficial].
*   **Strengths:** Provides a simplified, computationally tractable environment to study joint optimization of pose and content [S3, unofficial]. It avoids the complexities of 3D rendering, occlusion, and non-Lambertian surfaces [S3, unofficial].
*   **Limitations:** Limited to planar patches where homography is a valid approximation [S2, unofficial]. Does not generalize directly to full 3D volumetric scenes without extension [S1][S2, unofficial].
*   **When to use:** As a baseline or diagnostic tool for direct alignment methods in NeRF learning [S3, unofficial]. Useful for understanding the coupling between geometric parameters and field representation [S3, unofficial].

## Background
The method originates from research into improving robustness for joint optimization of camera poses and decomposed low-rank tensorial radiance fields [S1][S2, unofficial]. It builds on the observation that 1D, 2D, and 3D alignment problems share similar computational properties [S1]. The 2D variant was introduced to mimic 3D joint optimization in a simpler setting, allowing for the analysis of direct alignment techniques without the overhead of 3D ray marching [S1][S2, unofficial]. It is closely related to the BARF (Blind Aligned Radial Filtering) method for 2D image field and homography estimation [S3, unofficial].

## Sources
[S1] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S2] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S3] ACCV 2024 Open Access Repository, https://openaccess.thecvf.com/content/ACCV2024/html/Garg_Direct_Alignment_for_Robust_NeRF_Learning_ACCV_2024_paper.html, fetched 2026-10-29 (unofficial)
