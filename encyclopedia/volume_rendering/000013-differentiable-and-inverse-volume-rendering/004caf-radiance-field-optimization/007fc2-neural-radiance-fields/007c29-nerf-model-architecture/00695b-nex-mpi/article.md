# NeX-MPI

Also called: NeX, NeX MPI with Neural Basis Expansion, Neural Basis Expansion MPI, Neural Basis Expansion for MPI

## Overview
NeX-MPI is a novel view synthesis method that combines Multiplane Image (MPI) parameterization with an MLP scene representation, specifically designed to model view-dependent effects (such as reflections and refractions) in real time [S1, unofficial][S2]. Unlike standard MPIs, which are limited to diffuse surfaces due to the brightness constancy assumption, NeX-MPI parameterizes pixel color as a linear combination of globally learned basis functions dependent on the viewing direction [S2]. This approach enables real-time rendering speeds (>1000x faster than NeRF) while maintaining high fidelity on non-Lambertian surfaces [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M_{img}$ calibrated input images (typically $\ge 12$) of a forward-facing scene [S2].
*   **Outputs:** A cached 3D MPI grid consisting of alpha planes and view-dependent color planes, allowing real-time rendering of novel views via homography warping and alpha compositing [S1, unofficial][S2].

**Data Structures:**
The scene is represented as an MPI with $D$ planes [S2]. Each plane $d$ contains an alpha image $\alpha_d \in \mathbb{R}^{H \times W}$ and a color image $c_d \in \mathbb{R}^{H \times W \times 3}$ ordered from back to front [S2]. The RGB values are not stored directly but are computed from coefficients and basis functions [S2]. To reduce memory and computation, every $M$ consecutive planes share the same set of reflectance coefficients $\{K_0, \dots, K_N\}$, but maintain distinct alpha values [S2]. In experiments, $D=192$ and $M=12$ [S2].

**Network Architectures:**
Two separate Multilayer Perceptrons (MLPs) are used:

1.  **Coefficient Network ($F_\theta$):**
    *   **Purpose:** Predicts per-pixel parameters given spatial coordinates [S2].
    *   **Input:** Pixel coordinate vector $x = (x, y, d)$, where $(x,y)$ are pixel coordinates and $d$ is the plane index [S2].
    *   **Encoding:** Hierarchical positional encoding [S2].
        *   $x, y$ encoded to 20 dimensions each [S2].
        *   $d$ encoded to 16 dimensions [S2].
        *   Total input dimension: 56 [S2].
    *   **Architecture:** 6 Fully Connected (FC) layers with LeakyReLU activations. Hidden size: 384 [S2].
    *   **Output:** Alpha transparency $\alpha$ (via Sigmoid) and reflectance coefficients $K = [k_1, \dots, k_N]$ (via Tanh) [S2].
    *   **Note:** The base color coefficient $k_0$ is **not** predicted by $F_\theta$ but is stored explicitly as a learnable parameter [S2].

2.  **Basis Function Network ($G_\phi$):**
    *   **Purpose:** Predicts global view-dependent basis functions [S2].
    *   **Input:** Normalized viewing direction vector $v = (v_x, v_y, v_z)$ [S2].
    *   **Encoding:** Positional encoding with 12 dimensions (6 for $v_x$, 6 for $v_y$) [S2].
    *   **Architecture:** 3 FC layers with LeakyReLU activations. Hidden size: 64 [S2].
    *   **Output:** $N$ basis function values $H = [H_1, \dots, H_N]$ [S2]. In experiments, $N=8$ [S2].

**Rendering Formula:**
The color $C_p(v)$ for a pixel $p$ at viewing direction $v$ is computed as [S2]:
$$
C_p(v) = k_{0p} + \sum_{n=1}^{N} k_{np} H_n(v)
$$
where $k_{0p}$ is the explicit base color, $k_{np} \in \mathbb{R}^3$ are the reflectance coefficients predicted by $F_\theta$, and $H_n(v) \in \mathbb{R}$ are the basis functions predicted by $G_\phi$ [S2].

The final image is rendered using the composite operator $O$ over all $D$ planes, ordered from back to front [S2]:
$$
\hat{I} = O(W(A), W(C)) = \sum_{d=1}^{D} c_d T_d(A)
$$
where $W$ is a homography warping function, $c_d$ is the color of plane $d$, and $T_d(A)$ is the transmittance:
$$
T_d(A) = \alpha_d \prod_{i=d+1}^{D} (1 - \alpha_i)
$$
[S2].

**Training Algorithm:**
The model is trained by minimizing the reconstruction loss between rendered images and ground truth [S2]. The loss combines an L2 pixel difference and an L1 gradient difference weighted by $\omega$, plus a total variation regularizer on $K_0$ weighted by $\gamma$ [S2].

**Parameters:**
*   **MPI Layers ($D$):** 192 [S2].
*   **Coefficient Sharing ($M$):** 12 [S2].
*   **Basis Functions ($N$):** 8 [S2].
*   **Optimizer:** Adam [S2].
*   **Learning Rates:** 0.01 for $K_0$; 0.001 for $\theta$ and $\phi$ [S2].
*   **LR Decay:** Factor 0.1 every 1,333 epochs [S2].
*   **Epochs:** 4,000 [S2].
*   **Batch Size:** 1 (scene-wise) [S2].
*   **Sampling:** 8,000 pixels sampled per iteration [S2].
*   **Loss Weights:** $\omega = 0.05$ (gradient loss weight), $\gamma = 0.03$ (TV regularizer weight) [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_nex_mpi(input_images, max_iter=4000, D=192, M=12, N=8, H=1008, W=756):
    # 1. Initialization
    theta = np.zeros((56, 384)) # F_theta weights
    phi = np.zeros((12, 64))    # G_phi weights
    K0 = np.random.randn(H, W, 3) # Base color coefficients (H x W x 3)
    
    # Pre-compute pixel coordinates X for all pixels in the reference view
    X = np.zeros((H * W, 3))
    for i in range(H):
        for j in range(W):
            X[i * W + j] = [j, i, 0] # d=0 for reference view
            
    # 2. Training Loop
    for iteration in range(max_iter):
        # Sample a random training image I_i
        idx = np.random.randint(len(input_images))
        I_i = input_images[idx]
        
        # 3. Forward Pass: Compute MPI Parameters
        # F_theta predicts alpha and coefficients K
        alpha_pred, K_pred = F_theta(X, theta)
        # K_pred shape: (H, W, N, 3)
        
        # Compute viewing direction V_i for the sampled image
        # V_i = (X - center_of_projection) / ||X - center_of_projection||
        center = np.array([W/2, H/2, 1.0])
        V_i = X - center
        V_i = V_i / np.linalg.norm(V_i, axis=1, keepdims=True)
        
        # G_phi predicts basis functions H
        H_pred = G_phi(V_i, phi)
        
        # Compute view-dependent color C
        # C = K0 + sum(k_n * H_n)
        C_pred = K0.copy()
        for n in range(N):
            C_pred += K_pred[:, :, n, :] * H_pred[:, :, n, np.newaxis]
        
        # 4. Rendering
        # Warp alpha and color planes to the target view using homography W_i
        A_warped = np.zeros((H, W, D))
        C_warped = np.zeros((H, W, D, 3))
        for d in range(D):
            A_warped[:, :, d] = warp_plane(alpha_pred[:, :, d], d, center)
            C_warped[:, :, d, :] = warp_plane(C_pred[:, :, d, :], d, center)
        
        # Composite the planes from back to front
        I_hat_i = np.zeros_like(I_i)
        transmittance = 1.0
        for d in range(D - 1, -1, -1):
            alpha_d = A_warped[:, :, d]
            c_d = C_warped[:, :, d, :]
            I_hat_i += c_d * alpha_d * transmittance
            transmittance *= (1.0 - alpha_d)
        
        # 5. Loss Computation
        # Reconstruction loss: L2 + Gradient L1
        L_rec = np.mean((I_hat_i - I_i) ** 2) + 0.05 * np.mean(np.abs(grad(I_hat_i) - grad(I_i)))
        
        # Total Variation regularizer on explicit K0
        L_tv = np.mean(np.abs(K0[1:, :, :] - K0[:-1, :, :])) + np.mean(np.abs(K0[:, 1:, :] - K0[:, :-1, :]))
        
        L_total = L_rec + 0.03 * L_tv
        
        # 6. Optimization
        theta, phi, K0 = update_parameters(theta, phi, K0, L_total)
        
    return K0, alpha_pred, K_pred, H_pred

# Helper functions defined for self-containment
def F_theta(X, theta):
    # Standard MLP forward pass with positional encoding and activations
    # Returns alpha (sigmoid) and K (tanh)
    pass

def G_phi(V, phi):
    # Standard MLP forward pass with positional encoding and activations
    # Returns basis functions H
    pass

def warp_plane(plane, depth, center):
    # Applies homography warping based on depth and camera center
    pass

def grad(img):
    # Computes image gradient
    pass

def update_parameters(theta, phi, K0, loss):
    # Performs Adam optimizer step
    pass
```

**Edge Cases and Pitfalls:**
*   **Non-Lambertian Surfaces:** Standard MPIs fail on glass/ceramics due to brightness constancy violations, resulting in dull appearance or breakdown [S2]. NeX-MPI addresses this via neural basis expansion [S2].
*   **Warping Artifacts:** Blending multiple view-independent MPIs (as in LLFF) causes warping artifacts [S2]. NeX-MPI uses a single MPI with view-dependent colors to avoid this [S2].
*   **Blurry Details:** MLPs predicting coefficients ($k_n$) lack high-frequency detail [S2]. Storing $k_0$ explicitly and optimizing it with Total Variation regularization preserves fine detail [S2].
*   **Overfitting:** Direct optimization of MPI parameters leads to noise [S2]. Using MLPs as deep priors regularizes these parameters to the span of the network's output, preventing arbitrary values [S2].

## Operating characteristics
*   **Rendering Speed:** Real-time. Achieves >300 FPS on NVIDIA RTX 2080Ti via WebGL/OpenGL fragment shaders [S2]. This is >1000x faster than NeRF (which takes ~55 seconds per frame on the same hardware) [S2].
*   **Computational Cost:** 0.16 MFLOPs per pixel for rendering, compared to NeRF's 226 MFLOPs [S2].
*   **Training Time:** Approximately 18 hours on a single NVIDIA V100 for a scene with 17 input images (1008x756 resolution) [S2].
*   **Memory:** The cached MPI grid is compact due to coefficient sharing ($M=12$) [S2]. The explicit storage of $K_0$ and the MLP weights is significantly smaller than storing full volumetric grids for high-resolution scenes [S2].
*   **Strengths:** Real-time rendering, handles complex view-dependent effects (specular highlights, refraction), sharp details in uniform regions [S2].
*   **Limitations:** Boundary distortions may occur near image edges compared to NeRF [S2]. Limited to forward-facing captures (typically $\ge 12$ images) [S2].

## Background
NeX-MPI was introduced by Wizadwongsa et al. in 2021 [S2]. It builds upon the Multiplane Image (MPI) representation by Zhou et al. and addresses its limitation regarding view-dependent effects [S2]. The method leverages the concept of neural basis expansion, similar to techniques in precomputed radiance transfer and light field factorization, but implements it using neural networks for both basis functions and coefficients [S2]. It was evaluated on the Real Forward-Facing dataset and a new "Shiny" dataset designed to test challenging view-dependent effects like rainbow reflections on CDs [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] NeX: Real-time View Synthesis with Neural Basis Expansion, https://doi.org/10.1109/cvpr46437.2021.00843, fetched 2026-10-26
