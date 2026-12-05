# NeX-MPI
Also called: NeX, NeX MPI with Neural Basis Expansion, Neural Basis Expansion MPI, Neural Basis Expansion for MPI

## Overview
NeX-MPI is a novel view synthesis method that combines Multiplane Image (MPI) parameterization with an MLP scene representation to model view-dependent effects in real time [S1, unofficial][S2]. It solves the limitation of standard MPIs, which assume Lambertian surfaces and fail on non-Lambertian objects like glass or ceramics, by parameterizing pixel color as a linear combination of globally learned neural basis functions [S2]. Unlike NeRF, which requires expensive per-pixel network inference for rendering, NeX-MPI precomputes its representation into a cached MPI grid, enabling real-time rendering speeds (>1000x faster than NeRF) while maintaining state-of-the-art quality on forward-facing scenes [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N_{img}$ calibrated input images (typically $\ge 12$) of a forward-facing scene [S2].
*   **Outputs:** A cached Multiplane Image (MPI) consisting of depth planes, where each plane contains alpha transparency and view-dependent color coefficients [S2]. The system renders novel views by warping these planes and compositing them [S2].

**Data Structures:**
1.  **MPI Grid:** Consists of $D$ planar images ordered from back to front [S2]. Each plane $d$ has dimensions $H \times W$ [S2].
    *   **Alpha Plane ($A$):** $\alpha_d \in \mathbb{R}^{H \times W \times 1}$ [S2].
    *   **Color Plane ($C$):** $c_d \in \mathbb{R}^{H \times W \times 3}$ [S2].
    *   **Coefficient Sharing:** To reduce memory and computation, every $M$ consecutive planes share the same set of reflectance coefficients $\{K_0, \dots, K_N\}$, but maintain distinct alpha values [S2]. In experiments, $D=192$ and $M=12$ [S2].
2.  **MLP Parameters:**
    *   $\theta$: Parameters for $F_\theta$, predicting per-pixel coefficients [S2].
    *   $\phi$: Parameters for $G_\phi$, predicting global basis functions [S2].
    *   $K_0$: Explicitly stored learnable base color parameters (not predicted by MLP) [S2].

**Positional Encoding:**
Inputs are mapped to higher dimensions using hierarchical positional encoding $\gamma(\cdot)$ [S1, unofficial][S2]:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$
*   For $F_\theta$ input $x=(x,y,d)$: $x,y$ encoded to 20 dims each, $d$ to 16 dims [S2]. Total input dim: 56 [S2].
*   For $G_\phi$ input $v=(v_x, v_y)$: $v_x, v_y$ encoded to 6 dims each [S2]. Total input dim: 12 [S2].

**Network Architectures:**
1.  **Coefficient Network ($F_\theta$):**
    *   Input: $\gamma(x)$ (56 dims) [S2].
    *   Architecture: 6 Fully Connected (FC) layers with LeakyReLU activations, 384 hidden nodes each [S2].
    *   Output: $\alpha$ (sigmoid activation) and coefficients $K = [K_1, \dots, K_N]$ (tanh activation) [S2].
2.  **Basis Network ($G_\phi$):**
    *   Input: $\gamma(v)$ (12 dims) [S2].
    *   Architecture: 3 FC layers with LeakyReLU activations, 64 hidden nodes each [S2].
    *   Output: Basis functions $H = [H_1, \dots, H_N]$ (8 dimensions in experiments) [S2].

**Rendering Formula:**
The color for a pixel $p$ at viewing direction $v$ is approximated by neural basis expansion [S2]:
$$ C_p(v) = k_{0p} + \sum_{n=1}^{N} k_{np} H_n(v) $$
where $k_{0p}$ is the explicit base color, $k_{np} \in \mathbb{R}^3$ are reflectance coefficients predicted by $F_\theta$, and $H_n(v) \in \mathbb{R}$ are basis functions predicted by $G_\phi$ [S2].

The final rendered image $\hat{I}$ is computed using the composite operator $O$ over all $D$ planes [S2]:
$$ \hat{I} = O(W(A), W(C)) = \sum_{d=1}^{D} c_d T_d(A) $$
where $W$ is a homography warping function that warps planes to the target view, and $T_d(A)$ is the transmittance [S2]:
$$ T_d(A) = \alpha_d \prod_{i=d+1}^{D} (1 - \alpha_i) $$

**Training Algorithm:**
The model is trained by minimizing the reconstruction loss between rendered images and ground truth [S2].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_nex_mpi(input_images, max_iter=4000, omega=0.05, gamma=0.03):
    # Initialize parameters
    theta, phi = init_MLPs()
    K0 = init_explicit_base_color()
    X = precompute_pixel_coordinates()
    
    for iteration in range(max_iter):
        # Sample a training image
        I_i = sample_image(input_images)
        
        # Compute coefficients from spatial coordinates
        A, K = F_theta(X, theta)  # A: alphas, K: [K_1, ..., K_N]
        
        # Compute viewing directions
        V_i = (X - center_of_projection(I_i)) / norm(X - center_of_projection(I_i))
        
        # Compute global basis functions from viewing directions
        H = G_phi(V_i, phi)
        
        # Compute view-dependent color planes (dot product over basis dimension N)
        C = K0 + (K @ H)
        
        # Render image via homography warping and alpha compositing
        A_warped = warp_homography(A, I_i)
        C_warped = warp_homography(C, I_i)
        I_hat_i = composite_operator(A_warped, C_warped)
        
        # Compute loss
        L_rec = l2_loss(I_hat_i, I_i) + omega * l1_gradient_loss(I_hat_i, I_i)
        L_tv = total_variation(K0)
        L = L_rec + gamma * L_tv
        
        # Update parameters
        theta, phi, K0 = adam_update(theta, phi, K0, L)

def composite_operator(A_planes, C_planes):
    # Alpha compositing from back to front (planes ordered back to front)
    rendered = np.zeros_like(C_planes[0])
    for d in range(len(A_planes) - 1, -1, -1):
        alpha = A_planes[d]
        color = C_planes[d]
        rendered = color * alpha + rendered * (1 - alpha)
    return rendered

def warp_homography(planes, target_view):
    # Warps each plane in planes to the target view using precomputed homography matrices
    return [warp_plane_to_target(plane, target_view) for plane in planes]
```

**Parameters and Typical Values:**
*   **MPI Layers ($D$):** 192 [S2].
*   **Coefficient Sharing ($M$):** 12 [S2].
*   **Basis Functions ($N$):** 8 [S2].
*   **Optimizer:** Adam [S2].
*   **Learning Rate:** 0.01 for $K_0$, 0.001 for $\theta$ and $\phi$ [S2]. Decay factor 0.1 every 1,333 epochs [S2].
*   **Loss Weights:** $\omega = 0.05$ (gradient loss), $\gamma = 0.03$ (TV regularizer) [S2].
*   **Sampling:** 8,000 pixels sampled per iteration [S2].
*   **Epochs:** 4,000 [S2].

**Edge Cases and Pitfalls:**
*   **Non-Lambertian Surfaces:** Standard MPIs fail on glass/ceramics due to brightness constancy violations [S2].
*   **Warping Artifacts:** Blending multiple view-independent MPIs causes artifacts [S2].
*   **Blurry Details:** MLPs predicting coefficients lack high-frequency detail [S2].
*   **Overfitting:** Direct optimization of MPI parameters leads to noise [S2].
*   **Boundary Distortion:** NeX may exhibit boundary distortions compared to NeRF in some scenes [S2].

## Operating characteristics
*   **Time Complexity:** Training is intensive (e.g., 18 hours on NVIDIA V100 for 17 images) [S2]. Rendering is real-time because the representation is cached as an MPI and rendered via standard homography warping and compositing in fragment shaders [S1, unofficial][S2].
*   **Memory Complexity:** Depends on $D$ and $M$ [S2]. With $D=192$ and $M=12$, memory is significantly lower than storing full MLP outputs for every pixel at every depth, as coefficients are shared [S2].
*   **Performance:** On the Real Forward-Facing dataset, NeX achieves PSNR 27.26, SSIM 0.904, LPIPS 0.178, outperforming NeRF (26.76, 0.883, 0.246) [S2]. On the Shiny dataset, it achieves PSNR 26.45, SSIM 0.890, LPIPS 0.165, outperforming NeRF (25.60, 0.851, 0.259) [S2].
*   **Speed:** Rendering is >1000x faster than NeRF (300 FPS vs 55 sec/frame on RTX 2080Ti) [S2].
*   **Compute:** Rendering uses 0.16 MFLOPs/pixel vs NeRF's 226 MFLOPs/pixel [S2].
*   **Strengths:** Real-time rendering, handles view-dependent effects (reflections, refractions), sharp details in uniform regions [S2].
*   **Limitations:** Limited to forward-facing captures; potential boundary distortions; requires calibration of input images [S2].

## Background
NeX-MPI was introduced by Suttisak Wizadwongsa, Pakkapon Phongthawee, Supasorn Suwajanakorn, and Jiraphon Yenphraphai from VISTEC, Thailand, in 2021 [S2]. It builds upon the Multiplane Image (MPI) representation by Zhou et al. [53] and addresses the limitations of standard MPIs regarding non-Lambertian surfaces [S2]. The method was evaluated on the Real Forward-Facing dataset and a new "Shiny" dataset designed to test view-dependent modeling limits [S2]. It is implemented in OpenGL/WebGL for real-time demos [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] NeX: Real-time View Synthesis with Neural Basis Expansion, https://doi.org/10.1109/cvpr46437.2021.00843, fetched 2026-10-26
