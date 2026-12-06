# NeX-MPI

Also called: NeX, NeX MPI with Neural Basis Expansion, Neural Basis Expansion MPI, Neural Basis Expansion for MPI

## Overview
NeX-MPI is a novel view synthesis method that combines Multiplane Image (MPI) parameterization with an MLP scene representation to model view-dependent effects in real time [S1, unofficial][S2]. It solves the limitation of standard MPIs, which assume Lambertian surfaces and fail on non-Lambertian objects like glass or ceramics, by parameterizing pixel color as a linear combination of globally learned neural basis functions [S2]. Unlike NeRF, which requires expensive per-pixel network inference for every frame, NeX-MPI precomputes its representation into a cached 3D grid, allowing real-time rendering of novel views [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated input images (typically $\ge 12$) of a forward-facing scene [S2].
*   **Outputs:** A cached 3D MPI grid containing alpha transparency and view-dependent color coefficients, allowing real-time rendering of novel views [S1, unofficial][S2].

**Data Structures:**
The scene is represented as an MPI consisting of $D$ planar images ordered from back to front [S2]. Each plane $i$ contains:
*   Alpha image $\alpha_i \in \mathbb{R}^{H \times W \times 1}$ [S2].
*   Color data $C_i \in \mathbb{R}^{H \times W \times 3}$, where each pixel's color is defined by a base color and view-dependent coefficients [S2].

**Neural Networks:**
Two MLPs are used to predict MPI parameters from spatial coordinates and viewing direction [S2].

1.  **Coefficient MLP ($F_\theta$):**
    *   **Input:** Pixel coordinates $(x, y)$ and plane depth $d$ [S2].
    *   **Encoding:** Positional encoding is applied. $x, y$ are encoded to 20 dimensions each; $d$ is encoded to 16 dimensions [S2].
    *   **Architecture:** 6 fully connected (FC) layers with 384 hidden units and LeakyReLU activations [S2].
    *   **Output:** Alpha transparency $\alpha$ (via sigmoid activation) and $N$ reflectance coefficient vectors $\mathbf{k}_1, \dots, \mathbf{k}_N$ (via tanh activation) [S2].

2.  **Basis Function MLP ($G_\phi$):**
    *   **Input:** Normalized viewing direction $\mathbf{v} \in \mathbb{R}^3$ [S2].
    *   **Encoding:** Positional encoding applied to $v_x, v_y$ (6 dimensions each) [S2].
    *   **Architecture:** 3 FC layers with 64 hidden units and LeakyReLU activations [S2].
    *   **Output:** $N$ scalar basis function values $H_1(\mathbf{v}), \dots, H_N(\mathbf{v})$ [S2].

**Hybrid Explicit-Explicit Modeling:**
To preserve high-frequency detail that MLPs struggle to capture, the base color coefficient $\mathbf{k}_0$ is not predicted by $F_\theta$ [S2]. Instead, $\mathbf{k}_0$ is stored explicitly as a learnable parameter optimized during training, regularized by total variation [S2].

**Coefficient Sharing:**
To reduce memory and computation, every $M$ consecutive planes share the same set of coefficients $\{\mathbf{k}_0, \dots, \mathbf{k}_N\}$, but maintain distinct alpha values $\alpha_i$ [S2].

**Rendering:**
Rendering a target view involves warping the MPI planes to the new view using homography $W_i$ and applying the composite operator $O$ [S2]:
$$ \hat{I} = O(W(A), W(C)) $$
where $A = \{\alpha_1, \dots, \alpha_D\}$ and $C = \{c_1, \dots, c_D\}$ are the sets of alpha and color images [S2]. The composite operator is defined as:
$$ O(A, C) = \sum_{d=1}^{D} c_d T_d(A), \quad T_d(A) = \alpha_d \prod_{i=d+1}^{D} (1 - \alpha_i) $$
The color $c_d$ for each plane is computed per pixel $p$ as:
$$ C_p(\mathbf{v}) = \mathbf{k}_{0p} + \sum_{n=1}^{N} \mathbf{k}_{np} H_n(\mathbf{v}) $$

**Training Algorithm:**
The model is trained by minimizing the reconstruction loss between rendered images and ground truth [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parameters
D = 192  # Number of MPI planes
N = 8    # Number of basis functions
M = 12   # Coefficient sharing interval
max_iter = 4000
lr_k0 = 0.01
lr_net = 0.001
decay_step = 1333
decay_factor = 0.1
omega = 0.05
gamma = 0.03
pixels_per_iter = 8000

# Initialize parameters
theta = random_init_F_theta()  # 6 FC layers, 384 hidden, LeakyReLU
phi = random_init_G_phi()      # 3 FC layers, 64 hidden, LeakyReLU
K0 = random_init_base_color(D, H, W)  # Explicit learnable parameter

# Pre-compute pixel coordinates X for all pixels in all planes
X = compute_pixel_coordinates(H, W, D)

for iteration in range(max_iter):
    # 1. Sample a training image I_i and its camera parameters
    I_i, camera_params = sample_training_image()

    # 2. Compute viewing directions V_i for all pixels
    V_i = compute_viewing_directions(X, camera_params)
    V_i = normalize(V_i)

    # 3. Predict alphas and coefficients using F_theta
    alpha_pred, K_pred = forward_F_theta(X, theta)
    # K_pred contains [K_1, ..., K_N]

    # 4. Predict basis functions using G_phi
    H_pred = forward_G_phi(V_i, phi)

    # 5. Compute view-dependent color for each plane
    C_pred = K0 + sum(K_pred[n] * H_pred[n] for n in range(N))

    # 6. Render the image using MPI composite operator
    A_warped = warp_planes(alpha_pred, camera_params)
    C_warped = warp_planes(C_pred, camera_params)
    I_hat_i = composite_operator(A_warped, C_warped)

    # 7. Compute Loss
    L_rec = L2_loss(I_hat_i, I_i) + omega * L1_gradient_loss(I_hat_i, I_i)
    L_tv = total_variation(K0)
    L = L_rec + gamma * L_tv

    # 8. Update parameters
    update(theta, phi, K0, L)
```

**Parameters:**
*   **MPI Layers ($D$):** 192 [S2].
*   **Coefficient Sharing ($M$):** 12 [S2].
*   **Basis Functions ($N$):** 8 [S2].
*   **Epochs:** 4,000 [S2].
*   **Optimizer:** Adam [S2].
*   **Learning Rate:** 0.01 for $\mathbf{k}_0$; 0.001 for $\theta$ and $\phi$ [S2].
*   **LR Decay:** Factor 0.1 every 1,333 epochs [S2].
*   **Batch Size:** 1 image, sampling 8,000 pixels per iteration [S2].
*   **Loss Weights:** $\omega = 0.05$ (gradient loss), $\gamma = 0.03$ (TV loss) [S2].

**Edge Cases and Pitfalls:**
*   **Non-Lambertian Surfaces:** Standard MPIs fail on glass/ceramics due to brightness constancy violations [S2].
*   **Warping Artifacts:** Blending multiple view-independent MPIs causes warping artifacts [S2].
*   **Blurry Details:** MLPs predicting coefficients lack high-frequency detail [S2].
*   **Overfitting:** Direct optimization of MPI parameters leads to noise [S2].
*   **Boundary Distortion:** NeX may exhibit boundary distortions in some scenes compared to NeRF [S2].

## Operating characteristics
*   **Rendering Speed:** Real-time. Achieves >300 FPS on NVIDIA RTX 2080Ti via WebGL/OpenGL [S2]. This is >1000x faster than NeRF (55 sec/frame) [S2].
*   **Computational Cost:** 0.16 MFLOPs/pixel for rendering, compared to NeRF's 226 MFLOPs/pixel [S2].
*   **Training Time:** ~18 hours on NVIDIA V100 for a scene with 17 images (1008x756 resolution) [S2].
*   **Quality:** Outperforms SRN, LLFF, and NeRF on the Real Forward-Facing dataset, and outperforms NeRF on the Shiny dataset [S2].
*   **Strengths:** Real-time rendering, handles complex view-dependent effects (reflections, refractions), sharp details.
*   **Limitations:** Limited to forward-facing captures; potential boundary distortions; requires pre-computation/caching for real-time performance.

## Background
NeX-MPI was introduced by Suttisak Wizadwongsa, Pakkapon Phongthawee, Supasorn Suwajanakorn, and Jiraphon Yenphraphai from VISTEC, Thailand [S2]. It was published in CVPR 2021 [S2]. The method builds upon the Multiplane Image representation [53] and addresses its limitations regarding view-dependent effects, which were previously handled by static RGB$\alpha$ planes [S2]. It differs from NeRF [22] by discretizing the scene into an MPI that can be cached, enabling real-time rendering, whereas NeRF relies on continuous volumetric rendering with expensive per-sample MLP evaluations [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] NeX: Real-time View Synthesis with Neural Basis Expansion, https://doi.org/10.1109/cvpr46437.2021.00843, fetched 2026-10-26
