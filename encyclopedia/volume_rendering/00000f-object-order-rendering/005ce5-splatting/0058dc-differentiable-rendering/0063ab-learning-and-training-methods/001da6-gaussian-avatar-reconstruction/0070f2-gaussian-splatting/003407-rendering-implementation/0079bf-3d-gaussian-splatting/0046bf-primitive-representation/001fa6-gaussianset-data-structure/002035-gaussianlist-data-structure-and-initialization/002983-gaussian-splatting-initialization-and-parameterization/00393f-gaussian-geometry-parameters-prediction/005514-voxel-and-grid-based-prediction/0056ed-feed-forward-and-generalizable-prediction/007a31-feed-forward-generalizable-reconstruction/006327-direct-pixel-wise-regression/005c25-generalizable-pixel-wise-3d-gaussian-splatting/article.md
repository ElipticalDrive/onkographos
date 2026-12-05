# Generalizable Pixel-Wise 3D Gaussian Splatting

Also called: GPS-Gaussian, Generalizable 3D Gaussian Splatting, Generalizable 3D-Gaussians

## Overview
Generalizable Pixel-Wise 3D Gaussian Splatting (GPS-Gaussian) is a feed-forward method for real-time novel view synthesis of humans from sparse camera views [S1]. It predicts pixel-wise Gaussian parameter maps (position, color, rotation, scaling, opacity) for selected source views, unprojects them to 3D, aggregates them, and renders the target view using differentiable Gaussian splatting [S1]. Unlike original 3D Gaussian Splatting which requires per-subject optimization, or implicit methods like ENeRF that recompute modules per target view, GPS-Gaussian eliminates fine-tuning by regressing parameters directly from source images [S1]. It differs from sibling methods like [FineSplat](15257-finesplat.md) and [SparSplat](15813-sparsplat.md) by defining Gaussian parameters on 2D image planes of source views rather than unstructured point clouds or sparse grids, allowing the use of efficient 2D convolution networks [S1].

## How it works
**Inputs:** $N$ source RGB images $\{I_n\}_{n=1}^N$ with known camera positions $\{C_n\}_{n=1}^N$ and scene center $O$ [S1]. A target novel view camera position $C_{tar}$ [S1].
**Outputs:** Rendered image $I_{tar}$ at the target viewpoint [S1].

**Data Structures:**
1. **Feature Maps:** $f^s \in \mathbb{R}^{H/2 \times W/2 \times D_s}$ for $s=1..S$ [S1].
2. **Correlation Volume:** $C \in \mathbb{R}^{H/2 \times W/2 \times W/2}$ [S1].
3. **Depth Maps:** $D \in \mathbb{R}^{H \times W}$ [S1].
4. **Gaussian Parameter Maps:** Defined on image planes [S1].
    * Position Map $M_p(x)$: 3D vector [S1].
    * Color Map $M_c(x)$: 3D vector (RGB) [S1].
    * Rotation Map $M_r(x)$: 4D vector (normalized quaternion) [S1].
    * Scaling Map $M_s(x)$: 3D vector [S1].
    * Opacity Map $M_\alpha(x)$: Scalar [S1].
5. **Gaussian Set:** Aggregated 3D Gaussians $\mathcal{G} = \{g_k\}_k$, where $g_k = (\mu_k, \Sigma_k, \alpha_k, S_k, c_k)$ [S1].

**Parameters:**
* $S=3$: Number of feature scales [S1].
* $\beta=0.8$: Weight for L1 loss [S1].
* $\gamma=0.2$: Weight for SSIM loss [S1].
* $\mu=0.9$: Exponential decay weight for depth supervision [S1].
* $T$: Number of iterative depth estimation steps [S1].
* Input Resolution: $1024 \times 1024$ [S1].

**Steps:**

1. **View Selection:** Compute view vectors $V_n = C_n - O$ for all source views [S1]. Compute dot products between all $V_n$ and $V_{tar} = C_{tar} - O$ [S1]. Select the two source views with the highest dot products as the working set: left view $I_l$ and right view $I_r$ [S1].

2. **Feature Extraction:** Feed rectified source images $I_l, I_r$ into a shared image encoder $E_{img}$ [S1]. The encoder uses residual blocks and downsampling [S1]. It produces dense feature maps $f^s \in \mathbb{R}^{H/2 \times W/2 \times D_s}$ for $s=1, 2, 3$ [S1].
    * $s=1$: Resolution $H/2 \times W/2$, Channels $D_1=32$.
    * $s=2$: Resolution $H/4 \times W/4$, Channels $D_2=48$.
    * $s=3$: Resolution $H/8 \times W/8$, Channels $D_3=96$ [S1].
    * Architecture: Similar to RAFT-Stereo encoder. First conv kernel $5 \times 5$ (instead of $7 \times 7$). Batch normalization replaced with Group Normalization [S1].

3. **Cost Volume Construction:** For the finest scale features $f^1_l, f^1_r \in \mathbb{R}^{H/2 \times W/2 \times D_1}$, compute a 3D correlation volume $C \in \mathbb{R}^{H/2 \times W/2 \times W/2}$ using matrix multiplication [S1]:
    $$ C_{ijk} = \sum_{h=1}^{D_1} (f^1_l)_{ijh} \cdot (f^1_r)_{ikh} $$
    where $i,j$ are spatial coordinates in the left view and $k$ is the disparity index [S1].

4. **Iterative Depth Estimation:** Predict a sequence of depth estimations $\{d^t_l\}_{t=1}^T$ and $\{d^t_r\}_{t=1}^T$ by looking up in volume $C$ using an iterative update mechanism [S1]. The final outputs $(d^T_l, d^T_r)$ are upsampled to full image resolution $(D_l, D_r)$ via convex upsampling [S1]. The depth estimation module is formulated as:
    $$ \langle D_l, D_r \rangle = \Phi_{depth}(f^1_l, f^1_r, K_l, K_r) $$
    where $K_l, K_r$ are camera intrinsics [S1].

5. **Position Map Generation:** For each foreground pixel $x$ in the source image, unproject from 2D to 3D using the predicted depth map $D(x)$ and projection matrix $P$ [S1]:
    $$ M_p(x) = \Pi^{-1}_P (x, D(x)) $$
    where $\Pi^{-1}_P$ is the unprojection operation [S1].

6. **Color Map Generation:** For diffuse human scenes, use the source RGB image directly as the color map [S1]:
    $$ M_c(x) = I(x) $$

7. **Geometric Feature Fusion:** Construct an encoder $E_{depth}$ taking the depth map $D$ as input to complement geometric awareness [S1]. Fuse image features from $E_{img}$ and spatial features from $E_{depth}$ using a U-Net like decoder $D_{parm}$ to regress Gaussian features $\Gamma \in \mathbb{R}^{H \times W \times D_G}$ [S1]:
    $$ \Gamma = D_{parm} (E_{img}(I) \oplus E_{depth}(D)) $$
    where $\oplus$ denotes concatenation at all feature levels [S1].

8. **Scaling Map Generation:** Predict scaling $h_s(\Gamma(x))$ and apply Softplus activation [S1]:
    $$ M_s(x) = \text{Softplus}(h_s(\Gamma(x))) $$

9. **Opacity Map Generation:** Predict opacity $h_\alpha(\Gamma(x))$ and apply Sigmoid activation [S1]:
    $$ M_\alpha(x) = \text{Sigmoid}(h_\alpha(\Gamma(x))) $$

10. **Rotation Map Generation:** Predict rotation $h_r(\Gamma(x))$ and apply L2 normalization [S1]:
    $$ M_r(x) = \text{Norm}(h_r(\Gamma(x))) $$

11. **Aggregation and Rendering:** Unproject Gaussian parameter maps from both source views ($I_l, I_r$) to 3D space to create Gaussian points [S1]. Aggregate the Gaussians from both views into a single set $\mathcal{G}$ [S1]. Render the target viewpoint using differentiable Gaussian splatting on $\mathcal{G}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gps_gaussian_render(source_images, camera_positions, scene_center, target_camera, intrinsics):
    # 1. View Selection
    view_vectors = [pos - scene_center for pos in camera_positions]
    target_vector = target_camera - scene_center
    scores = [sum(v * target_vector) for v in view_vectors]
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    idx_l, idx_r = sorted_indices[0], sorted_indices[1]
    I_l, I_r = source_images[idx_l], source_images[idx_r]
    K_l, K_r = intrinsics[idx_l], intrinsics[idx_r]

    # 2. Feature Extraction
    f_l = extract_features(I_l)
    f_r = extract_features(I_r)

    # 3. Cost Volume Construction (finest scale s=1)
    f1_l, f1_r = f_l[0], f_r[0]
    H2, W2, D1 = f1_l.shape
    C = [[[0.0] * W2 for _ in range(W2)] for _ in range(H2)]
    for i in range(H2):
        for j in range(W2):
            for k in range(W2):
                C[i][j][k] = sum(f1_l[i][j][h] * f1_r[i][k][h] for h in range(D1))

    # 4. Iterative Depth Estimation
    D_l, D_r = iterative_depth_update(C, f1_l, f1_r, K_l, K_r)

    # 5-10. Parameter Map Generation
    Mp_l, Mc_l, Mr_l, Ms_l, Ma_l = generate_params(I_l, D_l, K_l)
    Mp_r, Mc_r, Mr_r, Ms_r, Ma_r = generate_params(I_r, D_r, K_r)

    # 11. Aggregation & Rendering
    gaussians = []
    for x in range(H):
        for y in range(W):
            if is_foreground(x, y, I_l):
                gaussians.append((Mp_l[x][y], Mc_l[x][y], Mr_l[x][y], Ms_l[x][y], Ma_l[x][y]))
            if is_foreground(x, y, I_r):
                gaussians.append((Mp_r[x][y], Mc_r[x][y], Mr_r[x][y], Ms_r[x][y], Ma_r[x][y]))
    return rasterize_gaussians(gaussians, target_camera)

def extract_features(I):
    # Shared encoder: 5x5 conv, GroupNorm, residual blocks, downsampling [S1]
    # Returns 3 scales: 1/2, 1/4, 1/8 resolution with 32, 48, 96 channels [S1]
    return [I, I, I] # [G]

def iterative_depth_update(C, f1_l, f1_r, K_l, K_r):
    # Iterative lookup in C to predict depth sequence, then convex upsampling [S1]
    return [[0.0]*H*W, [0.0]*H*W] # [G]

def generate_params(I, D, K):
    Mp = unproject_2d_to_3d(I, D, K)
    Mc = I
    Gamma = fuse_and_regress(I, D)
    Ms = softplus(head_s(Gamma))
    Ma = sigmoid(head_a(Gamma))
    Mr = normalize(head_r(Gamma))
    return Mp, Mc, Mr, Ms, Ma

def unproject_2d_to_3d(I, D, K):
    # Standard unprojection using depth and camera intrinsics [S1]
    return [[0.0]*H*W for _ in range(3)] # [G]

def fuse_and_regress(I, D):
    # U-Net decoder D_parm fuses E_img(I) and E_depth(D) [S1]
    return [[0.0]*H*W for _ in range(128)] # [G]

def softplus(x): return max(0, x) + log(1 + exp(-abs(x))) # [G]
def sigmoid(x): return 1 / (1 + exp(-x)) # [G]
def normalize(x): return x / sqrt(sum(v*v for v in x)) # [G]
def head_s(x): return x # [G]
def head_a(x): return x # [G]
def head_r(x): return x # [G]
def is_foreground(x, y, I): return True # [G]
def rasterize_gaussians(gaussians, target_camera): return [[0.0]*H*W for _ in range(3)] # [G]
```

## Subtopics

### Epipolar Sampling and Attention (G-3DG variant)
Used in [GGRt](16747-ggrt.md) [S2]. Organizes images into pairs, uses an Epipolar Sampler to find correspondences along epipolar lines, Cross-Attention for per-pixel correspondence, and Local Self-Attention for high-resolution processing [S2]. Concatenates Gaussian points from all pairs for large scenes [S2]. Choose when generalizing to larger scenes or pose-free settings [S2]. Link: [GGRt](16747-ggrt.md).

### FineSplat
Uses sparse splatting for efficiency. Choose when memory is constrained. Link: [FineSplat](15257-finesplat.md).

### SparSplat
Focuses on sparse representation. Choose for very sparse input views. Link: [SparSplat](15813-sparsplat.md).

## Operating characteristics
**Time Complexity:** The source view computation (depth estimation and Gaussian parameter regression) dominates the runtime [S1]. Novel view rendering is extremely fast [S1].
**Memory Complexity:** Requires storing feature maps, correlation volume, and depth maps for two source views [S1]. The correlation volume size is $O(H/2 \cdot W^2)$ for the finest scale [S1].
**Measured Performance:**
* On RTX 3090 GPU with 10 concurrent novel views, total time is 35ms [S1].
* Source view computation time ($T_{src}$) is approximately 14-27ms depending on implementation details (TensorRT vs standard) [S1].
* Novel view rendering time ($T_{novel}$) is 0.8ms per view [S1].
* Training time: ~15 hours on a single RTX 3090 [S1].
**Scaling:** Rendering multiple novel views is concurrent and linear in the number of views ($T = T_{src} + n \times T_{novel}$) [S1].
**Strengths:** Real-time performance, no per-subject optimization, handles sparse views better than implicit methods in occluded regions due to learned human priors [S1].
**Limitations:** Performance depends on the quality of depth estimation; unstable depth in early training impacts Gaussian regression [S1]. Occlusion can cause depth ambiguity if human priors are insufficient [S1].
**When to use:** Real-time human novel view synthesis from sparse views [S1].
**When not to use:** Scenes with significant specular reflections (method assumes diffuse) [S1], or when per-subject optimization time is acceptable for higher quality [S1].

## Background
GPS-Gaussian was introduced by Zheng et al. in 2024 [S1]. It builds on the principles of 3D Gaussian Splatting [12] and generalizable neural rendering [19, 57]. It addresses the limitations of per-subject optimization in 3D-GS and the slow rendering speed of implicit methods like ENeRF [S1]. It is trained on 1700 Twindom and 526 THuman2.0 human scans to learn human priors [S1].

## Sources
[S1] GPS-Gaussian: Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01861, fetched 2026-10-26
[S2] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29
