# ExBluRF

Also called: Efficient Radiance Fields for Extreme Motion Blurred Images

## Overview
ExBluRF is a novel view synthesis method designed to reconstruct sharp 3D scenes from extreme motion-blurred images by jointly optimizing voxel-based radiance fields and 6-DOF camera trajectories [S1]. It distinguishes itself from sibling methods like [DeblurNeRF](7183-fastnerf.md) and [BAD-NeRF](11665-part-based-mhe-augmented-nerf.md) by replacing MLP-based implicit representations with voxel-based grids and modeling motion blur via accumulated ray integration along a Bézier-curve trajectory, rather than using 2D spatially varying blur kernels or linear pose assumptions [S1]. This approach maintains constant memory complexity relative to the blur kernel size, enabling high-fidelity deblurring with significantly reduced training time and GPU memory consumption [S1].

## How it works
**Inputs:** A set of extremely motion-blurred images $\{I_m\}_{m=1}^M$ with known or estimated initial camera poses [S1].
**Outputs:** A voxel-based radiance field representation (density $\sigma$ and color $\mathbf{c}$) and a set of optimized 6-DOF camera trajectories for each input view [S1].

### Data Structures
1.  **Voxel Grid ($V$):** A 3D tensor storing volumetric density $\sigma$ and color $\mathbf{c}$ [S1].
    *   Layout: $V \in \mathbb{R}^{H \times W \times D \times C}$, where $C$ typically splits into 1 channel for density and 3 for RGB color, or a latent feature vector decoded by a small network [S1, G].
    *   Access: Trilinear interpolation is used to retrieve values at arbitrary 3D coordinates [S1, G].
2.  **Camera Trajectory Parameters:**
    *   Represented as control points $\{\hat{\mathbf{p}}_j\}_{j=0}^M$ in the Lie algebra $\mathfrak{se}(3)$ of the special Euclidean group $SE(3)$ [S1].
    *   $M$ is the order of the Bézier curve [S1].
3.  **Rendering Parameters:**
    *   $N$: Number of intermediate sub-frames (sampling points) along the trajectory to approximate the motion blur integral [S1].
    *   $P$: Number of sample points along a single ray [S1].
    *   $B$: Batch size (number of rays processed simultaneously) [S1].

### Formulas
**1. Ray Definition:**
For a pixel $\mathbf{x}$ in image $m$, the ray direction $\mathbf{d}_\tau$ at shutter time $\tau$ is determined by the camera extrinsic rotation $\mathbf{R}_\tau$ and intrinsic matrix $\mathbf{K}$:
$$
\mathbf{d}_\tau = \mathbf{R}_\tau \cdot \mathbf{K}^{-1}[\mathbf{x}]_+
$$
where $[\mathbf{x}]_+$ is the homogeneous coordinate of $\mathbf{x}$ [S1]. The ray origin is the camera center $\mathbf{t}_\tau$ [G].

**2. Standard Volume Rendering:**
The color $\hat{\mathbf{C}}(\mathbf{r})$ for a single ray $\mathbf{r}$ sampled at points $k=1 \dots P$ is:
$$
\hat{\mathbf{C}}(\mathbf{r}) = \sum_{k=1}^{P} T_k (1 - \exp(-\sigma_k \delta_k)) \mathbf{c}_k
$$
where $T_k = \exp(-\sum_{j=1}^{k-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\sigma_k$ and $\mathbf{c}_k$ are the density and color at the $k$-th sample point, and $\delta_k$ is the distance between adjacent samples [S1].

**3. Motion Blur Formulation:**
The blurred color $\hat{\mathbf{C}}_B(\mathbf{x})$ for pixel $\mathbf{x}$ is the integral of ray colors over the shutter interval $[\tau_o, \tau_c]$, approximated by a sum of $N$ intermediate sub-frames:
$$
\hat{\mathbf{C}}_B(\mathbf{x}) \approx \frac{1}{N} \sum_{i=1}^{N} \hat{\mathbf{C}}(\mathbf{r}_{\tau_i}(\mathbf{x}))
$$
where $\tau_i = \tau_o + \frac{i-1}{N-1}(\tau_c - \tau_o)$ [S1].

**4. Bézier Curve Trajectory:**
The camera pose at sub-frame $i$ is derived from control points $\hat{\mathbf{p}}_j \in \mathfrak{se}(3)$ using a Bézier curve of order $M$:
$$
\mathbf{p}_{\tau_i} = \sum_{j=0}^{M} \binom{M}{j} (1-\tau'_i)^{M-j} (\tau'_i)^j \cdot \hat{\mathbf{p}}_j
$$
where $\tau'_i = \frac{\tau_i - \tau_o}{\tau_c - \tau_o}$ is the normalized time in $[0, 1]$ [S1]. The pose $\mathbf{p}_{\tau_i} \in \mathfrak{se}(3)$ is exponentiated to an $SE(3)$ matrix $\mathbf{T}_{\tau_i}$ to extract $\mathbf{R}_{\tau_i}$ and $\mathbf{t}_{\tau_i}$ [G].

### Algorithm
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_exblurf(images, K, initial_poses, N, P, M, lr_field, lr_traj):
    # Initialize voxel grid V with density sigma and color c [G]
    V = initialize_voxel_grid()
    
    # Initialize Bézier control points {p_hat_j} for each view's trajectory [G]
    control_points = initialize_bezier_control_points(initial_poses, M)
    
    for iteration in range(max_iterations):
        for m in range(len(images)):
            I_m = images[m]
            # Generate N intermediate shutter times tau_i [S1]
            tau_times = [tau_o + (i-1)/(N-1)*(tau_c - tau_o) for i in range(1, N+1)]
            
            for x in pixel_coordinates(I_m):
                blurred_color = 0.0
                for tau_i in tau_times:
                    # Compute camera pose T_tau_i from Bézier control points [G]
                    p_tau_i = compute_bezier_pose(control_points, tau_i, M)
                    R_tau, t_tau = extract_SE3(p_tau_i)
                    
                    # Compute ray r_tau_i(x) using T_tau_i and K [S1]
                    d_tau = R_tau @ K.inverse() @ homogeneous(x)
                    ray = Ray(origin=t_tau, direction=d_tau)
                    
                    # Perform volume rendering along ray using voxel grid V [S1]
                    C_ray = volume_render(ray, V, P)
                    blurred_color += C_ray
                blurred_color /= N
                
                # Compute blurred color: C_B(x) = (1/N) sum C(r_tau_i(x)) [S1]
                C_B[x] = blurred_color
            
            # Compute loss: L = || C_B(x) - I_m(x) ||^2 for all pixels [S1]
            loss = mean_squared_error(C_B, I_m)
            
            # Backpropagate L to update voxel grid values sigma, c [S1]
            update_voxel_grid(V, loss, lr_field)
            
            # Backpropagate L to update Bézier control points {p_hat_j} for all views [S1]
            update_bezier_control_points(control_points, loss, lr_traj)
```

### Edge Cases and Pitfalls
*   **Linear Trajectory Limitation:** Using a 1st-order Bézier curve (linear motion in 6-DOF pose space) fails to fit complex hand-shake motions, leading to lower performance [S1]. Use order $\ge 3$ [S1].
*   **Sampling Count:** Limiting $N$ (e.g., $N=5$) degrades performance significantly for extreme blur [S1]. ExBluRF allows large $N$ (e.g., 21–31) without memory explosion, unlike MLP-based methods [S1].
*   **Overfitting:** Excessively high Bézier orders (e.g., 9) may lead to overfitting when increasing the curve’s order unnecessarily [S1].
*   **No Sharp Pairs:** Pre-trained 2D deblurring networks cannot be directly applied because NeRF requires per-scene optimization without pairs of sharp images [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to MLP-based methods [S1]. On the 'Camellia' dataset, ExBluRF takes 4.41 hours vs 27.48 hours for DeblurNeRF [S1].
*   **Memory Complexity:** Memory usage is $O(1)$ per ray with respect to the number of blur samples $N$, because ray marching is sequential [S1]. In contrast, DeblurNeRF requires $O(P \cdot L)$ memory per ray due to synchronous feed-forwarding and activation saving [S1].
*   **Measured Performance:**
    *   **Camellia (ExBlur):** PSNR 28.83, GPU Memory 4.31 GB, Training Time 4.41 hrs [S1].
    *   **Postbox (Synthetic):** PSNR 30.23, SSIM 0.768, LPIPS 0.230 with $N=31$ [S1].
    *   **Pool (Synthetic):** PSNR 29.65 with Bézier Order 3 [S1].
*   **Strengths:** Handles extreme motion blur efficiently; constant memory scaling with blur kernel size; accurate trajectory estimation (low ATE) [S1].
*   **Limitations:** Requires per-scene optimization without sharp image pairs [S1].
*   **When to use:** When dealing with real-world or synthetic scenes with extreme camera motion blur where traditional 2D deblurring fails or MLP-based NeRF is too memory-intensive [S1].
*   **When not to use:** For static scenes or mild blur where standard NeRF or 2D deblurring suffices; when real-time rendering is required without pre-computation (though voxel grids are faster to query than MLPs, the optimization phase is heavy) [S1].

## Background
ExBluRF was introduced by Dongwoo Lee, Sunghyun Cho, Kyoung Mu Lee, et al. in 2023 [S1]. It addresses the limitations of prior works like DeblurNeRF [S1] and BAD-NeRF [S1], which struggled with extreme blur due to memory constraints and inadequate motion models. The method builds on the concept of voxel-based radiance fields [G] and differentiable volume rendering [S1]. It was validated on the newly introduced ExBlur dataset, which contains multi-view extremely blurred images with ground truth sharp pairs and trajectories [S1].

## Sources
[S1] ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images, https://arxiv.org/abs/2309.08957v3, fetched 2026-10-27
