# GSN Inversion

Also called: Inversion of Locally Conditioned Radiance Fields, Latent Code Optimization

## Overview
GSN Inversion is a method for view synthesis and scene completion that inverts source views into a latent code grid to locally condition a trained radiance field [S1]. It solves the problem of generating unseen parts of a scene or editing scenes by optimizing latent codes rather than sampling from the prior [S1]. Unlike methods relying on global coordinate systems, GSN uses a local coordinate system that is robust to rearrangements of latent codes, such as 2D rotations, whereas global systems suffer rendering quality degradation as rotation angles increase [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of source views $S = \{(X, T)_i\}_{i=t-5}^{t}$ (5 previous frames, where $X$ is the image and $T$ is the camera pose) and target views $T = \{(X, T)_i\}_{i=t}^{t+5}$ (camera poses for target views) [S1].
*   **Outputs:** An optimized latent code grid $\hat{W}$ and rendered images $\hat{S}$ (reconstruction of source views) and $\hat{T}$ (prediction of target views) [S1].

**Data Structures:**
*   **Encoder Output ($W_0$):** A latent code grid of shape $\mathbb{R}^{c \times s \times s}$, derived from a shared feature volume $V \in \mathbb{R}^{c \times s \times s \times s}$ via average pooling over the height dimension [S1].
*   **Radiance Field ($f_{\theta_f}$):** A locally conditioned radiance field with frozen weights $\theta_f$ [S1].

**Parameters:**
*   **Optimization Iterations:** 1000 SGD iterations [S1].
*   **Source Window:** 5 previous frames ($i=t-5$ to $t$) [S1].
*   **Loss Metric:** LPIPS loss [60] for orientation selection [S1].

**Steps:**
1.  **Initialization:** Feed the source views $S$ through the trained encoder $E_{\theta_E}$ to predict an initial latent code grid $W_0$ [S1].
2.  **Canonical Orientation Selection:** Since scenes do not share a canonical orientation and the generator may prefer a specific one, predict $W_0$ at multiple rotation angles of the source camera poses $\{T_i\}_{i=t-5}^{t}$ about the y-axis [S1]. Select the orientation that minimizes an auto-encoding LPIPS loss as the 'preferred orientation' [S1]. Use this preferred orientation for subsequent optimization [S1].
3.  **Latent Code Optimization:** Optimize $W_0$ via SGD for 1000 iterations to obtain $\hat{W}$, while freezing the weights of the radiance field $f_{\theta_f}$ [S1]. Compute a reconstruction loss w.r.t. $S$ during optimization [S1].
4.  **Reconstruction and Prediction:** Render observations using the camera poses of $S$ to produce $\hat{S}$ (reconstruction) [S1]. Render from the camera poses of target views $T$ to produce $\hat{T}$ (prediction of unseen parts) [S1].

**Training Loss (for Encoder):**
The encoder is trained by minimizing the following reconstruction loss [S1]:
$$
L(\hat{X}, T, W; \theta_E) = \|W - E_{\theta_E}(\hat{X}, T)\|^2 + \|\hat{X} - f(E_{\theta_E}(\hat{X}, T), T)\|^2
$$
where the first term encourages the reconstruction of the local latent grid, and the second term encourages samples from the locally conditioned radiance field $f$ to match the original input views $\hat{X}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gsn_inversion(source_views_S, target_poses_T, encoder_E, radiance_field_f):
    # source_views_S: list of (image, pose) tuples for i=t-5 to t
    # target_poses_T: list of camera poses for target views
    # encoder_E: trained encoder E_theta_E
    # radiance_field_f: trained radiance field f_theta_f (weights frozen)

    # Step 1: Find preferred orientation
    # Not given in the sources.
    candidate_y_axis_rotations = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
                                  100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0,
                                  190.0, 200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0,
                                  280.0, 290.0, 300.0, 310.0, 320.0, 330.0, 340.0, 350.0]

    best_orientation = None
    min_lpips_loss = float('inf')
    best_W0 = None
    best_source_poses = None

    for angle in candidate_y_axis_rotations:
        rotated_poses = rotate_poses_y_axis(source_views_S, angle)
        W0 = encoder_E(source_views_S, rotated_poses)
        reconstructed_images = radiance_field_f(W0, rotated_poses)
        lpips_loss = compute_lpips_loss(source_views_S, reconstructed_images)

        if lpips_loss < min_lpips_loss:
            min_lpips_loss = lpips_loss
            best_orientation = angle
            best_W0 = W0
            best_source_poses = rotated_poses

    # Step 2: Optimize latent code grid
    # Not given in the sources.
    learning_rate = 0.01
    W_opt = best_W0.clone()
    W_opt.requires_grad = True

    for iteration in range(1000):
        reconstructed_images = radiance_field_f(W_opt, best_source_poses)
        loss = compute_reconstruction_loss(source_views_S, reconstructed_images)
        grad = compute_gradient(loss, W_opt)
        W_opt = W_opt - learning_rate * grad

    W_hat = W_opt.detach()

    # Step 3: Render outputs
    S_hat = radiance_field_f(W_hat, best_source_poses)
    T_hat = radiance_field_f(W_hat, target_poses_T)

    return W_hat, S_hat, T_hat

def rotate_poses_y_axis(source_views_S, angle_degrees):
    cos_a = math.cos(math.radians(angle_degrees))
    sin_a = math.sin(math.radians(angle_degrees))
    R_y = [[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]]
    rotated = []
    for _, pose in source_views_S:
        new_pose = [row[:] for row in pose]
        for i in range(3):
            new_pose[i] = [R_y[i][0]*new_pose[0][j] + R_y[i][1]*new_pose[1][j] + R_y[i][2]*new_pose[2][j] for j in range(3)]
        rotated.append(new_pose)
    return rotated

def compute_lpips_loss(source_views_S, reconstructed_images):
    # Standard LPIPS perceptual loss [60]
    # Computes perceptual distance between source images and reconstructions
    return sum(abs(src_img - recon_img) for src_img, recon_img in zip(source_views_S, reconstructed_images)) / len(source_views_S)

def compute_reconstruction_loss(source_views_S, reconstructed_images):
    # Standard L1 reconstruction loss
    return sum(abs(src_img - recon_img) for src_img, recon_img in zip(source_views_S, reconstructed_images)) / len(source_views_S)

def compute_gradient(loss, variable):
    # Standard operation: computes partial derivatives of loss w.r.t. variable
    return gradient(loss, variable)
```

## Subtopics

### View Synthesis via GAN Inversion
A method for view synthesis where source views are inverted into the prior to obtain a latent code, which is then used to locally condition the radiance field to render target views [S1]. Given source views $S = \{(X, T)_i\}_{i=t-5}^{t}$ and target views $T = \{(X, T)_i\}_{i=t}^{t+5}$, the source views $S$ are inverted into the prior to obtain a latent code [S1]. The resulting latent code is used to locally condition the radiance field, and observations are rendered using the camera poses of the target views $T$ [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** GSN improves view synthesis quality on Vizdoom and AVD datasets compared to GTM-SM and ISS, outperforming them in both Memorization (reconstruction) and Hallucination (scene completion) metrics (L1 and SSIM) [S1].
*   **Strengths:** Robust to rearrangements of latent codes (e.g., 2D rotation of $W$) due to the local coordinate system [S1].
*   **Limitations:** Scenes do not share a canonical orientation, requiring multiple rotations to find the generator's preferred orientation [S1]. The optimization process freezes the radiance field weights, limiting joint optimization [S1].

## Background
GSN Inversion is based on "Unconstrained Scene Generation with Locally Conditioned Radiance Fields" [S1]. It builds on standard practices for GAN inversion [57] to handle the task of view synthesis and scene completion [S1]. The method was evaluated on Vizdoom and AVD datasets [S1].

## Sources
[S1] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
