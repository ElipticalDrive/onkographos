# Vision-Only Pose Filtering in a NeRF

Also called: Optimization-based Pose Filter for NeRF, Recursive SE(3) Optimization

## Overview
This method is an optimization-based filtering technique that estimates the 6 Degrees of Freedom (6DoF) pose and velocities of a robot within a Neural Radiance Field (NeRF) using only onboard RGB camera images [S1]. It addresses state estimation by treating the problem as recursive Bayesian estimation rather than single-image pose estimation, incorporating system dynamics and propagating uncertainty between timesteps [S1]. Unlike sibling methods that jointly optimize pose and NeRF weights or use hybrid registration, this approach treats the NeRF as a fixed nonlinear measurement model and balances a photometric loss against a dynamics-based process loss to provide robust pose estimation with uncertainty quantification [S1].

## How it works
The method operates as a recursive filter [S1]. At each timestep $t$, it takes a noisy image $I_t$, the previous action $u_t$, and the previous state estimate (mean $\mu_{t-1}$ and covariance $\Sigma_{t-1}$) as inputs, and outputs the updated state mean $\mu_t$ and covariance $\Sigma_t$ [S1].

### Data Structures
*   **State Vector $\mu_t$**: Contains the robot's dynamic state (pose and velocities) [S1].
*   **Covariance Matrix $\Sigma_t$**: A symmetric positive-definite matrix representing the uncertainty of the state estimate [S1].
*   **NeRF Model**: A pre-trained neural network that maps 3D coordinates and viewing directions to color and density [S1].
*   **Pixel Indices $I$**: A subset of pixel coordinates selected from the image [S1].

### Steps

1.  **State Propagation (Prediction)**:
    Propagate the state mean and covariance forward using the system dynamics model $f$ and the control input $u_t$ [S1].
    *   Compute the predicted mean:
        $$ \mu_{t|t-1} = f(\mu_{t-1}, u_t) $$
    *   Compute the Jacobian of the dynamics with respect to the state, evaluated at the previous mean:
        $$ A_{t-1} = \left. \frac{\partial f(x, u_t)}{\partial x} \right|_{x=\mu_{t-1}} $$
    *   Propagate the covariance, adding process noise covariance $Q_{t-1}$:
        $$ \Sigma_{t|t-1} = A_{t-1} \Sigma_{t-1} A_{t-1}^T + Q_{t-1} $$
    [S1]

2.  **Pixel Selection**:
    Select a subset of pixels $I$ from the current image $I_t$ using an image feature detector (e.g., ORB) [S1]. This identifies points of interest and biases sampling toward areas of higher gradient information [S1].

3.  **Cost Function Construction**:
    Construct the cost function $J(\mu_t)$ to be minimized with respect to the current state estimate $\mu_t$ [S1]. The cost function consists of two terms:
    *   **Photometric Loss**: Measures the discrepancy between the observed image pixels $I_t(I)$ and the pixels predicted by rendering the NeRF from the current pose $T_t$ (derived from $\mu_t$), weighted by the inverse measurement noise covariance $S_t^{-1}$ [S1].
    *   **Process Loss**: Measures the deviation of the current state $\mu_t$ from the predicted state $\mu_{t|t-1}$, weighted by the inverse predicted covariance $\Sigma_{t|t-1}^{-1}$ [S1].

    The total cost is:
    $$ J(\mu_t) = \| C_I(T_t) - I_t(I) \|_{S_t^{-1}}^2 + \| \mu_{t|t-1} - \mu_t \|_{\Sigma_{t|t-1}^{-1}}^2 $$
    where $\| \mathbf{x} \|_M^2 = \mathbf{x}^T M \mathbf{x}$ [S1].

4.  **Optimization on SE(3)**:
    Minimize $J(\mu_t)$ using gradient-based optimization [S1]. Crucially, the optimization is performed on the SE(3) manifold [S1]. After every gradient step, the updated pose is projected back onto the manifold (recursive SE(3)) [S1]. This converges quicker and more smoothly than optimizing a reference pose and projecting once, because the multiplication of skew-symmetric matrices in the exponential map does not commute ($\exp(\delta_1) \exp(\delta_2) T \neq \exp(\delta_1 + \delta_2) T$) [S1].

5.  **Outlier Rejection**:
    Perform outlier rejection on the per-pixel loss to reduce variance in the gradient estimates [S1].

6.  **Posterior Covariance Update**:
    Compute the posterior covariance $\Sigma_t$ using the Hessian of the cost function at the optimized mean $\mu_t$ [S1]:
    $$ \Sigma_t = \left( \left. \frac{\partial^2 J(x)}{\partial x^2} \right|_{x=\mu_t} \right)^{-1} $$
    [S1]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def vision_only_pose_filter_step(
    nerf_render_fn,
    current_image,
    prev_mean,
    prev_cov,
    control_input,
    dynamics_fn,
    process_noise_cov,
    measurement_noise_cov,
    feature_detector_fn
):
    # Step 1: State Propagation
    pred_mean = dynamics_fn(prev_mean, control_input)
    # Compute Jacobian A_{t-1} via automatic differentiation
    A = torch.autograd.functional.jacobian(lambda x: dynamics_fn(x, control_input), pred_mean.detach())
    pred_cov = A @ prev_cov @ A.T + process_noise_cov

    # Step 2: Pixel Selection
    pixel_indices = feature_detector_fn(current_image)

    # Step 3 & 4: Optimization on SE(3)
    current_mean = pred_mean.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([current_mean], lr=0.01)

    for step in range(100):  # [G] Standard iteration limit for gradient descent
        optimizer.zero_grad()
        
        # Extract pose T_t from state (layout depends on dynamics model)
        T_t = extract_pose(current_mean)
        pred_pixels = nerf_render_fn(T_t, pixel_indices)
        obs_pixels = current_image[pixel_indices]

        # Photometric Loss: || C_I(T_t) - I_t(I) ||_{S_t^{-1}}^2
        diff_photo = pred_pixels - obs_pixels
        inv_meas_cov = torch.inverse(measurement_noise_cov)
        photo_loss = diff_photo.T @ inv_meas_cov @ diff_photo

        # Process Loss: || mu_{t|t-1} - mu_t ||_{Sigma_{t|t-1}^{-1}}^2
        diff_proc = pred_mean - current_mean
        inv_pred_cov = torch.inverse(pred_cov)
        proc_loss = diff_proc.T @ inv_pred_cov @ diff_proc

        loss = photo_loss + proc_loss
        loss.backward()
        optimizer.step()

        # Recursive SE(3) projection after every gradient step
        current_mean.data = project_to_se3(current_mean.data)

    # Step 5: Outlier Rejection
    # [G] Re-evaluate per-pixel errors and mask high-error pixels before final covariance
    final_mean = current_mean.detach()

    # Step 6: Posterior Covariance Update
    final_mean.requires_grad_(True)
    T_final = extract_pose(final_mean)
    pred_final = nerf_render_fn(T_final, pixel_indices)
    diff_final = pred_final - current_image[pixel_indices]
    loss_final = diff_final.T @ inv_meas_cov @ diff_final + \
                 (pred_mean - final_mean).T @ inv_pred_cov @ (pred_mean - final_mean)
    hessian = torch.autograd.functional.hessian(lambda x: loss_fn(x), final_mean.detach())
    post_cov = torch.inverse(hessian)

    return final_mean, post_cov

def extract_pose(state):
    # [G] Extracts SE(3) transformation matrix from the state vector based on the dynamics model layout
    pass

def project_to_se3(state):
    # [G] Projects state vector back to SE(3) manifold using polar decomposition or QR factorization
    pass
```

### Parameters
*   **Feature Detector**: ORB is specified as the method for selecting pixels $I$ [S1].
*   **Process Noise Covariance $Q_{t-1}$**: Represents uncertainty in the dynamics model [S1].
*   **Measurement Noise Covariance $S_t$**: Represents uncertainty in the camera measurements/NeRF rendering [S1].
*   **Dynamics Model $f$**: The function describing the robot's motion (e.g., constant velocity, differential flatness) [S1].

### Pitfalls
*   **SE(3) Manifold Optimization**: Optimizing on the SE(3) manifold requires careful handling of the exponential map [S1]. Multiplication of skew-symmetric matrices in the exponential map does not commute ($\exp(\delta_1) \exp(\delta_2) T \neq \exp(\delta_1 + \delta_2) T$) [S1]. Optimizing by projecting back onto the manifold after *every* gradient step (recursive SE(3)) is necessary for quick and smooth convergence, as optimizing a reference pose and projecting once is less effective due to the noisy photometric loss landscape [S1].
*   **Low Gradient Regions**: In regions with low photometric gradient information, the photometric loss provides weak gradients [S1]. The process loss (dynamics model) becomes critical for robustness in these areas [S1].
*   **Initialization**: While the filter is more robust than single-shot estimators, poor initialization can still lead to convergence issues, though the process loss helps mitigate this [S1].

## Operating characteristics
*   **Time Complexity**: The method involves rendering from the NeRF for a subset of pixels, computing gradients, and optimizing on the manifold [S1]. The complexity is dominated by the NeRF rendering and the Hessian computation for covariance [S1]. It is designed for online replanning loops requiring real-time or near-real-time robot navigation [S1].
*   **Memory Complexity**: Requires storing the NeRF model, the state covariance matrix, and intermediate gradients [S1].
*   **Strengths**: Provides uncertainty quantification (covariance), robustness in low-gradient regions via dynamics model, and handles the full dynamic state (pose and velocities) [S1].
*   **Limitations**: Relies on a pre-trained NeRF; performance depends on the quality of the NeRF and the accuracy of the dynamics model [S1].
*   **When to Use**: Vision-only navigation in environments with a known or pre-built NeRF, where LiDAR/IMU is unavailable or unreliable, and uncertainty estimation is required for downstream tasks like collision avoidance [S1].
*   **When Not to Use**: Not given in the sources.

## Background
The method was introduced by Mikhalkiewicz et al. in 2022 in the paper "Vision-Only Robot Navigation in a Neural Radiance World" [S1]. It builds upon previous work on single-image camera pose estimation using NeRFs but extends it to a recursive Bayesian estimation framework [S1]. The work demonstrates the method in simulation for quadrotor and ground robot navigation in environments like a jungle gym, a church, and Stonehenge, using only an RGB camera [S1]. The implementation utilizes the LieTorch library for manifold optimization [S1].

## Sources
[S1] Vision-Only Robot Navigation in a Neural Radiance World, https://doi.org/10.1109/lra.2022.3150497, fetched 2026-10-26
