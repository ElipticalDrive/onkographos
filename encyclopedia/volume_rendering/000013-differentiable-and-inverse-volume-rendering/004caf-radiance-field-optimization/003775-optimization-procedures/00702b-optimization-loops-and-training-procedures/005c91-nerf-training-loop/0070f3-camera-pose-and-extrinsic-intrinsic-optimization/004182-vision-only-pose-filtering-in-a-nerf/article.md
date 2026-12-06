# Vision-Only Pose Filtering in a NeRF

Also called: Optimization-based Pose Filter for NeRF, Recursive SE(3) Optimization

## Overview
This method is an optimization-based filtering technique that estimates the 6 Degrees of Freedom (6DoF) pose and velocities of a robot within a Neural Radiance Field (NeRF) using only onboard RGB camera images [S1]. It addresses the problem of state estimation in environments where traditional SLAM pipelines may fail or where LiDAR is unavailable, by treating the problem as recursive Bayesian estimation rather than single-image pose estimation [S1]. Unlike sibling methods that may optimize pose and NeRF weights jointly or use hybrid registration, this approach treats the NeRF as a fixed nonlinear measurement model and balances a photometric loss against a dynamics-based process loss to provide robust pose estimation with uncertainty quantification [S1].

## How it works
The method operates as a recursive filter. At each timestep $t$, it takes a noisy image $I_t$, the previous action $u_t$, and the previous state estimate (mean $\mu_{t-1}$ and covariance $\Sigma_{t-1}$) as inputs, and outputs the updated state mean $\mu_t$ and covariance $\Sigma_t$ [S1]. The state $\mu_t$ typically includes position, orientation, velocity, and angular velocity [S1].

### Data Structures
*   **State Vector $\mu_t$**: Contains the robot's dynamic state (pose and velocities). The exact dimension depends on the dynamics model $f$, but typically includes position $\mathbf{p} \in \mathbb{R}^3$, rotation (e.g., quaternion or axis-angle) $\mathbf{q} \in \mathbb{R}^4$ or $\mathbb{R}^3$, linear velocity $\mathbf{v} \in \mathbb{R}^3$, and angular velocity $\boldsymbol{\omega} \in \mathbb{R}^3$ [S1].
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
    Select a subset of pixels $I$ from the current image $I_t$ using an image feature detector (e.g., ORB) [S1]. This biases sampling toward areas with higher gradient information, which are more informative for pose optimization [S1].

3.  **Cost Function Construction**:
    Construct the cost function $J(\mu_t)$ to be minimized with respect to the current state estimate $\mu_t$ [S1]. The cost function consists of two terms:
    *   **Photometric Loss**: Measures the discrepancy between the observed image pixels $I_t(I)$ and the pixels predicted by rendering the NeRF from the current pose $T_t$ (derived from $\mu_t$). This is weighted by the inverse measurement noise covariance $S_t^{-1}$ [S1].
    *   **Process Loss**: Measures the deviation of the current state $\mu_t$ from the predicted state $\mu_{t|t-1}$. This is weighted by the inverse predicted covariance $\Sigma_{t|t-1}^{-1}$ [S1].

    The total cost is:
    $$ J(\mu_t) = \| C_I(T_t) - I_t(I) \|_{S_t^{-1}}^2 + \| \mu_{t|t-1} - \mu_t \|_{\Sigma_{t|t-1}^{-1}}^2 $$
    where $\| \mathbf{x} \|_M^2 = \mathbf{x}^T M \mathbf{x}$ [S1].

4.  **Optimization on SE(3)**:
    Minimize $J(\mu_t)$ using gradient-based optimization. Crucially, the optimization is performed on the SE(3) manifold. After every gradient step, the updated pose is projected back onto the manifold to ensure validity [S1]. This "recursive SE(3)" approach is preferred over optimizing a reference pose and projecting once, as it converges quicker and more smoothly on the noisy photometric loss landscape [S1].
    *   Let $T$ be the current homogeneous transformation matrix.
    *   Let $\delta$ be the update in the tangent space (Lie algebra).
    *   The update rule involves computing the gradient of $J$ with respect to the pose, updating the tangent vector, and applying the exponential map: $T_{new} = \exp(\delta) T_{old}$ (or similar composition depending on left/right Jacobian conventions) [S1].
    *   Note: $\exp(\delta_1) \exp(\delta_2) T \neq \exp(\delta_1 + \delta_2) T$ due to non-commutativity of skew-symmetric matrices [S1].

5.  **Outlier Rejection**:
    Perform outlier rejection on the per-pixel loss to reduce variance in the gradient estimates [S1]. This typically involves discarding pixels where the photometric error exceeds a certain threshold or weighting them down [S1].

6.  **Posterior Covariance Update**:
    Compute the posterior covariance $\Sigma_t$ using the Hessian of the cost function at the optimized mean $\mu_t$ [S1]:
    $$ \Sigma_t = \left( \left. \frac{\partial^2 J(x)}{\partial x^2} \right|_{x=\mu_t} \right)^{-1} $$
    [S1]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
from lietorch import SE3 # Assuming LieTorch for manifold operations

def vision_only_pose_filter(
    nerf_model, 
    current_image, 
    previous_state_mean, 
    previous_state_cov, 
    control_input, 
    dynamics_model, 
    process_noise_cov, 
    measurement_noise_cov,
    feature_detector,
    optimizer_config
):
    """
    Performs one step of the vision-only pose filter.
    
    Args:
        nerf_model: Pre-trained NeRF model.
        current_image: RGB image tensor from the robot's camera.
        previous_state_mean: Mean state vector from timestep t-1.
        previous_state_cov: Covariance matrix from timestep t-1.
        control_input: Control input u_t applied between t-1 and t.
        dynamics_model: Function f(x, u) that predicts next state.
        process_noise_cov: Covariance matrix Q_{t-1}.
        measurement_noise_cov: Covariance matrix S_t.
        feature_detector: Function to select pixel indices I.
        optimizer_config: Configuration for the optimizer (learning rate, etc.).
        
    Returns:
        new_state_mean: Updated mean state vector.
        new_state_cov: Updated covariance matrix.
    """
    
    # Step 1: State Propagation
    # Predict mean
    predicted_mean = dynamics_model(previous_state_mean, control_input)
    
    # Compute Jacobian of dynamics A_{t-1}
    # Note: In practice, this requires automatic differentiation or finite differences
    # around previous_state_mean.
    A_t_minus_1 = compute_jacobian(dynamics_model, previous_state_mean, control_input)
    
    # Propagate covariance
    predicted_cov = A_t_minus_1 @ previous_state_cov @ A_t_minus_1.T + process_noise_cov
    
    # Step 2: Pixel Selection
    # Select subset of pixels I using feature detector (e.g., ORB)
    pixel_indices = feature_detector(current_image)
    
    # Step 3 & 4: Optimization on SE(3)
    # Initialize current state estimate for optimization
    # The state includes pose, which we extract for the NeRF rendering
    current_state = predicted_mean.clone()
    
    # Define the cost function
    def cost_function(state):
        # Extract pose T_t from state
        T_t = extract_pose_from_state(state)
        
        # Render predicted pixels using NeRF
        # C_I(T_t) renders the image for the selected pixels I
        predicted_pixels = nerf_model.render(T_t, pixel_indices)
        
        # Get observed pixels
        observed_pixels = current_image[pixel_indices]
        
        # Photometric Loss: || C_I(T_t) - I_t(I) ||_{S_t^{-1}}^2
        # Weighted squared error
        diff_photo = predicted_pixels - observed_pixels
        inv_meas_cov = torch.inverse(measurement_noise_cov)
        photometric_loss = diff_photo.T @ inv_meas_cov @ diff_photo
        
        # Process Loss: || mu_{t|t-1} - mu_t ||_{Sigma_{t|t-1}^{-1}}^2
        diff_proc = predicted_mean - state
        inv_pred_cov = torch.inverse(predicted_cov)
        process_loss = diff_proc.T @ inv_pred_cov @ diff_proc
        
        return photometric_loss + process_loss

    # Minimize cost function using gradient descent on SE(3) manifold
    # Recursive SE(3) projection after every step
    optimized_state = optimize_se3_manifold(
        cost_function, 
        initial_state=current_state, 
        config=optimizer_config
    )
    
    # Step 5: Outlier Rejection
    # This is typically done by re-evaluating the loss and masking outliers
    # before the final covariance calculation, or by using a robust loss function.
    # For simplicity, we assume the optimizer handles robustness or outliers are 
    # filtered in the pixel selection or loss weighting.
    # [G] Implementation detail: Re-compute photometric errors and mask pixels 
    # with error > threshold, then re-run optimization or adjust weights.
    
    # Step 6: Posterior Covariance Update
    # Compute Hessian of the cost function at the optimized mean
    hessian = compute_hessian(cost_function, optimized_state)
    
    # Invert Hessian to get covariance
    new_state_cov = torch.inverse(hessian)
    
    return optimized_state, new_state_cov

def extract_pose_from_state(state):
    """Extracts the SE(3) transformation matrix from the state vector."""
    # Implementation depends on the specific state representation
    # Returns an SE3 object or 4x4 matrix
    pass

def compute_jacobian(func, x, u):
    """Computes the Jacobian of func(x, u) w.r.t x."""
    # Use automatic differentiation or finite differences
    pass

def optimize_se3_manifold(cost_func, initial_state, config):
    """
    Optimizes cost_func on the SE(3) manifold.
    Projects back to manifold after every gradient step.
    """
    # Initialize optimizer with initial_state
    # Loop:
    #   1. Compute gradient of cost_func w.r.t state
    #   2. Update state in tangent space
    #   3. Project state back to SE(3) manifold using exp()
    # Until convergence
    pass

def compute_hessian(cost_func, x):
    """Computes the Hessian of cost_func at x."""
    # Use automatic differentiation (second order)
    pass
```

### Parameters
*   **Feature Detector**: ORB is specified as the method for selecting pixels $I$ [S1].
*   **Process Noise Covariance $Q_{t-1}$**: Represents uncertainty in the dynamics model [S1].
*   **Measurement Noise Covariance $S_t$**: Represents uncertainty in the camera measurements/NeRF rendering [S1].
*   **Dynamics Model $f$**: The function describing the robot's motion (e.g., constant velocity, differential flatness) [S1].

### Pitfalls
*   **SE(3) Manifold Optimization**: Optimizing on the SE(3) manifold requires careful handling of the exponential map. Multiplication of skew-symmetric matrices in the exponential map does not commute ($\exp(\delta_1) \exp(\delta_2) T \neq \exp(\delta_1 + \delta_2) T$) [S1]. Optimizing by projecting back onto the manifold after *every* gradient step (recursive SE(3)) is necessary for quick and smooth convergence, as optimizing a reference pose and projecting once is less effective due to the noisy photometric loss landscape [S1].
*   **Low Gradient Regions**: In regions with low photometric gradient information, the photometric loss provides weak gradients. The process loss (dynamics model) becomes critical for robustness in these areas [S1].
*   **Initialization**: While the filter is more robust than single-shot estimators, poor initialization can still lead to convergence issues, though the process loss helps mitigate this [S1].

## Operating characteristics
*   **Time Complexity**: The method involves rendering from the NeRF for a subset of pixels, computing gradients, and optimizing on the manifold. The complexity is dominated by the NeRF rendering and the Hessian computation for covariance. It is designed for online use, implying it must be fast enough for real-time or near-real-time robot navigation [S1].
*   **Memory Complexity**: Requires storing the NeRF model, the state covariance matrix, and intermediate gradients. The covariance matrix size depends on the state dimension (e.g., $12 \times 12$ or $15 \times 15$) [S1].
*   **Strengths**: Provides uncertainty quantification (covariance), robustness in low-gradient regions via dynamics model, and handles the full dynamic state (pose and velocities) [S1].
*   **Limitations**: Relies on a pre-trained NeRF. Performance depends on the quality of the NeRF and the accuracy of the dynamics model. Computationally intensive due to NeRF rendering and Hessian inversion [S1].
*   **When to Use**: Vision-only navigation in environments with a known or pre-built NeRF, where LiDAR/IMU is unavailable or unreliable, and uncertainty estimation is required for downstream tasks like collision avoidance [S1].
*   **When Not to Use**: When the NeRF is not available or poorly trained, or when real-time performance requirements exceed the computational budget of NeRF rendering and optimization [S1].

## Background
The method was introduced by Mikhalkiewicz et al. in 2022 in the paper "Vision-Only Robot Navigation in a Neural Radiance World" [S1]. It builds upon previous work on single-image camera pose estimation using NeRFs [19] (cited in [S1]) but extends it to a recursive Bayesian estimation framework. The work demonstrates the method in simulation for quadrotor and ground robot navigation in environments like a jungle gym, a church, and Stonehenge, using only an RGB camera [S1]. The implementation utilizes the LieTorch library for manifold optimization [S1].

## Sources
[S1] Vision-Only Robot Navigation in a Neural Radiance World, https://doi.org/10.1109/lra.2022.3150497, fetched 2026-10-26
