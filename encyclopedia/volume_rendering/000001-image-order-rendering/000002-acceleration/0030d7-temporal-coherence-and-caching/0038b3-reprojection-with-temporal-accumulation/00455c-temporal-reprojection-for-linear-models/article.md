# Temporal Reprojection for Linear Models


## Overview
A technique to exploit temporal coherence by reprojecting linear models (coefficients and features) rather than just pixel colors, allowing the model to react immediately to abrupt changes in camera, light, or transfer functions [S1]. It sets itself apart from its parent [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md) by maintaining a predictive linear regression model per pixel instead of a simple color accumulator, and from its sibling [Temporal Gradient Denoising](15080-temporal-gradient-denoising.md) by operating on regression coefficients and history buffers rather than spatial gradients [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Current frame's Monte Carlo (MC) estimates $\tilde{I}_j(t)$ for each pixel $j$, view matrix, per-pixel world coordinates, and the previous frame's linear model state (coefficients and feature vector) [S1].
*   **Output:** Denoised color $I_j(t)$ and updated linear model state for the next frame [S1].

**Data Structures:**
*   **Feature Vector $z_j(t)$:** A 3-component vector ($\mathbb{R}^3$) representing the exponentially weighted history buffer for pixel $j$ at time $t$ [S1].
*   **Linear Model Coefficients:** Stored per pixel, updated via Weighted Recursive Least Squares (wRLS) to account for heterogeneous noise in DVR images [S1].
*   **Velocity Vector $\upsilon_j$:** A 2D vector $(\upsilon_x, \upsilon_y)$ representing the optical flow for pixel $j$ [S1].

**Steps:**
1.  **Estimate Velocity:** Calculate per-pixel velocities $\upsilon_j$ using the view matrix and per-pixel world coordinates [S1].
2.  **Reproject Coordinates:** Define the reprojection operation $\pi(\upsilon_j)$ to find the corresponding pixel coordinate $q$ in the previous frame:
    $$ q \leftarrow \pi(\upsilon_j) = j + \upsilon_j $$
    [S1]
3.  **Retrieve History:** Retrieve the history feature $z_q(t-1)$ from the reprojected coordinate $q$ in the previous frame [S1].
4.  **Rectify History:** Apply the neighborhood clamping operator $\Psi[\cdot]$ to the reprojected history $z_q(t-1)$ using the current-frame input estimate $\tilde{I}_j(t)$ to reduce artifacts from stale history data [S1].
5.  **Update Feature Vector:** Construct the new feature vector $z_j(t)$ by combining the rectified reprojected history and the current noisy estimate:
    $$ z_j(t) = \alpha \Psi[z_q(t-1), \tilde{I}_j(t)] + (1-\alpha)\tilde{I}_j(t) $$
    [S1]
6.  **Construct Feature:** Ensure $z_j(t)$ is constructed using all three color channels simultaneously to avoid undesired color-shift effects, even though denoising is performed per channel [S1].
7.  **Update Linear Model:** Use the updated feature $z_j(t)$ and current estimate $\tilde{I}_j(t)$ to update the linear model coefficients using Weighted Recursive Least Squares (wRLS) [S1].
8.  **Predict Output:** Use the updated linear model to predict the denoised color $I_j(t)$ [S1].

**Parameters:**
*   $\alpha$: Weight for history vs. current estimate [S1]. Typical values are not given in the sources.
*   $\Psi[\cdot]$: Neighborhood clamping operator [S1]. Implementation details rely on reference [26] in the source paper [S1].

**Edge Cases and Pitfalls:**
*   **Abrupt Changes:** Standard temporal reprojection of pixel colors may fail to adapt to changes in lighting or transfer functions, whereas linear model reprojection reacts immediately to these changes, avoiding MC integration resets [S1].
*   **Color Shifts:** Denoising must be performed per channel, but the feature vector must be constructed using all three channels simultaneously to avoid color-shift effects [S1].
*   **Stale History:** Artifacts from stale history data are reduced by the neighborhood clamping operator $\Psi[\cdot]$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_reprojection_linear_models(pixel_j, current_mc_estimate, prev_frame_model, view_matrix, world_coords, alpha):
    # Step 1: Estimate Velocity
    # Compute per-pixel optical flow using the view matrix and per-pixel world coordinates [S1].
    velocity = compute_optical_flow(view_matrix, world_coords, pixel_j)

    # Step 2: Reproject Coordinates
    # Find the corresponding pixel coordinate q in the previous frame.
    q = pixel_j + velocity

    # Step 3: Retrieve History
    # Retrieve the history feature from the reprojected coordinate in the previous frame.
    prev_feature_z_q = prev_frame_model.feature_vector[q]

    # Step 4: Rectify History
    # Apply the neighborhood clamping operator Psi to reduce artifacts from stale history.
    rectified_history = neighborhood_clamping(prev_feature_z_q, current_mc_estimate)

    # Step 5 & 6: Update and Construct Feature Vector
    # Combine rectified history and current estimate using alpha.
    # Construct using all three color channels simultaneously to avoid color-shift effects [S1].
    new_feature_z_j = alpha * rectified_history + (1 - alpha) * current_mc_estimate

    # Step 7: Update Linear Model
    # Update coefficients using Weighted Recursive Least Squares (wRLS) to handle heterogeneous noise [S1].
    new_model = prev_frame_model.copy()
    # Exact wRLS update equations are not given in the sources.

    # Step 8: Predict Output
    # Use the updated linear model to predict the denoised color.
    denoised_color = predict_from_model(new_model)

    return denoised_color, new_feature_z_j, new_model

def compute_optical_flow(view_matrix, world_coords, pixel_j):
    # Compute per-pixel optical flow using the view matrix and per-pixel world coordinates [S1].
    # Implementation details are deferred to Sec. 6 of [S1].
    # Not given in the sources.
    return [0.0, 0.0]

def neighborhood_clamping(reprojected_history, current_estimate):
    # Apply neighborhood clamping operator Psi to the reprojected history.
    # Implementation details are in reference [26] of [S1].
    # Not given in the sources.
    return reprojected_history

def predict_from_model(model):
    # Use the updated linear model to predict the denoised color.
    # Standard linear regression prediction: I_j(t) = model.coefficients @ model.feature_vector.
    return model.coefficients @ model.feature_vector
```

## Subtopics

### [Dual-EMA Temporal Denoising with Variance Gate](24036-dual-ema-temporal-denoising-with-variance-gate.md)
Dual-EMA Temporal Denoising with Variance Gate is a temporal denoising method that maintains two parallel exponential-moving-average (EMA) chains to balance asymptotic quality with temporal stability. It solves the problem where spatial filtering of noisy stochastic samples lowers the quality ceiling once history is long, by keeping an accumulated path over raw samples for stable regions and a denoised path over spatially filtered frames for short histories and disoccluded regions. It sets itself apart from single-path accumulators by using a variance gate to blend these two paths per pixel, and from its parent [Temporal Reprojection for Linear Models](11484-temporal-reprojection-for-linear-models.md) by operating on pixel colors and luminance moments rather than linear model coefficients.

### Temporal Feature History Buffering
A feature vector $z_j(t)$ constructed from an exponentially weighted history buffer of MC estimates, used as input to the linear model to provide temporal stability and reduce noise variance [S1]. It updates the feature $z_j(t)$ by combining the rectified reprojected history $z_q(t-1)$ and the current noisy estimate $\tilde{I}_j(t)$: $z_j(t) = \alpha \Psi[z_q(t-1), \tilde{I}_j(t)] + (1-\alpha)\tilde{I}_j(t)$ [S1]. It applies the neighborhood clamping operator $\Psi[\cdot]$ to the reprojected history $z_q(t-1)$ using the current-frame input estimate $\tilde{I}_j(t)$ to reduce artifacts from stale history data [S1]. It constructs the feature using all three color channels simultaneously to avoid undesired color-shift effects, even though denoising is performed per channel [S1].

### VXGI 2.0 View Reprojection
A technique to reuse lighting information between different views (e.g., left and right eyes) in the same frame [S2, unofficial]. It computes lighting for the first view (e.g., left eye), reprojects matching surfaces to the second view (e.g., right eye), and fills the holes in the reprojected data [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Originated in the context of real-time Volumetric Path Tracing (VPT) for Direct Volume Rendering (DVR) [S1]. The method was proposed to address the limitations of conventional temporal reprojection, which reprojects pixel colors and fails to adapt to changes in lighting or transfer functions [S1]. It builds on the concept of exponential weighted history buffers [S1]. The VXGI 2.0 view reprojection variant was introduced as part of the Advances in Real-Time Voxel-Based GI presentation [S2, unofficial].

## Sources
[S1] Real-Time Denoising of Volumetric Path Tracing for Direct Volume Rendering, https://doi.org/10.1109/tvcg.2020.3037680, fetched 2026-10-26
[S2] Advances in Real-Time Voxel-Based GI, https://developer.nvidia.com/downloads/advances-realtime-voxel-based-gi, fetched 2026-10-29 (unofficial)
