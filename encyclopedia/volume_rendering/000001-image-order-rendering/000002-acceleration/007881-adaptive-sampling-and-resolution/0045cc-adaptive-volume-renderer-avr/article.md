# Adaptive Volume Renderer (AVR)

Also called: Adapted version of differentiable ray marching algorithm, RM-LSTM based adaptive sampling

## Overview
The Adaptive Volume Renderer (AVR) is a rendering procedure that combines adaptive ray sampling with standard volume rendering to reduce computational cost while maintaining visual quality [S1, unofficial]. It addresses the high computational expense of standard volume rendering in Neural Radiance Fields (NeRFs) by using a Long Short-Term Memory (LSTM) network to predict a surface intersection point, then sampling points around that point for volume rendering [S1, unofficial]. It sets itself apart from its sibling [Raymarcher](14469-adaptive-ray-sampling.md) by performing local volume integration rather than outputting a single color point, and from Standard Volume Rendering by reducing the number of neural network queries through adaptive depth prediction [S1, unofficial].

## How it works
The method operates on a locally conditioned NeRF framework, specifically modifying the PixelNeRF architecture [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A source view image and camera pose [S1, unofficial].
*   **Output:** Rendered RGB image for a target view [S1, unofficial].

**Data Structures:**
1.  **Latent Feature Vector:** Output of the CNN encoder (e.g., ResNet 34) [S1, unofficial].
2.  **RM-LSTM State:** Hidden and cell states for the LSTM with 512 feature channels [S1, unofficial].
3.  **Ray Parameters:** Origin, direction, near plane ($t_{\text{near}}=0.5$), and far plane ($t_{\text{far}}=2.0$) [S1, unofficial].
4.  **Sample Points:** A set of $n=10$ 3D coordinates around the predicted depth [S1, unofficial].

**Numbered Steps:**

1.  **Feature Extraction:** Extract latent features from the input source view using a CNN encoder (e.g., pretrained ResNet 34) [S1, unofficial].
2.  **LSTM Initialization:** Initialize the RM-LSTM with the extracted latent features [S1, unofficial].
3.  **Adaptive Step Prediction:** Run the RM-LSTM for a fixed number of steps (10 steps) [S1, unofficial]. In each step, the LSTM predicts a step length along the ray and updates the current depth $t$ [S1, unofficial].
4.  **Depth Regularization:** During training, penalize the final predicted depth if it falls outside the bounds $[0.5, 2.0]$ to guide convergence [S1, unofficial].
5.  **Local Sampling:** Let $t_{\text{pred}}$ be the final depth output by the RM-LSTM [S1, unofficial]. Sample $n=10$ points within the neighborhood $[t_{\text{pred}} - 0.05, t_{\text{pred}} + 0.05]$ along the ray [S1, unofficial].
6.  **Volume Rendering:** Perform standard volume rendering along these $n$ sampled points using the NeRF network to compute density $\sigma$ and color $c$, then calculate the final RGB value [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_volume_rendering(source_view, camera_pose, nerf_network, lstm_model, latent_encoder):
    """
    Renders a target view using the Adaptive Volume Renderer method.
    
    Args:
        source_view: Input image tensor.
        camera_pose: Camera extrinsics and intrinsics for the target view.
        nerf_network: The trained NeRF model (MLP).
        lstm_model: The RM-LSTM model with 512 feature channels.
        latent_encoder: CNN encoder (e.g., ResNet 34).
        
    Returns:
        rendered_rgb: Rendered RGB image tensor.
    """
    # Step 1: Extract latent features
    latent_features = latent_encoder(source_view)
    
    # Initialize ray parameters
    near_plane = 0.5
    far_plane = 2.0
    
    # Get all rays for the target view
    rays = get_rays_from_camera(camera_pose)
    
    rendered_rgb = zeros(len(rays), 3)
    
    for i, ray in enumerate(rays):
        # Step 2 & 3: Run RM-LSTM to predict depth
        # LSTM has 512 channels, runs for 10 steps
        current_depth = near_plane
        lstm_hidden_state = zeros(512)
        lstm_cell_state = zeros(512)
        
        for step in range(10):
            # LSTM predicts step length and updates depth
            step_length, current_depth, lstm_hidden_state, lstm_cell_state = lstm_model(
                latent_features, 
                current_depth, 
                lstm_hidden_state, 
                lstm_cell_state
            )
            
            # Step 4: Depth Regularization (training only)
            # if current_depth < near_plane or current_depth > far_plane:
            #     loss += regularization_penalty(current_depth)
        
        # Step 5: Sample points around predicted depth
        predicted_depth = current_depth
        neighborhood_radius = 0.05
        num_samples = 10
        
        # Generate sample depths in [predicted_depth - 0.05, predicted_depth + 0.05]
        sample_depths = linspace(predicted_depth - neighborhood_radius, predicted_depth + neighborhood_radius, num_samples)
        
        # Convert depths to 3D points along the ray
        sample_points = [ray.origin + ray.direction * d for d in sample_depths]
        
        # Step 6: Standard volume rendering on sampled points
        densities, colors = nerf_network(sample_points)
        
        # Compute distances between consecutive samples
        deltas = diff(sample_depths)
        # Append a small delta for the last sample to complete the interval
        deltas = deltas + [deltas[-1]]
        
        # Compute alpha for each sample: alpha_i = 1 - exp(-sigma_i * delta_i)
        alphas = [1.0 - exp(-densities[j] * deltas[j]) for j in range(num_samples)]
        
        # Compute transmittance: T_0 = 1, T_{i+1} = T_i * (1 - alpha_i)
        transmittance = [1.0]
        for j in range(num_samples - 1):
            transmittance.append(transmittance[-1] * (1.0 - alphas[j]))
            
        # Compute contribution: C = sum(T_i * alpha_i * color_i)
        final_color = [0.0, 0.0, 0.0]
        for j in range(num_samples):
            for k in range(3):
                final_color[k] += transmittance[j] * alphas[j] * colors[j][k]
        
        rendered_rgb[i] = final_color
        
    return rendered_rgb

def get_rays_from_camera(camera_pose):
    # Returns a list of (origin, direction) tuples for each pixel
    return []

def zeros(n, d=1):
    return [[0.0] * d for _ in range(n)] if d > 1 else [0.0] * n

def linspace(start, stop, num):
    if num == 1: return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]

def diff(arr):
    return [arr[i+1] - arr[i] for i in range(len(arr)-1)]

def exp(x):
    # Standard exponential function
    return __import__('math').exp(x)
```

**Parameters:**
*   **RM-LSTM Feature Channels:** 512 [S1, unofficial].
*   **RM-LSTM Steps:** 10 [S1, unofficial].
*   **Volume Rendering Sample Count ($n$):** 10 [S1, unofficial].
*   **Sampling Neighborhood Radius:** $\pm 0.05$ around the predicted depth [S1, unofficial].
*   **Depth Bounds:** Near plane 0.5, Far plane 2.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Prediction Error:** The method relies on the LSTM accurately predicting the surface neighborhood; if the prediction is poor, the local sampling may miss the object [S1, unofficial]. Training mitigates this by applying a regularization term that penalizes final depths outside the $[0.5, 2.0]$ bounds [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Significantly faster than standard volume rendering [S1, unofficial]. The LSTM predicts the depth in 10 steps, and only $n=10$ NeRF queries are performed per ray [S1, unofficial].
*   **Memory Complexity:** Low [G]. Requires storing the LSTM state and a small number of sample points per ray [G].
*   **Measured Performance:** On the ShapeNet cars dataset, AVR achieves a rendering speed of 4.2 fps, compared to 0.4 fps for standard volume rendering (~7x faster) [S1, unofficial].
*   **Quality:** AVR achieves PSNR 23.22, SSIM 0.9056, and LPIPS 0.108, which is comparable to standard volume rendering (PSNR 23.34, SSIM 0.9048, LPIPS 0.111) [S1, unofficial].
*   **Strengths:** Maintains high visual fidelity while reducing computational cost by an order of magnitude [S1, unofficial].
*   **Limitations:** Requires training the LSTM alongside the NeRF [G]. Performance depends on the accuracy of the LSTM depth prediction [G].
*   **When to Use:** When rendering speed is critical but high quality is still required, and a source view is available for latent feature extraction [G].
*   **When Not to Use:** When no source view is available, or when the scene geometry is too complex for the LSTM to predict accurate surface depths [G].

## Background
The Adaptive Volume Renderer was proposed by Philipp Henzler, Jeremy Reizenstein, Patrick Labatut, Roman Shapovalov, and Tobias in a project adapting the PixelNeRF architecture [S1, unofficial]. It was developed to improve the efficiency of locally conditioned NeRFs by combining the speed of adaptive ray marching with the quality of volume rendering [S1, unofficial]. The method builds on the PixelNeRF framework, which uses a CNN encoder to extract latent features from a source view [S1, unofficial].

## Sources
[S1] Combining Volume Rendering with Adaptive Ray Marching in Neural ..., https://adaptivevolumerenderer.github.io/, fetched 2026-10-28 (unofficial)
