# Spacetime


## Overview
Spacetime adds a temporal dimension to the feature field, enabling real-time interpolation of both color and geometry between keyframes [S1, unofficial]. It solves the problem of rendering dynamic scenes from discrete temporal samples by conditioning the feature representation on time, distinguishing itself from explicit particle tracking or optical flow methods [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: A set of 3D Gaussians $\mathcal{G}$ with spatial parameters (position $\mu$, covariance $\Sigma$, opacity $\alpha$, spherical harmonics coefficients $\mathbf{c}$) [G], a time coordinate $t$, and camera parameters (view matrix, projection matrix, intrinsics, frame ID) [G].
- **Outputs**: A rendered image (color and depth) for the specified time $t$ and camera pose [G].

### Data Structures
The core data structure is the Gaussian packet, which includes:
- `get_features`: The base feature vector (e.g., SH coefficients or MLP input features) associated with each Gaussian [S4, unofficial].
- `unique_kfIDs`: An integer array indicating which keyframe(s) each Gaussian was primarily associated with or trained on [S4, unofficial].
- `d_xyz`: Deformation deltas, used for temporal interpolation in dynamic variants [S2, unofficial].

### Steps
1. **Time Feature Generation**: Compute the time feature $\gamma(t)$ for the desired rendering time $t$ using positional encoding or a learned embedding [S3].
2. **Deformation Interpolation**: For discrete keyframe-based training, calculate current and next interpolation frame IDs, query deformation deltas, and linearly blend them if the frame is not a multiple of 4 [S2, unofficial].
3. **Feature Conditioning**: Input the spatial position $\mathbf{x}$, the time feature $\gamma(t)$, and potentially other attributes into the feature network to retrieve the color and deformation parameters for that specific time [S1, unofficial][S3].
4. **Rendering**: Rasterize the Gaussians using standard 3D Gaussian Splatting with the time-conditioned features for color and the interpolated positions for geometry [G].

### Formulas
The attenuated time feature $\gamma_{time}(t)$ used in some implementations to prevent overfitting to time in deforming regions is given by [S3]:

$$
\gamma_{time}(t) = \gamma(t) e^{-\frac{\lambda}{2} \frac{L(\gamma(t))}{\Delta x}}
$$

Where:
- $\gamma(t)$ is the original time feature [S3].
- $\Delta x$ is the norm of the deformation distance [S3].
- $\lambda$ is the attenuation strength hyperparameter [S3].
- $L(\gamma(t))$ is a term related to the feature magnitude that scales with feature energy [S3].

### Parameters
- **Attenuation strength $\lambda$**: Controls the degree of time feature attenuation. Set to 60 in experiments [S3].
- **Blend alpha $\alpha$**: Used in conditional feature blending for visualization. Set to 0.1 [S4, unofficial].

### Edge Cases and Pitfalls
- **Noisy Reconstructions**: In monocular settings, relying solely on the time feature can cause the radiance field to overfit to time rather than learning correct geometry, leading to noisy novel view synthesis [S3]. The attenuation method mitigates this by reducing time feature frequency when deformation distance is large [S3].
- **Discrete Keyframe Artifacts**: Without interpolation, rendering between keyframes may result in popping or discontinuities [S2, unofficial]. Temporal interpolation of features or deformations is required [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_spacetime(gaussians, camera, time_t, lambda_atten=60, optimize_sync_iters=0):
    # 1. Generate time feature via positional encoding [G]
    gamma_t = [math.sin(2.0 ** i * math.pi * time_t) for i in range(10)]

    # 2. Interpolate deformation deltas across discrete keyframes [S2, unofficial]
    curr_int_fid = (camera.frame_id // 4) * 4
    next_int_fid = (curr_int_fid + 1) * 4
    time_steps_denom = 1.0
    d_xyz_curr = gaussians.query_dmlp(curr_int_fid / time_steps_denom)

    if camera.frame_id % 4 == 0 or gaussians.iteration <= optimize_sync_iters:
        d_xyz = d_xyz_curr
    else:
        d_xyz_next = gaussians.query_dmlp(next_int_fid / time_steps_denom)
        d_xyz = 0.25 * ((camera.frame_id - curr_int_fid) * d_xyz_next + (next_int_fid - camera.frame_id) * d_xyz_curr)

    # 3. Attenuate time feature for large deformations to prevent overfitting [S3]
    delta_x_norm = math.sqrt(sum(d_xyz[i]**2 for i in range(3)))
    feature_norm = math.sqrt(sum(gaussians.get_features[i]**2 for i in range(len(gaussians.get_features))))
    attenuation_factor = math.exp(-0.5 * lambda_atten * feature_norm / (delta_x_norm + 1e-6))
    gamma_time = [gamma_t[i] * attenuation_factor for i in range(len(gamma_t))]

    # 4. Compute final positions and query features from the conditioned field [G]
    final_positions = [gaussians.positions[i] + d_xyz[i] for i in range(3)]
    final_features = gaussians.query_conditioned_field(final_positions, gamma_time)

    # 5. Rasterize using standard 3D Gaussian Splatting [G]
    image = gaussians.rasterize(final_positions, final_features, camera)
    return image
```

## Subtopics

### Temporal Gaussian Interpolation
A variant used in the Gaussian Flow (GToF) context for the ToRF scene type. It ensures smooth motion between discrete keyframes by linearly interpolating deformation deltas ($d\_xyz$) across time steps [S2, unofficial]. It calculates current and next interpolation frame IDs based on `view.frame_id // 4` and blends the deltas if the frame is not a multiple of 4 [S2, unofficial]. It is chosen when discrete keyframe-based training is used but smooth temporal rendering is required [S2, unofficial].

### Attenuating Time Feature
A technique introduced in Ced-NeRF to reduce the frequency of the time feature for deforming parts of the scene. It prevents the radiance field from relying solely on time features, which causes noisy novel view synthesis [S3]. It is chosen when deformation is significant, as it forces the network to learn geometry from coordinates rather than just time [S3].

### Conditional Feature Blending for Time Shader
A visualization and debugging method that blends Gaussian features with a colormap based on keyframe IDs. It is controlled by a UI checkbox and uses a blend alpha of 0.1 [S4, unofficial]. It is not a production rendering method but a tool for inspecting which keyframes influence which Gaussians [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Real-time interpolation of color and geometry is achievable [S1, unofficial]. Interpolation overhead depends on the implementation [S2, unofficial].
- **Memory Complexity**: Explicit interpolation requires storing deformation deltas [S2, unofficial]. Neural fields add weight overhead [S3].
- **Measured Performance**: Ced-NeRF reports efficient performance on a single RTX 3090 GPU [S3].
- **Strengths**: Enables real-time interpolation of dynamic scenes from discrete temporal samples [S1, unofficial]. Prevents noisy reconstructions via time feature attenuation [S3].
- **Limitations**: Monocular settings are prone to noisy novel view synthesis without proper regularization [S3]. Relies on the quality of the time feature encoding [S3].

## Background
Spacetime feature extension was introduced as part of the broader evolution of 4D Gaussian Splatting methods. It is cited in the context of "Flow, Tracking, and Control" methods, distinguishing it from Gaussian-Flow (which uses velocity fields) and Gaussian Splatting Lucas-Kanade (which uses optical flow) [S1, unofficial]. The approach builds on the concept of adding a temporal dimension to feature fields, adapting it for Gaussian Splatting to enable real-time interpolation [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] brownvc/gftorf, https://github.com/brownvc/gftorf, fetched 2026-10-27 (unofficial)
[S3] Ced-NeRF: A Compact and Efficient Method for Dynamic Neural Radiance Fields, https://doi.org/10.1609/aaai.v38i4.28138, fetched 2026-10-26
[S4] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
