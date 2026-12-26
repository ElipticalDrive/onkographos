# Real-Time Rendering Pipeline
## Overview
This pipeline renders Neural Duplex Radiance Fields in real-time by replacing iterative neural volume ray casting with hardware rasterization of pre-computed mesh features followed by a lightweight convolutional neural network (CNN) [S1]. It solves the performance bottleneck of neural volume rendering by decoupling geometry representation (meshes with per-vertex features) from appearance synthesis (shallow CNN) [S1]. Unlike its parent method which relies on CUDA-based neural volume rendering, this approach uses WebGL GLSL shaders to achieve cross-platform compatibility without requiring a GPU with CUDA support, trading some peak performance for broader accessibility [S1].

## How it works
The method renders a novel view in two main stages: feature buffer generation and neural aggregation [S1].

**Inputs:**
- Two trained meshes (inner and outer) representing the neural duplex radiance field [S1].
- Per-vertex radiance features attached to each mesh [S1].
- Camera parameters (view direction, projection) [S1].

**Outputs:**
- Final RGB image at the output resolution [S1].

**Data Structures:**
- **Feature Buffer:** A 2D texture at the output image resolution [S1]. Each pixel stores interpolated per-vertex features from the rasterized mesh [S1]. The feature dimension is typically 20 in the CUDA version, but reduced to 8 in the WebGL version for efficiency [S1].
- **View Direction Buffer:** A 2D texture storing the per-pixel view direction vector [S1].

**Steps:**
1. **Rasterization:** Use hardware rasterization to render the inner and outer meshes [S1]. Interpolate the per-vertex radiance features across screen space to fill the feature buffers at the output image resolution [S1].
2. **View Direction Calculation:** Compute the per-pixel view direction vector for each pixel in the output image [S1].
3. **CNN Aggregation:** Send the feature buffers and view direction buffer into a shallow CNN implemented as GLSL shaders [S1]. The CNN aggregates local radiance features to produce view-dependent RGB colors [S1].
   - The CNN is implemented in two rendering passes, one pass for each layer, to maximize efficiency [S1].
   - The convolution kernels are compact enough to be executed in a pixel-parallel manner [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_pipeline(inner_mesh, outer_mesh, camera, image_resolution, feature_dim):
    H, W = image_resolution.height, image_resolution.width
    # Step 1: Rasterization
    # Hardware rasterization renders two feature buffers at the output image resolution
    # by interpolating per-vertex radiance features across screen space [S1].
    feature_buffer_inner = [[0.0] * feature_dim for _ in range(H)]
    feature_buffer_outer = [[0.0] * feature_dim for _ in range(H)]
    # Hardware rasterization fills the buffers (conceptually: barycentric interpolation)

    # Step 2: View Direction Calculation
    view_direction_buffer = [[0.0, 0.0, 0.0] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            pixel_world_pos = camera.unproject(x, y)
            view_direction_buffer[y][x] = normalize(camera.position - pixel_world_pos)

    # Step 3: CNN Aggregation (Two passes, one pass for each layer) [S1]
    # Pass 1: Aggregate local radiance features
    intermediate_features = apply_convolution_layer(feature_buffer_inner, feature_buffer_outer, view_direction_buffer, weights_layer1)
    # Pass 2: Produce view-dependent RGB colors [S1]
    rgb_image = apply_convolution_layer(intermediate_features, [], [], weights_layer2)
    return rgb_image

def apply_convolution_layer(input_buffer, aux_buffers, view_direction_buffer, weights):
    # Standard 2D convolution with compact kernel, executed pixel-parallel [S1]
    H, W = len(input_buffer), len(input_buffer[0])
    output = [[0.0] * len(weights) for _ in range(H)]
    for y in range(H):
        for x in range(W):
            neighborhood = gather_neighborhood(input_buffer, y, x)
            for buf in aux_buffers:
                neighborhood = neighborhood + gather_neighborhood(buf, y, x)
            if view_direction_buffer:
                neighborhood = neighborhood + gather_neighborhood(view_direction_buffer, y, x)
            output[y][x] = dot_product(neighborhood, weights)
    return output

def gather_neighborhood(buffer, y, x):
    pad = 1
    y_min, y_max = max(0, y - pad), min(len(buffer), y + pad + 1)
    x_min, x_max = max(0, x - pad), min(len(buffer[0]), x + pad + 1)
    return [val for row in buffer[y_min:y_max] for val in row[x_min:x_max]]

def normalize(v):
    mag = sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return [v[0]/mag, v[1]/mag, v[2]/mag]

def dot_product(a, b):
    return sum(x * y for x, y in zip(a, b))
```

**Parameters:**
- **Feature Dimension:** 20 (CUDA version), 8 (WebGL version) [S1].
- **Optimizer:** Adam with $\beta_1 = 0.9$ and $\beta_2 = 0.999$ [S1].
- **Training Iterations:** 200,000 total; first half optimized on distillation views, second half on original training images [S1].

**Edge Cases and Pitfalls:**
- **Precision:** Reducing feature dimension from 20 to 8 in the WebGL version results in performance degradation on datasets compared to the CUDA version [S1].
- **Compatibility:** The WebGL implementation sacrifices some performance for cross-platform compatibility and eliminates the CUDA requirement [S1].

## Subtopics

### Keyword-Gated Feature System
A feature management system used in the Unity-based implementation of the real-time rendering pipeline [S2, unofficial]. All shared features (directional light, ambient, color ramp, spot lights, shadow casting) use `shader_feature_local` for zero GPU cost when disabled [S2, unofficial]. This allows toggling features on/off and confirms that keyword gating produces no visual artifacts when disabled [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Real-time frame generation is achieved through hardware rasterization and pixel-parallel CNN execution [S1].
- **Memory Complexity:** Depends on the feature buffer size (image resolution $\times$ feature dimension) and the CNN model size [S1].
- **Performance:** The WebGL version results in performance degradation on both datasets compared with the CUDA version, but brings remarkable FPS improvement for cross-platform deployment and eliminates the CUDA requirement [S1].
- **Strengths:** Cross-platform compatibility, no CUDA requirement, real-time performance [S1].
- **Limitations:** Reduced accuracy compared to the CUDA version due to architectural simplifications [S1].
- **When to Use:** When cross-platform compatibility is required and CUDA is not available [S1].
- **When Not to Use:** When maximum peak performance and highest visual fidelity are required, and a CUDA-capable GPU is available, the WebGL version's architectural simplifications (reduced feature dimension, removed final convolution layer) result in performance degradation on benchmark datasets compared to the CUDA implementation [S1].

## Background
The method is based on "Learning Neural Duplex Radiance Fields for Real-Time View Synthesis" [S1]. The real-time renderer was implemented in WebGL using GLSL shaders for cross-platform compatibility [S1]. The training is built on top of PyTorch [S1]. The Unity-based implementation includes additional features like HDRP shader compatibility, occupancy grid empty-space skipping, adaptive stepping, temporal jitter, Henyey-Greenstein phase function, and multi-scatter approximation [S2, unofficial].

## Sources
[S1] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S2] Unify volume rendering architecture with cross-pipeline spotlight support, https://github.com/llcheesell/OpenVDBForUnity/pull/3, fetched 2026-10-26 (unofficial)
