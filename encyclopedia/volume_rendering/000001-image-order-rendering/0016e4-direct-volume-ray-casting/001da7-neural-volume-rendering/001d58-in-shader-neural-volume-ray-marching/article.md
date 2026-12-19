# In-Shader Neural Volume Ray Marching

Also called: In-Shader Inference, in-shader rendering

## Overview
In-Shader Neural Volume Ray Marching is a rendering technique that evaluates the neural network (typically an MLP or hash-grid-based network) directly inside a CUDA kernel for each sample point along a ray, rather than pre-decoding the volume into a 3D texture or using sample-streaming [S1, unofficial][S2]. It solves the performance bottleneck of global GPU memory accesses by fusing hash grid encoding into the MLP and managing network inputs/outputs locally within threadblocks via shared memory [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained neural volume representation (e.g., `TcnnDeviceVolume` or `FvsrnDeviceVolume`), camera parameters (origin, direction, view matrix), transfer function, and rendering parameters (shading mode, step size) [S1, unofficial].
*   **Output:** A 2D framebuffer containing the accumulated color and alpha for each pixel.

**Data Structures:**
*   **Neural Volume Wrapper:** A CUDA device class wrapping the neural network [S1, unofficial].
    *   `TcnnDeviceVolume<N, N_FEATURES_PER_LEVEL>`: For standard networks. Template parameters: `N` (network width, typically 16, 32, or 64), `N_FEATURES_PER_LEVEL` (features per hash grid level) [S1, unofficial]. Provides `init()`, `launch2D()`, and `sample(p)` methods.
    *   `FvsrnDeviceVolume<N>`: For fV-SRN networks. Used when `N_FEATURES_PER_LEVEL == -2`. Supports widths from $16 \times 1$ to $16 \times 8$ [S1, unofficial]. Provides `init()`, `launch()`, and `sample(p)` methods.
*   **Render Context:** Contains camera, transfer function, framebuffer, and rendering mode (`GRADIENT_SHADING` or `SINGLE_SHADE_HEURISTIC`) [S1, unofficial].

**Numbered Steps:**

1.  **Ray Initialization:**
    *   Transform the camera origin from camera space to world space: $\mathbf{o} = \text{xfmPoint}(\mathbf{W}_{to}, \mathbf{p}_{cam})$ [S1, unofficial].
    *   Construct the ray direction $\mathbf{d}$ using the camera's forward, horizontal, and vertical vectors, shifted by the normalized screen position $(u - 0.5, v - 0.5)$, then normalized [S1, unofficial].

2.  **Bounding Box Intersection:**
    *   Intersect the ray with the volume bounding box. If no intersection is found, return the background color and alpha [S1, unofficial].

3.  **Ray Marching Loop:**
    *   Iterate through the ray using an iterator. For each step interval $[t_{start}, t_{end}]$:
        *   Compute the sample position $\mathbf{p}$ using jittered linear interpolation:
            $$ \mathbf{p} = \mathbf{o} + \text{lerp}(\text{jitter}, t_{start}, t_{end}) \cdot \mathbf{d} $$
        *   **Neural Inference:** Sample the neural volume at $\mathbf{p}$ using the network's `sample(p)` method. This replaces traditional texture lookups with direct CUDA inference [S1, unofficial][S2].
        *   **Gradient Estimation (Optional):** If `params.mode == GRADIENT_SHADING`, estimate the volume gradient numerically using finite differences:
            $$ \nabla V \approx \frac{V(\mathbf{p} + \mathbf{\epsilon}) - V(\mathbf{p} - \mathbf{\epsilon})}{2\epsilon} $$
            where $\epsilon$ is `params.grad_step`. Negate the gradient for shading [S1, unofficial].
        *   **Transfer Function:** Apply the transfer function to the sampled value to obtain sample color $\mathbf{c}_s$ and sample alpha $\alpha_s$. Apply opacity correction for the step size $\Delta t = t_{end} - t_{start}$ [S1, unofficial].
        *   **Shading (Optional):**
            *   If `GRADIENT_SHADING`: Transform the gradient to world space $\mathbf{N}_w = \text{xfmNormal}(\mathbf{O}_{to}, \nabla V)$ [S1, unofficial]. Compute shaded color using ambient and directional light parameters [S1, unofficial]. Interpolate between raw sample color and shaded color using `shadingScale`:
                $$ \mathbf{c}_{final} = \text{lerp}(\text{shadingScale}, \mathbf{c}_s, \mathbf{c}_{shaded}) $$
            *   If `SINGLE_SHADE_HEURISTIC`: Track the point of highest density $\alpha_{max}$ and its position $\mathbf{p}_{max}$ [S1, unofficial].
        *   **Compositing:** Accumulate the sample into the frame buffer using front-to-back blending:
            $$ \mathbf{C}_{out} += \tau \cdot \mathbf{c}_{final} \cdot \alpha_s $$
            $$ \alpha_{out} += \tau \cdot \alpha_s $$
            where $\tau = 1 - \alpha_{out}$ is the current transmittance [G].
        *   **Termination:** Continue while the ray is alive and $\alpha_{out} < 1 - \epsilon$ (nearly one) [S1, unofficial].

4.  **Single Shade Heuristic (Optional):**
    *   If `params.mode == SINGLE_SHADE_HEURISTIC` and a highest density point was found:
        *   Calculate transmittance from $\mathbf{p}_{max}$ to the light source using a secondary ray march [S1, unofficial].
        *   Interpolate the final color:
            $$ \mathbf{C}_{out} = \text{lerp}(\text{shadingScale}, \mathbf{C}_{out}, \mathbf{c}_{max} \cdot \alpha_{max} \cdot T_{light}) $$
            where $\mathbf{c}_{max}$ is the color at the highest density point and $T_{light}$ is the transmittance to the light [S1, unofficial].

**Parameters:**
*   `params.mode`: Shading mode. Values: `GRADIENT_SHADING`, `SINGLE_SHADE_HEURISTIC` [S1, unofficial].
*   `params.scivis_shading_scale`: Scalar float controlling interpolation weight between raw and shaded color in gradient mode [S1, unofficial].
*   `params.grad_step`: Step size for numerical gradient estimation [S1, unofficial].

**Pitfalls:**
*   **Unsupported MLP Width:** The network width must be 16, 32, or 64 for standard networks, or a multiple of 16 ($16 \times 1$ to $16 \times 8$) for fV-SRN. Otherwise, the renderer prints an error and returns without rendering [S1, unofficial].
*   **Encoding Mismatch:** `N_FEATURES_PER_LEVEL` cannot be -1 for in-shader rendering [S1, unofficial].
*   **Encoding/Output Width:** Unlike some concurrent implementations, this method does *not* require the MLP width to be identical to the output size of the encoding layer [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for In-Shader Neural Volume Ray Marching
# Assumes standard vector/math operations: vec2, vec3, mat4, @, normalize, dot, lerp, uniform, intersect_aabb

def in_shader_raymarching(screen_pos, resolution, camera, volume, tfn, params):
    # 1. Ray Initialization
    uv = vec2(screen_pos.x / resolution.x, screen_pos.y / resolution.y)
    ray_origin = camera.world_to_camera @ camera.position
    ray_dir = normalize(camera.forward + (uv.x - 0.5) * camera.right + (uv.y - 0.5) * camera.up)
    
    # 2. Bounding Box Intersection
    t0, t1 = intersect_aabb(ray_origin, ray_dir, volume.bbox)
    if t0 > t1:
        return vec3(0.0), 0.0
    
    # 3. Ray Marching Loop
    accumulated_color = vec3(0.0)
    accumulated_alpha = 0.0
    highest_density = 0.0
    highest_color = vec3(0.0)
    highest_pos = vec3(0.0)
    transmittance = 1.0
    
    t = t0
    step_size = params.step_size
    
    while t < t1 and accumulated_alpha < 0.999:
        jitter = uniform(0.0, 1.0)
        p = ray_origin + (t + jitter * step_size) * ray_dir
        
        # Neural Inference
        value = volume.sample(p)
        
        # Transfer Function
        sample_color, sample_alpha = tfn.apply(value)
        
        # Shading
        if params.mode == GRADIENT_SHADING:
            eps = params.grad_step
            grad = vec3(
                (volume.sample(p + vec3(eps, 0, 0)) - volume.sample(p - vec3(eps, 0, 0))) / (2 * eps),
                (volume.sample(p + vec3(0, eps, 0)) - volume.sample(p - vec3(0, eps, 0))) / (2 * eps),
                (volume.sample(p + vec3(0, 0, eps)) - volume.sample(p - vec3(0, 0, eps))) / (2 * eps)
            )
            grad = -grad
            N_world = transpose(inverse(camera.camera_to_world)) @ grad
            L = normalize(params.light_dir)
            shaded_color = vec3(0.2) + max(dot(N_world, L), 0.0) * vec3(0.8)
            sample_color = lerp(params.shading_scale, sample_color, shaded_color)
            
        elif params.mode == SINGLE_SHADE_HEURISTIC:
            if value > highest_density:
                highest_density = value
                highest_color = sample_color
                highest_pos = p
        
        # Composite
        accumulated_color += transmittance * sample_color * sample_alpha
        accumulated_alpha += transmittance * sample_alpha
        transmittance *= (1.0 - sample_alpha)
        
        t += step_size
    
    # 4. Single Shade Heuristic Post-Processing
    if params.mode == SINGLE_SHADE_HEURISTIC and highest_density > 0.0:
        light_transmittance = 1.0
        t_light = 0.0
        while t_light < 1.0:
            p_light = highest_pos + t_light * params.light_dir
            val_light = volume.sample(p_light)
            light_transmittance *= (1.0 - val_light * params.density_scale)
            t_light += params.step_size
        final_shaded_color = highest_color * highest_density * light_transmittance
        accumulated_color = lerp(params.shading_scale, accumulated_color, final_shaded_color)
        
    return accumulated_color, accumulated_alpha
```

## Subtopics

### [Radiance-Predicting Neural Networks (RPNN)](7049-radiance-predicting-neural-networks-rpnn.md)
Uses an MLP to predict radiance for various shading configurations combined with Monte Carlo integration, handling multiple scattering through learned predictions rather than explicit volumetric integration.

### [Neural Cloud Shading with Triplane Encoding](18120-neural-cloud-shading-with-triplane-encoding.md)
Replaces volumetric ray marching with a neural shading model applied to rasterized mesh geometry, eliminating volume integration entirely.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot C)$, where $N$ is the number of samples per ray and $C$ is the cost of a single neural network inference [G]. The cost $C$ is significantly reduced compared to CPU-side inference or global memory-bound approaches due to shared memory usage and fused encoding [S2].
*   **Memory Complexity:** $O(M)$, where $M$ is the size of the neural network weights and hash grids [G]. Shared memory usage is limited to threadblock-local storage for inputs/outputs, minimizing global memory bandwidth pressure [S2].
*   **Performance:** Achieves real-time performance on modern GPUs by eliminating global memory accesses and leveraging tensor cores for matrix multiplications within the MLP [S2].
*   **Strengths:** High performance, low memory bandwidth usage, compatibility with Tiny-CUDA-NN framework, supports various shading modes [S1, unofficial][S2].
*   **Limitations:** Requires CUDA programming expertise, limited to NVIDIA GPUs (due to CUDA dependency), network width constraints (16, 32, 64, etc.) [S1, unofficial].
*   **When to use:** Real-time neural volume rendering where performance is critical and the target hardware is NVIDIA-based [S2].
*   **When not to use:** Cross-platform requirements (non-CUDA), or when the neural network architecture does not fit the supported width constraints [S1, unofficial].

## Background
In-Shader Neural Volume Ray Marching was developed as part of the InstantVNR project by Qi Wu and the VIDILabs team [S1, unofficial]. It was concurrently developed by Weiss et al. [S2]. The method was introduced to address the performance limitations of previous neural volume rendering techniques that relied on global memory accesses or sample streaming [S2]. It builds on the principles of neural volume rendering [1576-neural-volume-rendering.md] and leverages the Tiny-CUDA-NN framework for efficient neural network execution on GPUs [S1, unofficial][S2].

## Sources
[S1] VIDILabs/instantvnr, https://github.com/VIDILabs/instantvnr, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
