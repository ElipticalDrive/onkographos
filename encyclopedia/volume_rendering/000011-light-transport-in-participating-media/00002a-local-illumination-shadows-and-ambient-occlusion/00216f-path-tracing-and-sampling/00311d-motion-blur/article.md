# Motion Blur


## Overview
Motion blur simulates the integration of radiance over a finite shutter interval $[t_0, t_1]$ [S2, unofficial][S5]. In path tracing, each ray sample uses a different time, resulting in natural motion blur [S2, unofficial]. Unlike static rendering, this method requires temporal interpolation of transforms or explicit multi-frame accumulation to model the exposure time [S2, unofficial][S4, S5].

## How it works
The implementation of motion blur depends on the rendering paradigm (path tracing, rasterization, or neural rendering) and the nature of the motion (object, camera, or volumetric) [S2, unofficial][S3, S4, S5].

### Inputs and Outputs
*   **Inputs:** Shutter interval $[t_0, t_1]$ (or duration $\tau$), scene geometry/transforms, camera intrinsics/extrinsics, and optionally per-object velocity data or learned temporal parameters [S2, unofficial][S3, S4, S5].
*   **Outputs:** A single blurred image frame or a set of intermediate frames for accumulation [S2, unofficial][S4, S5].

### Data Structures
*   **Transform History:** For path tracing, objects must store transform matrices (or velocity vectors) at $t_0$ and $t_1$ (or a trajectory function) to allow interpolation [S2, unofficial][S5].
*   **Temporal Samples:** For rasterization-based methods (e.g., 3DGS), a list of $M$ or $N$ camera poses and scene states corresponding to uniform or weighted timestamps within the shutter interval [S4, S5].
*   **Frequency Masks (Gabor Fields):** For Gabor-based volume rendering, ray visibility masks pre-computed based on attenuation thresholds [S1].

### Steps

#### 1. Path Tracing Approach (Object Motion)
This method samples a single time instance per ray [S2, unofficial].

1.  **Sample Time:** Generate a uniform random number $u \in [0, 1]$ [S2, unofficial]. Compute the sampled time:
    $$ t = \text{lerp}(t_0, t_1, u) $$
    [S2, unofficial]
2.  **Interpolate Transforms:** For each object intersected by the ray, evaluate its world transform at time $t$ [S2, unofficial]. If per-object velocity $\mathbf{v}$ is available:
    $$ \mathbf{p}(t) = \mathbf{p}(t_0) + \mathbf{v} \cdot (t - t_0) $$
    Otherwise, interpolate between stored keyframe transforms [S2, unofficial][S5].
3.  **Trace Ray:** Cast the ray through the scene using the interpolated geometry [S2, unofficial].
4.  **Accumulate:** Repeat for multiple samples per pixel (or use the single sample if the path tracer handles temporal integration via multiple rays) to reduce noise [S2, unofficial].

#### 2. Rasterization/Neural Rendering Approach (Camera Motion & Multi-Frame)
This method renders multiple sharp frames and averages them [S4, S5].

1.  **Define Timestamps:** Uniformly sample $N$ timestamps within the shutter time $\tau$ [S5]. The $i$-th timestamp is:
    $$ t_i = \frac{i}{N} \tau, \quad i = 0, \dots, N-1 $$
    [S5]
2.  **Compute Weights:** Assign sampling weights $w_i$ such that $\sum w_i = 1$ [S5]. For uniform sampling, $w_i = 1/N$ [S5]. In learnable models (e.g., Deblur-GS), $w_i$ is a learnable parameter optimized jointly with scene parameters [S5].
3.  **Render Intermediate Frames:** For each $t_i$:
    *   Interpolate camera pose to $t_i$ [S4, S5].
    *   Render the scene (rasterize Gaussians or ray march volumes) to obtain sharp image $I_i$ [S4, S5].
4.  **Accumulate:** Compute the final blurred image $B$:
    $$ B = \sum_{i=0}^{N-1} w_i I_i $$
    [S5]

#### 3. Gabor Field Volume Rendering (Attenuation & Culling)
This method uses frequency-domain analysis to cull primitives that would be heavily blurred [S1].

1.  **Define Motion:** Specify linear motion direction $\vec{d}$ and magnitude $m$ [S1].
2.  **Compute Attenuation:** For each Gabor primitive with orientation $\vec{\omega}$, compute the expected attenuation in the frequency domain:
    $$ \text{attenuation} = \left| \text{sinc}(m |\vec{\omega} \cdot \vec{d}|) \right| $$
    [S1]
    *   Note: $\text{sinc}(x) = \frac{\sin(\pi x)}{\pi x}$.
3.  **Cull Primitives:** Compare attenuation against a manually selected threshold [S1]. If attenuation is below the threshold, cull the primitive (or specific orientation/frequency bin) from rendering [S1].
    *   *Pitfall:* When $\vec{\omega}$ and $\vec{d}$ are parallel, $|\vec{\omega} \cdot \vec{d}|$ is maximized, causing destructive interference (high attenuation) [S1]. When perpendicular, attenuation is minimal [S1].
4.  **Render:** Render the remaining primitives [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pixel_to_direction(uv, cam_rot):
    # Standard pinhole camera ray generation
    return normalize(cam_rot @ vec3(uv.x, uv.y, 1.0))

def trace_ray_path_tracing(origin, direction, objects, time):
    # Standard path tracing intersection and shading
    closest = None
    min_t = float('inf')
    for obj in objects:
        t_hit = intersect(obj, origin, direction, time)
        if 0 < t_hit < min_t:
            min_t = t_hit
            closest = obj
    if closest is None:
        return vec3(0.0)
    return shade(closest, origin, direction, min_t, time)

def rasterize_scene(scene, cam_pos, cam_rot):
    # Standard rasterization of scene primitives
    return render_primitives(scene.primitives, cam_pos, cam_rot)

def render_motion_blur_path_tracing(camera_keyframes, scene_objects, t0, t1, rng, pixel_uv):
    u = rng.random()
    t = t0 + u * (t1 - t0)
    cam_pos = camera_keyframes[0].pos + u * (camera_keyframes[1].pos - camera_keyframes[0].pos)
    cam_rot = camera_keyframes[0].rot + u * (camera_keyframes[1].rot - camera_keyframes[0].rot)
    ray_origin = cam_pos
    ray_direction = pixel_to_direction(pixel_uv, cam_rot)
    color = trace_ray_path_tracing(ray_origin, ray_direction, scene_objects, t)
    return color

def render_motion_blur_rasterization(camera_keyframes, scene, t0, t1, N, weights):
    blurred_image = np.zeros(scene.resolution)
    for i in range(N):
        t_i = t0 + (i / N) * (t1 - t0)
        cam_pos = camera_keyframes[0].pos + (i / N) * (camera_keyframes[1].pos - camera_keyframes[0].pos)
        cam_rot = camera_keyframes[0].rot + (i / N) * (camera_keyframes[1].rot - camera_keyframes[0].rot)
        frame_i = rasterize_scene(scene, cam_pos, cam_rot)
        blurred_image += weights[i] * frame_i
    return blurred_image

def compute_gabor_attenuation(motion_magnitude, motion_direction, primitive_orientation):
    dot_product = np.dot(primitive_orientation, motion_direction / np.linalg.norm(motion_direction))
    arg = motion_magnitude * np.abs(dot_product)
    if arg == 0:
        return 1.0
    return np.abs(np.sin(np.pi * arg) / (np.pi * arg))
```

### Parameters
*   **Shutter Interval $[t_0, t_1]$:** Defines the exposure time [S2, unofficial][S5].
*   **Number of Samples $N$ or $M$:** Number of intermediate frames to render [S4, S5]. Typical values: $N=6$ for 3DGS [S4], or higher for path tracing to reduce noise [S2, unofficial].
*   **Motion Magnitude $m$:** Distance traveled during the shutter interval [S1]. Used in Gabor attenuation [S1].
*   **Multiplier `mbmult`:** In Phoenix simulations, a multiplier affecting motion blur strength [S3]. This value can be a negative number [S3].
*   **Threshold:** Manually selected value for culling Gabor primitives based on attenuation [S1].
*   **Self-Intersection:** In mesh motion blur, shifting vertices by velocity can cause self-intersection [S3]. A pre-pass or self-intersection check (e.g., `mbself` in Phoenix) is required but expensive [S3].
*   **Grid-based Volumetric Blur:** The Grid-based method in Phoenix requires more memory and a pre-pass [S3]. It only applies to Volumetric, Volumetric Geometry, and Volumetric Heat Haze modes, not Mesh or Ocean Mesh [S3].
*   **Camera Motion Assumption:** In 3DGS camera motion blur, it is assumed that images at all instants are sharp; blur arises solely from temporal averaging [S4].

### Edge Cases and Pitfalls
*   **Precision:** Interpolating transforms for large motions can cause artifacts if the motion is non-linear [S2, unofficial][S5]. Using velocity vectors is more accurate for linear motion [S2, unofficial][S5].
*   **Self-Intersection:** In mesh motion blur, shifting vertices by velocity can cause self-intersection [S3]. A pre-pass or self-intersection check (e.g., `mbself` in Phoenix) is required but expensive [S3].
*   **Grid-based Volumetric Blur:** The Grid-based method in Phoenix requires more memory and a pre-pass [S3]. It only applies to Volumetric, Volumetric Geometry, and Volumetric Heat Haze modes, not Mesh or Ocean Mesh [S3].
*   **Gabor Orientation Selectivity:** Low peak frequencies in Gabor kernels reduce orientation selectivity, but the attenuation model still provides practical speedups (1.78x) and particle count reduction (23%) [S1].
*   **Camera Motion Assumption:** In 3DGS camera motion blur, it is assumed that images at all instants are sharp; blur arises solely from temporal averaging [S4].

## Subtopics

### [Motion Blur via Sub-frame Optimization](11034-motion-blur-via-sub-frame-optimization.md)
This method models motion blur in radiance fields by approximating the continuous integral of ray accumulation over the shutter open time as a finite sum of $N$ intermediate sub-frames, jointly optimizing sub-frame camera poses with the radiance field. It sets itself apart from synthetic motion blur simulation by treating motion blur as a learnable optimization problem for camera trajectories rather than a post-processing or fixed-transform rendering step.

### [Synthetic Motion Blur Simulation](20910-synthetic-motion-blur-simulation.md)
Synthetic Motion Blur Simulation generates blurry training images from sharp RGB-D sequences by stochastically applying a motion blur simulator with controlled size and intensity parameters. It serves as a data augmentation strategy to prevent hybrid neural rendering models from overfitting to sharp rendered images when trained against blurry real-world reference images. Unlike Motion Blur via Sub-frame Optimization, which optimizes sub-frame representations, this method applies explicit convolutional blur kernels to rendered patches during the training phase only.

### Ray-traced Volumetric Motion Blur
The default Volumetric Motion Blur method for Phoenix simulations [S3]. It uses per-object velocity data to shift geometry during ray tracing [S3]. It is controlled by the `vol_moblur_method` parameter set to 'Ray-traced' [S3].

### Camera motion blur modeling (3DGS)
Simulates exposure-time camera shake by rasterizing multiple sharp images at different temporal instants and averaging them [S4]. It trains 3D Gaussians to model clean representations at various moments light reaches the sensor [S4]. The number of intermediate moments $M$ controls temporal sampling density (e.g., $M=6$) [S4]. It assumes images at all instants are sharp without inherent blur; blur only arises from temporal averaging of sharp frames [S4].

### Grid-based Volumetric Motion Blur
A motion blur method for volumetric simulations that produces more visible motion blur streaks, especially with faster moving fluids, by using a pre-pass and requiring more memory than the default Ray-traced method [S3]. It is specified by setting `vol_moblur_method` to 'Grid-based' [S3]. It only affects Volumetric, Volumetric Geometry, and Volumetric Heat Haze Modes, not Mesh, Ocean Mesh, Cap Mesh, or Isosurface Modes [S3].

### Camera Motion Blur Simulation
Simulates motion blur by integrating sharp rendered images over the shutter time, weighted by the camera's photosensitive element efficiency [S5]. It uniformly samples $N$ timestamps within shutter time $\tau$, where the $i$-th keyframe is at $t = \frac{i-1}{N}\tau$ [S5]. The sampling weight $w_i$ satisfies $\sum w_i = 1$ and can be a learnable parameter [S5].

### Temporal Opacity Visualization
To visualize temporal opacity along a Gaussian trajectory, the alpha channel value of each trajectory segment is set based solely on the temporal opacity value, explicitly excluding the spatial opacity term $\sigma_{is}$ [S6]. The visualization is filtered to only display moving objects in the scene [S6].

### Motion Blur Attenuation & Primitive Culling
Computes expected attenuation for a given linear motion (direction and magnitude) based on the primitive's orientation and frequency decomposition [S1]. Defines ray visibility masks at load time using the computed attenuation and a manually selected threshold [S1]. Culls primitives, orientations, or frequency levels that fall below the threshold during rendering to reduce particle count [S1]. Achieves a 1.78x speedup over full asset rendering with minimal error, and a 23% reduction in particle count when culling two orientations at two frequency levels [S1]. Low peak frequencies in Gabor kernels reduce orientation selectivity, but the method still achieves practical speedups [S1].

## Operating characteristics
*   **Time Complexity:**
    *   Path Tracing: $O(N \cdot R)$, where $N$ is the number of temporal samples and $R$ is the number of rays [S2, unofficial]. Each sample requires a full path trace [S2, unofficial].
    *   Rasterization/Neural: $O(N \cdot V)$, where $V$ is the number of primitives/Gaussians [S4, S5]. Requires $N$ full rasterization passes [S4, S5].
    *   Gabor Culling: $O(P)$ for pre-computation, where $P$ is the number of primitives [S1]. Rendering time is reduced by the culling factor [S1].
*   **Memory Complexity:**
    *   Path Tracing: Low, if velocity data is stored per object [S2, unofficial].
    *   Rasterization/Neural: High, if intermediate frames are stored [S4, S5]. For 3DGS, training requires storing temporal representations [S4].
    *   Grid-based Volumetric: High, requires a pre-pass and additional memory for grid-based velocity fields [S3].
*   **Performance:**
    *   Gabor culling achieves a 1.78x speedup and 23% particle count reduction [S1].
    *   Grid-based volumetric blur is slower and more memory-intensive than ray-traced blur [S3].
*   **Strengths:**
    *   Path tracing provides physically accurate motion blur [S2, unofficial].
    *   Gabor culling offers significant performance gains with minimal quality loss [S1].
*   **Limitations:**
    *   Path tracing is noisy with few samples [S2, unofficial].
    *   Grid-based blur is limited to specific volume modes [S3].
    *   Camera motion blur in 3DGS assumes sharp intermediate frames [S4].

## Background
Motion blur is a fundamental effect in computer graphics, simulating the integration of light over time due to camera or object motion [S2, unofficial][S5]. In path tracing, it is naturally handled by sampling time [S2, unofficial]. In neural rendering, methods like 3D Gaussian Splatting have adapted motion blur by training on multiple temporal instances [S4, S5]. Gabor fields introduce a frequency-domain approach to optimize motion blur rendering by culling attenuated primitives [S1].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
[S2] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
[S3] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S4] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S5] Deblur-GS: 3D Gaussian Splatting from Camera Motion Blurred Images, https://doi.org/10.1145/3651301, fetched 2026-11-08
[S6] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
