# Motion Blur

Also called: Shutter integration, Temporal integration, Exposure-time blur

## Overview
Motion blur simulates the effect of a camera shutter remaining open for a finite time interval $[t_0, t_1]$, during which the scene or camera moves, causing light from different spatial positions to integrate onto the same sensor pixel [S2, unofficial]. In path tracing, this is achieved by sampling a random time $t$ within the shutter interval for each ray and evaluating object transforms at that specific time, resulting in natural motion blur without post-processing [S2, unofficial]. It distinguishes itself from static rendering by treating time as a continuous integration variable rather than a discrete snapshot, requiring either per-object velocity data or interpolated transforms to resolve positions at arbitrary timestamps [S2, unofficial].

## How it works
The core mechanism involves integrating the radiance over the shutter duration [S2, unofficial]. The specific implementation details vary depending on the rendering paradigm (standard path tracing, neural rendering, or volumetric simulation) [S3, S4, S5].

### Inputs and Outputs
*   **Inputs:** Shutter interval $[t_0, t_1]$, scene geometry/radiance field, camera pose, object transforms or velocity fields, and sampling strategy (uniform, learnable weights, or stochastic) [S2, unofficial][S3, S4, S5].
*   **Outputs:** A single blurred image or volume representation [S5].

### Data Structures
*   **Transforms:** Per-object or per-primitive transformation matrices (or Gaussian parameters) that can be interpolated or evaluated at time $t$ [S2, unofficial][S4].
*   **Velocity Fields:** In volumetric simulations, velocity channels (e.g., Phoenix's Velocity channel) are required to compute displacement [S3].
*   **Gabor Kernels (Optional):** For frequency-based culling, primitives are grouped into bins containing orientations and frequencies [S1].

### Steps
1.  **Define Shutter Interval:** Establish the start time $t_0$ and end time $t_1$ [S2, unofficial].
2.  **Sample Time:**
    *   *Standard Path Tracing:* Sample a random time $t$ uniformly from $[t_0, t_1]$ for each ray sample [S2, unofficial].
    *   *Neural/Discrete Integration:* Uniformly sample $N$ timestamps $t_i$ within the shutter time $\tau = t_1 - t_0$. The $i$-th keyframe is at $t_i = \frac{i-1}{N}\tau$ [S5].
3.  **Evaluate Transforms:**
    *   Evaluate object transforms at the sampled time $t$ [S2, unofficial].
    *   If using velocity data, shift vertices or particles by $\vec{v} \cdot (t - t_{ref})$ [S3].
    *   In 3D Gaussian Splatting, train Gaussians to model clean representations at various moments, then rasterize $M$ clean images from $M$ different moments [S4].
4.  **Render Intermediate Frames:** Render sharp images $I(t)$ for each sampled time $t$ or keyframe $t_i$ [S5].
5.  **Integrate/Average:**
    *   *Stochastic:* The final pixel value is the result of the ray traced at time $t$ [S2, unofficial].
    *   *Deterministic/Average:* Compute the weighted sum of intermediate images:
        $$ \hat{B} = \sum_{i=0}^{N-1} w_i I_i $$
        where $w_i$ are sampling weights satisfying $\sum w_i = 1$. For uniform sampling, $w_i = 1/N$. In some methods, $w$ is a learnable parameter jointly optimized with other parameters [S5].
6.  **Attenuation and Culling (Optional Optimization):**
    *   For Gabor-based volume rendering, compute expected attenuation for linear motion (direction $\vec{d}$, magnitude $m$) based on the primitive's orientation and frequency $\vec{\omega}$ [S1].
    *   Calculate attenuation in the frequency domain:
        $$ \text{attenuation} = \left| \text{sinc}(m |\vec{\omega} \cdot \vec{d}|) \right| $$
        [S1].
    *   Cull primitives, orientations, or frequency levels if the attenuation falls below a manually selected threshold, reducing particle count [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def lerp(a, b, t):
    return a + t * (b - a)

def dot(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def sinc(x):
    if x == 0:
        return 1.0
    return math.sin(x) / x

def render_motion_blur(stutter_start, shutter_end, num_samples, scene, camera):
    """
    Renders a scene with motion blur by sampling random times within the shutter interval [S2, unofficial].
    """
    width, height = camera.resolution
    image = [0.0] * (width * height)

    for y in range(height):
        for x in range(width):
            # 1. Sample a random time within the shutter interval [S2, unofficial]
            t = lerp(shutter_start, shutter_end, random.random())

            # 2. Evaluate object transforms at time t [S2, unofficial]
            scene_state = scene.evaluate_at_time(t)

            # 3. Trace ray with the evaluated scene state [S2, unofficial]
            ray = camera.generate_ray(x, y)
            radiance = scene_state.trace_ray(ray)

            # 4. Accumulate result
            image[y * width + x] += radiance

    # 5. Average if multiple samples per pixel were taken
    return [val / num_samples for val in image]

def render_motion_blur_discrete(shutter_time, num_frames, scene, camera, weights=None):
    """
    Renders motion blur by averaging N sharp frames (e.g., for Neural Rendering or 3DGS) [S5].
    """
    if weights is None:
        weights = [1.0 / num_frames] * num_frames

    width, height = camera.resolution
    blurred_image = [0.0] * (width * height)

    for i in range(num_frames):
        # 1. Calculate timestamp for the i-th keyframe [S5]
        t = (i / num_frames) * shutter_time

        # 2. Evaluate scene at time t
        # For 3DGS, this involves rasterizing clean images at different moments [S4]
        scene_state = scene.evaluate_at_time(t)

        # 3. Render sharp image
        sharp_image = scene_state.render(camera)

        # 4. Accumulate weighted image
        for k in range(len(blurred_image)):
            blurred_image[k] += weights[i] * sharp_image[k]

    return blurred_image

def compute_gabor_attenuation(motion_magnitude, motion_direction, primitive_frequency, primitive_orientation):
    """
    Computes motion blur attenuation for Gabor primitives to enable culling [S1].
    """
    # Dot product of frequency vector and motion direction
    dot_product = dot(primitive_frequency, motion_direction)

    # Attenuation formula [S1]
    argument = motion_magnitude * abs(dot_product)

    # Implementation of sinc function
    return abs(sinc(argument))
```

### Parameters
*   **Shutter Interval $[t_0, t_1]$:** Defines the exposure time [S2, unofficial].
*   **Motion Magnitude $m$:** The distance an object moves during the shutter time [S1].
*   **Multiplier `mbmult`:** In Phoenix simulations, specifies a multiplier affecting the strength of motion blur; can be negative [S3].
*   **Number of Frames $M$ or $N$:** Controls temporal sampling density. Example: $M=6$ for 3D Gaussian Splatting [S4].
*   **Cutoff Threshold:** Manually selected value to determine which primitives are culled based on computed attenuation [S1].

### Edge Cases and Pitfalls
*   **Precision and Boundaries:** When $\vec{\omega}$ and $\vec{d}$ are parallel, $|\vec{\omega} \cdot \vec{d}|$ approaches $\|\vec{\omega}\|$, causing destructive interference (attenuation) especially for small primitives. When perpendicular, primitives are not attenuated [S1].
*   **Self-Intersection:** In mesh motion blur, shifting vertices by velocity can cause penetration of opposite geometry sides. An expensive self-intersection analysis may be required to prevent artifacts [S3].
*   **Assumption of Sharpness:** In 3D Gaussian Splatting camera motion blur modeling, the method assumes images at all instants are sharp without inherent blur; blur arises solely from temporal averaging of sharp frames [S4].
*   **Low Frequency Selectivity:** Low peak frequencies in Gabor kernels reduce orientation selectivity, though the method still achieves practical speedups [S1].
*   **Method Limitations:** Grid-based volumetric motion blur only affects Volumetric, Volumetric Geometry, and Volumetric Heat Haze Modes; it does not apply to Mesh, Ocean Mesh, Cap Mesh, or Isosurface Modes [S3].

## Subtopics

### [Motion Blur via Sub-frame Optimization](11034-motion-blur-via-sub-frame-optimization.md)
This method models motion blur in radiance fields by approximating the continuous integral of ray accumulation over the shutter open time as a finite sum of $N$ intermediate sub-frames, jointly optimizing sub-frame camera poses with the radiance field. It sets itself apart from synthetic motion blur simulation by treating motion blur as a learnable optimization problem for camera trajectories rather than a post-processing or fixed-transform rendering step.

### [Synthetic Motion Blur Simulation](20910-synthetic-motion-blur-simulation.md)
Synthetic Motion Blur Simulation generates blurry training images from sharp RGB-D sequences by stochastically applying a motion blur simulator with controlled size and intensity parameters. It serves as a data augmentation strategy to prevent hybrid neural rendering models from overfitting to sharp rendered images when trained against blurry real-world reference images. Unlike Motion Blur via Sub-frame Optimization, which optimizes sub-frame representations, this method applies explicit convolutional blur kernels to rendered patches during the training phase only.

### Ray-traced Volumetric Motion Blur
The default Volumetric Motion Blur method for Phoenix simulations [S3]. It uses velocity channel export to shift geometry during rendering [S3]. It is controlled by the `mbmult` parameter, which specifies a multiplier affecting the strength of the motion blur and can be a negative number [S3].

### Camera motion blur modeling (3DGS)
Simulates exposure-time camera shake by rasterizing multiple sharp images at different temporal instants and averaging them [S4]. It trains 3D Gaussians to model clean representations at various moments light reaches the sensor, rasterizes $M$ clean images from $M$ different moments, and averages them to simulate camera movement during training [S4]. The parameter $M$ (e.g., $M=6$) controls temporal sampling density [S4]. A pitfall is that it assumes images at all instants are sharp without inherent blur; blur only arises from temporal averaging of sharp frames [S4].

### Grid-based Volumetric Motion Blur
A motion blur method for volumetric simulations that produces more visible motion blur streaks, especially with faster moving fluids, by using a pre-pass and requiring more memory than the default Ray-traced method [S3]. It is selected via the `vol_moblur_method` parameter [S3]. A pitfall is that it only affects Volumetric, Volumetric Geometry, and Volumetric Heat Haze Modes, and does not apply to Mesh, Ocean Mesh, Cap Mesh, or Isosurface Modes [S3].

### Camera Motion Blur Simulation
Simulates motion blur by integrating sharp rendered images over the shutter time, weighted by the camera's photosensitive element efficiency [S5]. It uniformly samples $N$ timestamps within shutter time $\tau$, where the $i$-th keyframe is at $t = \frac{i-1}{N}\tau$ [S5]. The sampling weight $w_i$ satisfies $\sum w_i = 1$ [S5]. For uniform sampling, $w_i = 1/N$. In this method, $w$ is a learnable parameter [S5].

### Temporal Opacity Visualization
A visualization technique where the alpha channel value of each trajectory segment is set based solely on the temporal opacity value, explicitly excluding the spatial opacity term $\sigma_{is}$ [S6]. This filters the visualization to only display moving objects in the scene [S6].

### Motion Blur Attenuation & Primitive Culling
A technique for Gabor-based rendering that computes expected attenuation for a given linear motion (direction and magnitude) based on the primitive's orientation and frequency decomposition [S1]. It defines ray visibility masks at load time using the computed attenuation and a manually selected threshold, culling primitives, orientations, or frequency levels that fall below the threshold to reduce particle count [S1]. A pitfall is that low peak frequencies in Gabor kernels reduce orientation selectivity, but the method still achieves practical speedups (1.78x speedup, 23% reduction in particle count) [S1].

## Operating characteristics
*   **Time Complexity:** Standard path tracing adds a constant factor per pixel for the additional transform evaluation and ray trace at a random time [S2, unofficial]. Discrete integration methods scale linearly with the number of intermediate frames $N$ or $M$ [S5].
*   **Memory Complexity:** Grid-based volumetric motion blur requires more memory than the ray-traced method due to pre-passes [S3]. Gabor-based culling reduces memory usage by lowering the particle count (e.g., 23% reduction) [S1].
*   **Performance:** Gabor-based culling achieves a 1.78x speedup over full asset rendering with minimal error [S1].
*   **Strengths:** Natural appearance in path tracing [S2, unofficial]; learnable optimization for neural rendering [S4, S5]; significant performance gains via culling in frequency-domain methods [S1].
*   **Limitations:** Requires velocity data or interpolated transforms [S2, unofficial][S3]; grid-based methods are memory-intensive [S3]; self-intersection artifacts in mesh motion blur [S3]; assumes sharp intermediate frames in some neural methods [S4].
*   **When to use:** When simulating realistic camera exposure effects or moving objects [S2, unofficial][S4, S5]. Use discrete integration for neural rendering training [S5]; use stochastic sampling for standard path tracing [S2, unofficial]; use culling for high-density particle systems [S1].

## Background
Motion blur is a fundamental phenomenon in photography and computer graphics, arising from the integration of light over a non-zero exposure time [S2, unofficial]. In path tracing, it is naturally handled by sampling time as a random variable [S2, unofficial]. Recent developments include frequency-based attenuation models for Gabor fields [S1], learnable camera motion blur for 3D Gaussian Splatting [S4, S5], and optimized volumetric motion blur techniques in simulation software like Phoenix [S3].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
[S2] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
[S3] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S4] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S5] Deblur-GS: 3D Gaussian Splatting from Camera Motion Blurred Images, https://doi.org/10.1145/3651301, fetched 2026-11-08
[S6] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
