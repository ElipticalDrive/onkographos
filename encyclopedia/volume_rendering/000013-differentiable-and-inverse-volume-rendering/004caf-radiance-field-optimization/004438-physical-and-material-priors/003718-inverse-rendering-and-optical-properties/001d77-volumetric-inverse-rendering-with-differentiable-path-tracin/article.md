# Volumetric Inverse Rendering with Differentiable Path Tracing

Also called: Differentiable Volumetric Inverse Rendering, Differentiable Volumetric Path Tracing Optimization, Mitsuba 3 Volumetric Inverse Rendering, Mitsuba 3 Volumetric Inverse Rendering Tutorial, Volumetric Inverse Rendering with Differentiable Path Replay Backpropagation, Volumetric Path Tracing with Adjoint Differentiation

## Overview
This method optimizes a 3D volume density (extinction/scattering coefficient $\sigma_t$) stored on a regular grid to match a set of synthetic reference images [S2, S3, unofficial]. It accounts for direct and indirect illumination by using path replay backpropagation to compute derivatives of delta tracking and volumetric multiple scattering [S2, S3, unofficial]. It sets itself apart from standard free-flight sampling methods (like [Inverse Rendering with Differential Trackers](15034-inverse-rendering-with-differential-trackers.md)) by relying on the differentiable path tracer's native adjoint differentiation rather than differential ratio tracking, and from [Inverse Rendering with Exponential Phase Function](18392-inverse-rendering-with-exponential-phase-function.md) by using standard phase functions with grid-based density optimization [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of reference images $I_{\text{target}}$ captured from multiple viewpoints; an initial scene description containing a volume primitive (e.g., a cube with a heterogeneous interior) and an emitter [G].
*   **Outputs:** An optimized volume grid representing the extinction coefficient $\sigma_t$ [S2, S3, unofficial].

**Data Structures:**
*   **Volume Grid:** A 4D tensor of shape $(v_{\text{res}}, v_{\text{res}}, v_{\text{res}}, 1)$ storing $\sigma_t$ values. In Mitsuba 3, this is managed via `mi.VolumeGrid` backed by `dr.TensorXf` [S2, unofficial].
*   **Scene Parameters:** Traversed via `mi.traverse(scene)`, identifying the key `'object.interior_medium.sigma_t.data'` for the optimizer [S2, S3, unofficial].

**Parameters:**
*   `sensor_count`: Number of sensors. Typical: 5 (half-circle). Complex scenes: 50-100 [S2, S3, unofficial].
*   `v_res`: Initial volume resolution. Typical: 16 [S2, S3, unofficial].
*   `initial_sigma_t`: Initial grid value. Typical: 0.002 (low constant) [S2, S3, unofficial].
*   `scale`: Scaling factor for extinction. Typical: 40.0. Actual range: $[10^{-6} \times \text{scale}, \text{scale}]$ [S2, S3, unofficial].
*   `ref_spp`: Samples per pixel for reference images. Typical: 512 [S2, S3, unofficial].
*   `learning_rate`: Adam optimizer LR. Typical: 0.02 [S2, S3, unofficial].
*   `iteration_count`: Iterations per resolution stage. Typical: 20 [S2, S3, unofficial].
*   `upsampled_spp`: Samples per pixel after upsampling. Typical: $8 \times \text{ref\_spp}$ (4096) [S2, unofficial].

**Algorithm Steps:**

1.  **Sensor Setup:** Create $N$ sensors on a half-circle. For each sensor $i \in [0, N-1]$:
    *   Calculate angle: $\theta_i = \frac{180.0}{N} i - 90.0$ [S2, S3, unofficial].
    *   Create rotation transform $R = \text{rotate}([0, 1, 0], \theta_i)$ [S2, S3, unofficial].
    *   Create look-at transform $L = \text{look\_at}(\text{target}=[0,0,0], \text{origin}=[0,0,4], \text{up}=[0,1,0])$ [S2, S3, unofficial].
    *   Combine: $T_i = R \times L$ [S2, S3, unofficial].
    *   Load sensor: type `'perspective'`, fov 45, film 64x64 HDR with tent filter, `to_world` = $T_i$ [S2, S3, unofficial].

2.  **Reference Rendering:** Render the reference scene (containing the ground-truth volume) using the `prbvolpath` integrator for each sensor $i$ with `ref_spp` samples. Store results in $I_{\text{target}}[i]$ [S2, S3, unofficial].

3.  **Optimization Scene Initialization:**
    *   Create a scene with a cube object having a `'null'` BSDF (invisible surface) [S2, S3, unofficial].
    *   Interior: `'heterogeneous'` volume [S2, S3, unofficial].
    *   $\sigma_t$: `'gridvolume'` initialized with `dr.full(mi.TensorXf, 0.002, (v_res, v_res, v_res, 1))` [S2, S3, unofficial].
    *   Scale: 40.0 [S2, S3, unofficial].

4.  **Optimizer Setup:**
    *   Traverse scene: `params = mi.traverse(scene)` [S2, S3, unofficial].
    *   Identify key: `key = 'object.interior_medium.sigma_t.data'` [S2, S3, unofficial].
    *   Initialize Adam optimizer with `lr=0.02` [S2, S3, unofficial].
    *   Assign parameter: `opt[key] = params[key]` [S2, S3, unofficial].
    *   Update scene: `params.update(opt)` [S2, S3, unofficial].

5.  **Multi-Resolution Optimization Loop:**
    *   For each resolution stage (starting low, e.g., 16, then upsampling to 64):
        *   For `it` from 0 to `iteration_count - 1`:
            *   `total_loss = 0.0`
            *   For each `sensor_idx` from 0 to `sensor_count - 1`:
                *   Render scene: `img = mi.render(scene, params, sensor=sensors[sensor_idx], spp=spp, seed=it)`. Note: `spp` increases after upsampling (e.g., 8x) [S2, S3, unofficial].
                *   Compute Loss: `loss = dr.mean(dr.square(img - ref_images[sensor_idx]))` [S2, S3, unofficial].
                *   Backpropagate: `dr.backward(loss)` [S2, S3, unofficial].
                *   Gradient Step: `opt.step()` [S2, S3, unofficial].
                *   **Clamp Density:** `opt[key] = dr.clip(opt[key], 1e-6, 1.0)`. This prevents invalid negative or excessively high values given the `scale` parameter [S2, S3, unofficial].
                *   Update Params: `params.update(opt)` [S2, S3, unofficial].
                *   Accumulate Loss: `total_loss += loss` [S2, S3, unofficial].

6.  **Volume Upsampling (Between Stages):**
    *   Increase grid resolution (e.g., from 16 to 64) [S2, S3, unofficial].
    *   Use `dr.resample(opt[key], shape=(64, 64, 64, 1), filter='linear')` [S3, unofficial].
    *   **Pitfall:** Do not use cubic filters as they can overshoot and produce negative density values [S3, unofficial].
    *   Update params: `params.update(opt)`. The optimizer automatically resets internal state (momentum) upon size change [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import drjit as dr
import mitsuba as mi

mi.set_variant('cuda_ad_rgb')

def setup_sensors(sensor_count):
    sensors = []
    for i in range(sensor_count):
        angle = 180.0 / sensor_count * i - 90.0
        sensor_rotation = mi.ScalarTransform4f().rotate([0, 1, 0], angle)
        sensor_to_world = mi.ScalarTransform4f().look_at(target=[0, 0, 0], origin=[0, 0, 4], up=[0, 1, 0])
        to_world = sensor_rotation @ sensor_to_world
        sensors.append(mi.load_dict({
            'type': 'perspective',
            'fov': 45,
            'to_world': to_world,
            'film': {
                'type': 'hdrfilm',
                'width': 64, 'height': 64,
                'filter': {'type': 'tent'}
            }
        }))
    return sensors

def render_reference_images(scene_ref, sensors, ref_spp):
    ref_images = []
    for sensor in sensors:
        img = mi.render(scene_ref, sensor=sensor, spp=ref_spp)
        ref_images.append(img)
    return ref_images

def setup_optimization_scene(v_res):
    grid = mi.VolumeGrid(dr.full(mi.TensorXf, 0.002, (v_res, v_res, v_res, 1)))
    scene_dict = {
        'type': 'scene',
        'integrator': {'type': 'prbvolpath'},
        'object': {
            'type': 'cube',
            'bsdf': {'type': 'null'},
            'interior': {
                'type': 'heterogeneous',
                'sigma_t': {
                    'type': 'gridvolume',
                    'grid': grid,
                    'to_world': mi.ScalarTransform4f().translate(-1).scale(2.0)
                },
                'scale': 40.0
            }
        },
        'emitter': {'type': 'constant'}
    }
    return mi.load_dict(scene_dict)

def optimize_volume(scene, sensors, ref_images, iteration_count, spp):
    params = mi.traverse(scene)
    key = 'object.interior_medium.sigma_t.data'
    
    opt = mi.ad.Adam(lr=0.02)
    opt[key] = params[key]
    params.update(opt)
    
    for it in range(iteration_count):
        total_loss = 0.0
        for sensor_idx, sensor in enumerate(sensors):
            img = mi.render(scene, params, sensor=sensor, spp=spp, seed=it)
            loss = dr.mean(dr.square(img - ref_images[sensor_idx]))
            dr.backward(loss)
            opt.step()
            
            opt[key] = dr.clip(opt[key], 1e-6, 1.0)
            params.update(opt)
            
            total_loss += loss
        print(f"Iteration {it}, Loss: {total_loss}")

def upsample_volume(opt, key, new_res):
    opt[key] = dr.resample(opt[key], shape=(new_res, new_res, new_res, 1), filter='linear')

sensors = setup_sensors(5)
scene_ref = setup_optimization_scene(16)
ref_images = render_reference_images(scene_ref, sensors, 512)

scene_opt = setup_optimization_scene(16)
optimize_volume(scene_opt, sensors, ref_images, 20, 8)

upsample_volume(scene_opt.traverse(), 'object.interior_medium.sigma_t.data', 64)
```

## Subtopics

### [Inverse Rendering with Differential Trackers](15034-inverse-rendering-with-differential-trackers.md)
Uses differential ratio tracking with a majorant to avoid separate medium control density hyperparameters. Choose when computational cost of delta tracking derivatives is prohibitive or when avoiding medium control parameters is critical.

### [Inverse Rendering for Tomographic Volumetric Additive Manufacturing (TVAM)](24251-inverse-rendering-for-tomographic-volumetric-additive-manufa.md)
Optimizes illumination patterns for 3D printing by treating the output as a volume. Choose when the goal is to recover exposure patterns rather than scene geometry/density, and when avoiding deconvolution initialization is required.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of optimization iterations, sensors, and samples per pixel (SPP) [G]. Each iteration requires a full forward and backward pass through the path tracer for each sensor [G].
*   **Memory Complexity:** Dominated by the volume grid storage ($O(v_{\text{res}}^3)$) and the storage of reference images ($O(N \cdot w \cdot h)$) [G]. The differentiable path tracer requires storing intermediate path states for backpropagation [G].
*   **Measured Performance:** In Mitsuba 3 tutorials, 16x16x16 resolution with 5 sensors and 20 iterations converges quickly [S2, S3, unofficial]. Upsampling to 64x64x64 improves detail but requires more iterations and higher SPP (e.g., 4096) for low noise [S2, S3, unofficial].
*   **Strengths:** Handles multiple scattering and complex illumination naturally via path replay. Multi-resolution approach improves convexity and recovery of global shape before details [S2, S3, unofficial].
*   **Limitations:** Requires multiple viewpoints to constrain the volume. Low initial resolution is necessary to start, requiring upsampling. Noise in gradients can hinder convergence if SPP is too low [S2, S3, unofficial].
*   **When to Use:** When physical volume properties (density, scattering) need to be recovered from images, and the scene involves participating media [G].
*   **When Not to Use:** For single-view reconstruction (ill-posed), or when real-time performance is required (path tracing is slow) [G].

## Background
This method is implemented in Mitsuba 3 using the `prbvolpath` integrator, `heterogeneous` volume plugin, and `gridvolume` plugin [S2, S3, unofficial]. It builds on the principles of differentiable rendering and inverse volume rendering, specifically leveraging path replay backpropagation for unbiased gradient estimation through volumetric scattering events [S2, S3, unofficial]. The multi-resolution strategy and density clamping are practical heuristics developed to stabilize the optimization of non-convex volume density landscapes [S2, S3, unofficial].

## Sources
[S1] facebookresearch/volumetric_primitives, https://github.com/facebookresearch/volumetric_primitives, fetched 2026-10-26 (unofficial)
[S2] Volumetric inverse rendering - Mitsuba 3, https://mitsuba.readthedocs.io/en/stable/src/inverse_rendering/volume_optimization.html, fetched 2026-10-29 (unofficial)
[S3] Volumetric inverse rendering, https://mitsuba.readthedocs.io/en/latest/src/inverse_rendering/volume_optimization.html, fetched 2026-10-29 (unofficial)
