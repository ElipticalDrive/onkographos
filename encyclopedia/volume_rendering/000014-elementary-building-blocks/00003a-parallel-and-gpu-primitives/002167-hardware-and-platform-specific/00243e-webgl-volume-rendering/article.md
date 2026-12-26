# WebGL Volume Rendering

Also called: Direct Volume Rendering in WebGL, Ray Casting in Fragment Shader

## Overview
WebGL Volume Rendering implements direct volume rendering (DVR) by executing ray casting within the fragment shader of a WebGL context [S1, unofficial]. It solves the problem of interactive 3D visualization of scalar volumetric data in web browsers without requiring native plugins or server-side rendering [S1, unofficial]. It is distinguished from desktop GPU implementations (e.g., [CUDA Volume Ray Casting](2048-cuda-volume-ray-casting.md)) by its reliance on the WebGL API and browser security constraints, such as cross-origin isolation requirements for shared memory access [S1, unofficial].

## How it works
The method renders a 3D scalar volume by casting rays from a virtual camera through the volume data, accumulating color and opacity based on a transfer function [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `volumeDataUint8`: A `Uint8Array` containing the scalar volume data, with one 8-bit value per voxel [S1, unofficial].
*   `volumeSize`: An array `[x, y, z]` specifying the number of voxels in each dimension [S1, unofficial].
*   `voxelSize`: An array `[x, y, z]` specifying the physical dimensions of each voxel in consistent units (e.g., microns) [S1, unofficial].
*   `transferFunctionTex`: A Three.js `DataTexture` with width 256, height 1, and format `THREE.RGBAFormat` [S1, unofficial]. The data is a `Uint8Array` of size $256 \times 4$, mapping each 8-bit input value to a 4-byte RGBA color [S1, unofficial].
*   `surfaceMesh` (optional): A Three.js `Mesh` to be rendered within the volume [S1, unofficial].

**Outputs:**
*   A 2D image rendered to the WebGL canvas [S1, unofficial].

### Data Structures
*   **Volume Data:** Stored in a `Uint8Array` in JavaScript and passed to the rendering component [S1, unofficial].
*   **Transfer Function:** Stored as a 1D `DataTexture` (width 256, height 1) [S1, unofficial].

### Parameters
*   `alphaScale` (default: 1): Scales the opacity ($\alpha$) at each sample during ray casting. A lower value decreases opacity [S1, unofficial].
*   `dtScale` (default: 1): Scales the step size during ray casting. A higher value increases step size, decreasing sample count and increasing performance at the cost of quality [S1, unofficial].
*   `finalGamma` (default: 4.5): Applied to the accumulated color after transfer function application. Formula: $c^{(1.0 / \text{finalGamma})}$, where $c$ is the normalized color component [S1, unofficial]. Increases visibility of faint details [S1, unofficial].
*   `useLighting` (default: true): Enables lighting using gradients in the volume as surface normals. If false, rendering resembles maximum intensity projection [S1, unofficial].
*   `useVolumeMirrorX` (default: false): Mirrors the volume data along the x-axis [S1, unofficial].
*   `interactionSpeedup` (default: 1): Reduces rendering resolution during interactive camera manipulation to increase interactivity [S1, unofficial].
*   `cameraPosition` (default: `[0, 0, -2]`): Initial camera position relative to the volume box (centered at origin, longest dimension -0.5 to 0.5) [S1, unofficial].
*   `cameraTarget` (default: `[0, 0, 0]`): Initial point the camera is looking at [S1, unofficial].
*   `cameraUp` (default: `[0, -1, 0]`): Initial 'up' direction for the camera [S1, unofficial].
*   `cameraFovDegrees` (default: 45.0): Vertical field of view in degrees [S1, unofficial].
*   `orbitZoomSpeed` (default: 0.15): Speed of camera zoom on mouse-wheel event [S1, unofficial].
*   `useSurface` (default: false): Controls visibility of the surface mesh [S1, unofficial].
*   `surfaceColor` (default: `'#00ff00'`): Color of the opaque surface mesh. No alpha allowed [S1, unofficial].
*   `heightCorrection` (default: true): Applies correction when resizing DOM item height to be smaller than current height [S1, unofficial].

### Algorithm
The ray casting process in the fragment shader follows these steps:

1.  **Ray Initialization**: For each pixel, compute the ray origin and direction based on the camera parameters (`cameraPosition`, `cameraTarget`, `cameraUp`, `cameraFovDegrees`) and the viewport [S1, unofficial].
2.  **AABB Intersection**: Compute the entry ($t_{min}$) and exit ($t_{max}$) distances where the ray intersects the volume bounding box (centered at origin, extents -0.5 to 0.5) [S1, unofficial].
3.  **Step Size Calculation**: The step size $\Delta t$ is scaled by `dtScale` [S1, unofficial].
4.  **Ray Marching Loop**:
    a.  Iterate along the ray from $t_{min}$ to $t_{max}$.
    b.  Compute the current sample position in world space.
    c.  **Mirroring**: If `useVolumeMirrorX` is true, the volume data is mirrored along the x-axis [S1, unofficial].
    d.  **Volume Sampling**: Sample the scalar value $v$ at the current position.
    e.  **Transfer Function Lookup**: Use $v$ to index into the `transferFunctionTex` to retrieve the color $C$ and opacity $\alpha$ [S1, unofficial].
    f.  **Opacity Scaling**: Apply `alphaScale` to the retrieved opacity: $\alpha_{sample} = \alpha \times \text{alphaScale}$ [S1, unofficial].
    g.  **Lighting (Optional)**: If `useLighting` is true, lighting is enabled using gradients in the volume as surface normals; otherwise rendering resembles maximum intensity projection [S1, unofficial].
    h.  **Compositing**: Use front-to-back alpha blending to accumulate the color and opacity:
        $$ C_{out} = C_{in} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{in}) $$
        $$ \alpha_{out} = \alpha_{in} + \alpha_{sample} \cdot (1 - \alpha_{in}) $$
        where $C_{in}$ and $\alpha_{in}$ are the accumulated color and opacity from previous samples [G].
    i.  Advance the ray parameter $t$ by $\Delta t$ [S1, unofficial].
    j.  Terminate early if $\alpha_{out} \ge 1.0$ [S1, unofficial].
5.  **Final Gamma Correction**: Apply gamma correction to the final accumulated color components $c$:
    $$ c_{final} = c^{(1.0 / \text{finalGamma})} $$
    [S1, unofficial].
6.  **Surface Rendering**: If `useSurface` is true and a `surfaceMesh` is provided, render the mesh with `surfaceColor` (fully opaque) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_fragment(ray_origin, ray_direction, volume_tex, tf_tex, volume_size, voxel_size, dt_scale, alpha_scale, final_gamma, use_lighting, use_volume_mirror_x):
    # 1. Ray-AABB intersection for volume bounds [-0.5, 0.5]
    bounds_min = vec3(-0.5)
    bounds_max = vec3(0.5)
    inv_dir = vec3(1.0) / ray_direction
    t1 = (bounds_min - ray_origin) * inv_dir
    t2 = (bounds_max - ray_origin) * inv_dir
    t_min = max(min(t1.x, t2.x), min(t1.y, t2.y), min(t1.z, t2.z))
    t_max = min(max(t1.x, t2.x), max(t1.y, t2.y), max(t1.z, t2.z))
    if t_max < 0.0 or t_min > t_max:
        return vec3(0.0)  # Ray misses volume

    # 2. Step size calculation
    dt = dt_scale * min(voxel_size.x, voxel_size.y, voxel_size.z)  # Base step size derivation not specified in sources [G]

    # 3. Initialize accumulators
    acc_color = vec3(0.0)
    acc_opacity = 0.0
    t = max(t_min, 0.0)

    # 4. Ray marching loop
    while t < t_max:
        pos = ray_origin + t * ray_direction

        # Mirroring
        if use_volume_mirror_x:
            pos.x = -pos.x

        # Normalize position to [0, 1] for texture lookup
        uv = pos * vec3(0.5) + vec3(0.5)
        uv = clamp(uv, vec3(0.0), vec3(1.0))

        # Sample volume data
        v = sample_volume(volume_tex, uv)  # Returns 0-255

        # Transfer function lookup
        tf_color = sample_tf(tf_tex, v / 255.0)

        # Opacity scaling
        alpha = tf_color.a * alpha_scale
        alpha = clamp(alpha, 0.0, 1.0)

        # Lighting (optional)
        color = tf_color.rgb
        if use_lighting:
            # Compute gradient via central finite differences
            eps = vec3(1.0 / volume_size)
            g = vec3(
                sample_volume(volume_tex, uv + vec3(eps.x, 0.0, 0.0)) - sample_volume(volume_tex, uv - vec3(eps.x, 0.0, 0.0)),
                sample_volume(volume_tex, uv + vec3(0.0, eps.y, 0.0)) - sample_volume(volume_tex, uv - vec3(0.0, eps.y, 0.0)),
                sample_volume(volume_tex, uv + vec3(0.0, 0.0, eps.z)) - sample_volume(volume_tex, uv - vec3(0.0, 0.0, eps.z))
            )
            normal = normalize(g)
            light_dir = normalize(vec3(0.0, 0.0, 1.0))
            diffuse = max(0.0, dot(normal, light_dir))
            color *= 0.5 + 0.5 * diffuse  # Simple diffuse lighting model [G]

        # Front-to-back compositing
        contribution = color * alpha * (1.0 - acc_opacity)
        acc_color += contribution
        acc_opacity += alpha * (1.0 - acc_opacity)

        # Early exit if fully opaque
        if acc_opacity >= 1.0:
            break

        t += dt

    # 5. Final gamma correction
    final_color = pow(acc_color, vec3(1.0 / final_gamma))
    return final_color

def sample_volume(tex, uv):
    # Standard 3D texture sampling returning normalized value [0, 1]
    val = texture_lookup(tex, uv)
    return int(val * 255.0)

def sample_tf(tex, v_norm):
    # Standard 1D texture sampling returning RGBA color
    return texture_lookup(tex, v_norm)
```

### Edge Cases and Pitfalls
*   **SharedArrayBuffer Error**: Opening H5J files may produce a "SharedArrayBuffer is not defined" error if the application does not have cross-origin isolation set up properly [S1, unofficial].
*   **Performance**: High `interactionSpeedup` values reduce resolution during camera manipulation, which may cause visual artifacts but improves interactivity [S1, unofficial].
*   **Surface Color**: The `surfaceColor` must be fully opaque; alpha is not supported for the surface mesh [S1, unofficial].
*   **Ray Bounds**: Rays originating outside the volume must be correctly clipped to the AABB entry/exit points to avoid sampling uninitialized memory or infinite loops [G].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of samples per ray and the number of pixels. The number of samples depends on the step size (`dtScale`) and ray length through the volume [S1, unofficial].
*   **Memory Complexity**: Proportional to the volume size ($x \times y \times z$) for the volume data and constant for the transfer function (256 entries) [S1, unofficial].
*   **Performance**: Interactive frame rates depend on hardware capabilities, volume resolution, and `interactionSpeedup` settings [S1, unofficial].
*   **Strengths**: Runs in standard web browsers without plugins; supports interactive camera controls and UI [S1, unofficial].
*   **Limitations**: Limited by WebGL texture size limits and browser security policies (e.g., cross-origin isolation) [S1, unofficial].

## Background
The method is implemented in the `@janelia/web-vol-viewer` NPM module by JaneliaSciComp [S1, unofficial]. It provides reusable React components (`H5j3dViewerWithBasicUI` and `Vol3dViewer`) for integrating WebGL volume rendering into web applications [S1, unofficial]. The viewer supports keyboard shortcuts (spacebar for surface toggle, 'l' for lighting, 'm' for mirroring) and mouse controls for camera interaction [S1, unofficial].

## Sources
[S1] JaneliaSciComp/web-vol-viewer, https://github.com/JaneliaSciComp/web-vol-viewer, fetched 2026-10-26 (unofficial)
