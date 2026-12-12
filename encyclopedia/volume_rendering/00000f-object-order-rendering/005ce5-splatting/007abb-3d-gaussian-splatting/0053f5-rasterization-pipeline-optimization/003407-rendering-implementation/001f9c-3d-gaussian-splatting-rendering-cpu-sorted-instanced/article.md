# 3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)

Also called: 3DGS Weekend Renderer, Gaussian Splatting Instanced Draw, RViz Splat Cloud, SplatCloud Instanced Rendering

## Overview
A display-only rendering technique for trained 3D Gaussian Splatting (3DGS) scenes that projects 3D Gaussian distributions into 2D screen-space quads, sorts them by camera-space depth on the CPU, and renders them using hardware-instanced drawing with standard alpha blending [S1, S2, S3, S5, S6, unofficial]. It solves the problem of visualizing large-scale, photorealistic 3D scenes reconstructed via Gaussian Splatting on client-side hardware (mobile, web, desktop) without requiring neural network inference or server-side ray tracing [S1, S3, S5, unofficial]. It sets itself apart from its parent [Rendering Implementation](7155-rendering-implementation.md) by explicitly decoupling the depth sorting to the CPU and using instanced draw calls with texture-buffer attribute fetching, rather than tile-based GPU rasterization [S1, S5, S6, unofficial]. Unlike [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md), it relies on explicit per-splat sorting rather than tile-based accumulation [S3, S6, unofficial].

## How it works
**Inputs:**
*   A set of $N$ 3D Gaussians, each defined by centroid $\mu \in \mathbb{R}^3$ (world space), scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\sigma \in \mathbb{R}$ (pre-sigmoid), and Spherical Harmonics (SH) coefficients $c_{l,m}$ for color [S1, S4, S5, S6, unofficial].
*   Camera matrices: View $V$ ($4 \times 4$) and Projection $P$ ($4 \times 4$) [G].
*   Viewport dimensions $W, H$ [G].

**Outputs:**
*   An RGB image with alpha channel, composited via front-to-back blending [G].

**Data Structures:**
1.  **Splat Data Textures (TBOs/Textures):** Two square RGBA16F textures are used to store per-splat attributes, avoiding uniform array limits [S5, S6, unofficial].
    *   `splatPositionScale`: Layout `xyz` = center position (model space), `w` = billboard half-extent (derived from scale) [S5, S6, unofficial].
    *   `splatColorOpacity`: Layout `rgb` = SH0 color (or precomputed color), `a` = straight opacity [S5, S6, unofficial].
    *   Sampling: `NEAREST` filtering, `CLAMP_TO_EDGE` wrapping [S5, S6, unofficial].
2.  **Instance Index Buffer:** A dynamic vertex buffer containing sorted indices $0 \dots N-1$ [S2, S5, unofficial].
3.  **Sorting Buffer (Optional):** For JS/Web implementations, a `BigInt64Array` viewed as `Float32Array` and `Uint32Array` to pack depth and index [S3, unofficial].

**Steps:**

1.  **Frustum Culling & Preprocessing:**
    *   Transform 3D means to camera space: $\mu_{cam} = V \cdot [\mu; 1]$ [S4, S1, unofficial].
    *   Project to image plane: $u_{mean}, v_{mean} = P \cdot \mu_{cam}$ (after perspective divide) [S4, unofficial].
    *   Compute 2D covariance $\Sigma_{2D}$ using EWA splatting approximation (Jacobian $J$ of projection and rotation matrix $R$): $\Sigma_{2D} = J R \Sigma_{3D} R^T J^T$ [S4, S1, unofficial].
    *   Add jitter to diagonal elements to prevent singularity: $a = \Sigma_{2D}[0][0] + 0.3$, $d = \Sigma_{2D}[1][1] + 0.3$ [S1, unofficial].
    *   Compute eigenvalues $\lambda_1, \lambda_2$ via closed-form decomposition [S1, unofficial]:
        $$ \text{det} = ad - b^2, \quad \text{mid} = 0.5(a+d), \quad \text{rad} = \sqrt{\max(\text{mid}^2 - \text{det}, 0)} $$
        $$ \lambda_1 = \max(\text{mid} + \text{rad}, 0.01), \quad \lambda_2 = \max(\text{mid} - \text{rad}, 0.01) $$
    *   Compute bounding box in screen space using $3\sigma$ axes: $b_1 = 3\sqrt{\lambda_1}e_1$, $b_2 = 3\sqrt{\lambda_2}e_2$ [S1, unofficial].
    *   Cull Gaussians outside image bounds or near/far planes (FOV margin 0.3) [S4, unofficial].
    *   Cull Gaussians with opacity $\sigma < 0.05$ (or $0.01$) [S4, S1, unofficial].

2.  **CPU Depth Sorting:**
    *   Compute depth for each visible splat. In OpenGL camera space (looking down $-Z$), sort by increasing $Z$ (far-to-near) [S1, unofficial].
    *   Depth key: $z_{cam} = (V \cdot [\mu; 1]).z$ [S1, unofficial].
    *   Sort the list of splats back-to-front [S3, S1, unofficial].
    *   *Optimization:* Re-sort only when camera direction changes by $>1\%$ of bounding radius or on explicit trigger [S5, S3, S6, unofficial].
    *   *Optimization:* For very large $N$, use a worker thread for radix sort [S5, S3, unofficial].

3.  **Upload & Batch Preparation:**
    *   Reorder Gaussian and SH data according to sorted indices [S1, unofficial].
    *   Upload sorted attributes to `splatPositionScale` and `splatColorOpacity` textures [S5, S6, unofficial].
    *   If $N > 65535$ (16-bit index limit), split into batches [S5, S6, unofficial].
    *   Create instance index buffer with sorted indices [S2, S5, unofficial].

4.  **Rendering (Instanced Draw):**
    *   Disable depth test, enable alpha blending: `glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)` [S1, unofficial].
    *   Issue `glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, N)` [S1, S5, unofficial].

**Vertex Shader:**
1.  Fetch instance index $i$ from instance buffer.
2.  Compute clip space position:
    $$ \text{clip} = P \cdot V \cdot [\mu_i; 1] $$
    $$ \text{ndc} = \text{clip}.xyz / \text{clip}.w $$
3.  Reconstruct world position and scale from textures using `gl_InstanceID` [S5, S6, unofficial]:
    *   Fetch `center` and `scale` from `splatPositionScale` at UV $(i \% \text{texWidth}, \lfloor i / \text{texWidth} \rfloor)$ [S5, S6, unofficial].
4.  Compute 2D covariance eigen-decomposition (as in Step 1) to get axes $b_1, b_2$ [S1, unofficial].
5.  Compute vertex offset in NDC:
    $$ \text{deltaPixel} = \text{quadCorner}.x \cdot b_1 + \text{quadCorner}.y \cdot b_2 $$
    $$ \text{deltaNdc} = \text{deltaPixel} / (W, H) \cdot 0.5 $$
6.  Set final position:
    $$ \text{gl\_Position} = [\text{ndc}.xy + \text{deltaNdc}, \text{ndc}.z, 1.0] $$
7.  Pass varyings: `splatCoord` (quadCorner), `splatColor` (from SH eval or texture), `splatOpacity` (sigmoid of fetched opacity) [S1, S5, unofficial].

**Fragment Shader:**
1.  Compute Gaussian falloff at fragment position $(p_x, p_y)$ (relative to quad center):
    $$ G(p_x, p_y) = \exp(-4.5(p_x^2 + p_y^2)) $$
    *   This corresponds to $3\sigma$ extent at quad corners ($p_x, p_y = \pm 1$) [S1, unofficial].
2.  Discard if power $< -9.0$ ($e^{-9} \approx 0$) [S1, unofficial].
3.  Compute final alpha:
    $$ \alpha = \min(0.99, \sigma_i \cdot G(p_x, p_y)) $$
4.  Discard if $\alpha < 0.001$ [S1, unofficial].
5.  Output: `FragColor = vec4(color_i * \alpha, \alpha)` (Premultiplied Alpha) [S1, S5, unofficial].

**Pseudocode (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_cpu_sorted_instanced(gaussians, view_matrix, proj_matrix, viewport_width, viewport_height):
    """
    gaussians: List of Gaussian objects with .mean, .scale, .rot, .opacity, .sh_coeffs
    view_matrix: 4x4 numpy array
    proj_matrix: 4x4 numpy array
    viewport_width: int
    viewport_height: int
    """
    # 1. Preprocessing & Culling
    visible_splats = []
    for i, g in enumerate(gaussians):
        # Transform to camera space
        pos_cam = transform_point(view_matrix, g.mean)
        z_cam = pos_cam[2]
        
        # Project to image plane
        pos_clip = transform_point(proj_matrix, pos_cam)
        pos_ndc = (pos_clip[0] / pos_clip[3], pos_clip[1] / pos_clip[3])
        u_mean = pos_ndc[0] * (viewport_width / 2) + (viewport_width / 2)
        v_mean = pos_ndc[1] * (viewport_height / 2) + (viewport_height / 2)
        
        # Frustum Culling
        if not (0 <= u_mean < viewport_width and 0 <= v_mean < viewport_height):
            continue
        if z_cam > 0:  # Behind camera in OpenGL
            continue
            
        # 2D Covariance & Bounding Box
        # Compute 2D covariance eigenvalues lambda1, lambda2
        a = cov_2d[0][0] + 0.3
        b = cov_2d[1][0]
        d = cov_2d[1][1] + 0.3
        det = a * d - b * b
        mid = 0.5 * (a + d)
        rad = math.sqrt(max(mid * mid - det, 0.0))
        lambda1 = max(mid + rad, 0.01)
        lambda2 = max(mid - rad, 0.01)
        
        # 3-sigma radius
        radius = 3.0 * math.sqrt(max(lambda1, lambda2))
        
        # Bounding Box
        u_min, u_max = int(u_mean - radius), int(u_mean + radius)
        v_min, v_max = int(v_mean - radius), int(v_mean + radius)
        
        # Check bounds
        if u_max < 0 or u_min >= viewport_width or v_max < 0 or v_min >= viewport_height:
            continue
            
        # Opacity Culling
        if g.opacity < 0.05:
            continue
            
        visible_splats.append({
            'index': i,
            'z_cam': z_cam,
            'u_mean': u_mean,
            'v_mean': v_mean,
            'data': g
        })

    # 2. CPU Sorting (Far-to-Near)
    # OpenGL camera looks down -Z, so smaller Z is further
    visible_splats.sort(key=lambda x: x['z_cam'])

    # 3. Upload Data
    # Create textures for position/scale and color/opacity
    # Upload sorted data to textures
    # Create instance buffer with sorted indices
    
    # 4. Render Loop (Conceptual)
    disable_depth_test()
    enable_blending()
    set_blend_func(BLEND_SRC_ALPHA, BLEND_ONE_MINUS_SRC_ALPHA)
    
    # Bind textures and shader
    # For each batch (if N > 65535):
    #   draw_instanced(triangle_strip, 0, 4, batch_size)
    
    return composite_image

# Helper definitions
def transform_point(M, p):
    """Applies 4x4 matrix M to point p (assumes homogeneous w=1)."""
    return M @ [p[0], p[1], p[2], 1.0]

def disable_depth_test():
    """Disables the depth buffer test in the graphics pipeline."""
    pass

def enable_blending():
    """Enables alpha blending in the graphics pipeline."""
    pass

def set_blend_func(src, dst):
    """Sets the source and destination blend factors."""
    pass

def draw_instanced(mode, first, count, instance_count):
    """Issues an instanced draw call to the GPU."""
    pass

def composite_image():
    """Returns the final alpha-blended framebuffer contents."""
    pass
```

## Subtopics

### [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md)
GPU-optimized, differentiable rendering using tile-based parallel alpha blending. Choose when real-time training/inference on GPU is required.

### [Gaussian Splat Rendering (Screen-Space Quad)](2075-gaussian-splat-rendering-screen-space-quad.md)
Display-only technique using screen-space quads and CPU sorting. Choose for client-side visualization without GPU compute shaders.

### [Depth-First Splat Sorting](2850-depth-first-splat-sorting.md)
Preprocessing step sorting visible splats before fragment expansion. Choose to reduce sorting overhead by sorting fewer items.

### [Splatapult Gaussian Splat Renderer](6749-splatapult-gaussian-splat-renderer.md)
VR-capable renderer with optional SH and configurable sorting backends. Choose for XR environments.

### [SortFree Weighting](8006-sortfree-weighting.md)
Order-Independent Transparency approximation eliminating sorting. Choose for temporal stability and speed, trading physical accuracy.

### [Unity Mobile Implementation](9536-unity-mobile-implementation.md)
Unity-optimized mobile rendering with warped mesh rigging. Choose for mobile avatar rendering in Unity.

### [CPU-based Gaussian Splatting Thumbnailer](14038-cpu-based-gaussian-splatting-thumbnailer.md)
Pure CPU JIT-compiled thumbnailer. Choose for fast preview generation without graphics hardware.

### [Support Guard](17686-support-guard.md)
Fault-mitigation technique clamping parameters. Choose for reliability in spaceborne/robotic hardware.

### [SimpleRenderer](19069-simplerenderer.md)
CPU-based painter's algorithm renderer. Choose for debugging or environments lacking GPU support.

## Operating characteristics
**Time Complexity:**
*   Sorting: $O(N \log N)$ on CPU. Radix sort takes a few milliseconds for ~500k splats [S5, unofficial].
*   Rendering: $O(N)$ for draw calls, but fragment shader work is proportional to covered pixels.
*   Re-sorting is gated on camera movement ($>1\%$ bounding radius) to avoid per-frame cost [S5, S3, unofficial].

**Memory Complexity:**
*   VRAM: ~28 bytes/splat for SH0 in RGBA16F textures. 500k splats use ~14 MB VRAM [S5, unofficial].
*   CPU: Sorting buffer $O(N)$.

**Performance:**
*   Mobile-GS reports up to 127 FPS on modern mobile GPUs with SH0 and OIT [S5, unofficial].
*   QA Validation: 9 poses rendered, luminance variance ∈ [130.0, 2818.7], zero blank poses [S5, unofficial].

**Strengths:**
*   Simple implementation, no GPU compute shaders required [S5, S1, unofficial].
*   Works on Web (WebGL2), Android, iOS, Desktop [S5, S3, unofficial].
*   Low VRAM footprint for SH0 [S5, unofficial].

**Limitations:**
*   Less efficient than tile-based GPU rasterization due to CPU sorting and overdraw [S1, S5, unofficial].
*   Limited to SH0 or SH1 on mid-range mobile due to VRAM [S5, unofficial].
*   Instanced draw calls limited to 65535 instances per batch (16-bit indices) [S5, S6, unofficial].
*   Visual popping if camera motion is not detected for re-sorting [S6, unofficial].

## Background
Originating from the paper "3D Gaussian Splatting for Real-Time Radiance Field Rendering" by Kerbl et al. (2023) [S1, unofficial], this method adapts the core Gaussian representation for display-only rendering on general-purpose graphics APIs (OpenGL/Vulkan) without the custom CUDA rasterizer. It was popularized by tutorials like "3D Gaussian Splatting in a Weekend" [S1, unofficial] and implemented in various open-source viewers (RViz, Filament, Three.js) [S2, S3, S5, S6, unofficial]. It is used in Android SplatNode, web SplatNode, and ROS RViz plugins [S2, S5, S6, unofficial].

## Sources
[S1] 3D Gaussian Splatting in a Weekend, https://bfeldman.me/3dgs-weekend/, fetched 2026-10-26 (unofficial)
[S2] splat-ros/RVizSplat, https://github.com/splat-ros/RVizSplat, fetched 2026-10-27 (unofficial)
[S3] akbartus/Gaussian-Splatting-WebViewers, https://github.com/akbartus/Gaussian-Splatting-WebViewers, fetched 2026-10-27 (unofficial)
[S4] sascha-kirch/splaty, https://github.com/sascha-kirch/splaty, fetched 2026-10-27 (unofficial)
[S5] feat(sceneview): SplatNode — 3D Gaussian Splatting rendering (Android Filament custom material; iOS RealityKit native; web follows), https://github.com/sceneview/sceneview/issues/2646, fetched 2026-10-27 (unofficial)
[S6] feat(sceneview): SplatNode P1 — static 3D Gaussian Splat rendering ( #…, https://github.com/sceneview/sceneview/commit/9dc024089729c3822a48893901c09dbb0c1a04d4, fetched 2026-10-29 (unofficial)
