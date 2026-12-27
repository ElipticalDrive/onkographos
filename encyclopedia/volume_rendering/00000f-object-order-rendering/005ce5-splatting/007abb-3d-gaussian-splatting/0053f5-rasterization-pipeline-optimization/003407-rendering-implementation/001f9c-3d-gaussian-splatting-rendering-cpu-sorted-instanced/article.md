# 3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)

Also called: 3DGS Weekend Renderer, Gaussian Splatting Instanced Draw, RViz Splat Cloud, SplatCloud Instanced Rendering

## Overview
A display-only rendering technique for trained 3D Gaussian Splatting (3DGS) scenes that projects 3D Gaussian distributions into 2D screen-space quads, sorts them by camera-space depth on the CPU, and renders them using hardware-instanced drawing with standard alpha blending [S1, S2, S3, unofficial]. It solves the problem of visualizing large-scale, photorealistic 3D scenes reconstructed via Gaussian Splatting on client-side hardware (mobile, web, or desktop) without requiring neural network inference or server-side ray tracing [S1, S3, unofficial]. It sets itself apart from its siblings by sorting splats on the CPU and drawing back-to-front, which is less efficient than the official 3DGS renderer's tile-based CUDA rasterizer with GPU sorting and front-to-back blending [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians defined by mean position $\mu \in \mathbb{R}^3$, covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized by scale $s \in \mathbb{R}^3$ and rotation $q \in \mathbb{R}^4$), opacity $\alpha \in \mathbb{R}$, and spherical harmonic (SH) coefficients $c_{lm}$ for color [S4, unofficial]. Camera view matrix $V$ and projection matrix $P$ [S1, unofficial].
*   **Output:** An RGB image with alpha channel, composited via front-to-back alpha blending.

**Data Structures:**
1.  **Gaussian Attributes:** Stored in textures or buffers [S5, S6, unofficial].
    *   `splatPositionScale`: Square RGBA16F texture. Layout: $xyz$ = center position, $w$ = billboard half-extent (scale) [S5, S6, unofficial].
    *   `splatColorOpacity`: Square RGBA16F texture. Layout: $rgb$ = SH0 color (linear), $a$ = straight opacity [S5, S6, unofficial].
    *   *Alternative (OpenGL TBO):* Base TBO of $N \times 2$ RGBA32UI texels (32 bytes/splat) for GPU data, and SH TBO of $N \times \text{sh\_coeffs\_per\_splat}$ RGBA16F coefficients (8 bytes/coeff) [S2, unofficial].
2.  **Sort Index Buffer:** A dynamic vertex buffer (VBO) of size $N$ floats, containing the sorted indices $0 \dots N-1$ [S2, S5, unofficial].
3.  **Quad Geometry:** Static VBO with 4 vertices (unit quad corners: $(-1,-1), (1,-1), (-1,1), (1,1)$) rendered via `GL_TRIANGLE_STRIP` without an index buffer [S1, unofficial]. Some implementations use an Index Buffer Object (IBO) with 6 indices forming two triangles [S2, unofficial].

**Steps:**

1.  **Frustum Culling and Opacity Filtering:**
    Transform Gaussian means to camera space using the camera's world-to-camera transform [S4, unofficial]. Project to image plane: $(u, v) = P \mu_{cam}$ [S4, unofficial]. Cull Gaussians outside the image bounds and near/far planes (with a FOV margin ratio of 0.3) [S4, unofficial]. Skip Gaussians with opacity $\alpha < 0.05$ (or $0.01$ in some implementations) [S4, S1, unofficial].

2.  **CPU Sorting:**
    Compute the camera-space depth $z$ for each visible Gaussian centroid: $z_i = \mu_{cam, i}.z$ [S4, unofficial]. Sort the Gaussians in back-to-front order (increasing $z$, since camera looks down negative $Z$ in OpenGL convention, or decreasing depth in other conventions; the key is far-to-near for standard alpha blending) [S1, S3, unofficial].
    *   *Optimization:* Re-sort only when camera direction delta exceeds a threshold (e.g., $1\%$ of bounding radius in [S5, unofficial] or a dot product threshold in [S3, unofficial]) to avoid redundant computation.
    *   *Implementation:* Use CPU radix sort or standard library sort on a worker thread [S5, S3, unofficial].

3.  **Upload Sorted Indices:**
    Populate the per-instance VBO with the sorted indices. If $N > 65535$ (16-bit index limit), split into multiple batches, each with its own sorted subset of indices [S5, S6, unofficial].

4.  **Vertex Shader Execution (Instanced):**
    For each instance $i$ (representing a sorted Gaussian):
    a.  **Fetch Attributes:** Use `gl_InstanceID` to sample `splatPositionScale` and `splatColorOpacity` textures. Extract centroid $\mu$, scale $s$, color $C$, and opacity $\alpha$ [S5, S6, unofficial].
    b.  **Project to Clip Space:**
        $$ \text{clip} = P \cdot V \cdot [\mu, 1]^T $$
        $$ \text{ndc} = \text{clip}.xyz / \text{clip}.w $$
        $$ \text{center}_{cam} = V \cdot [\mu, 1]^T $$
    c.  **Compute 2D Covariance:**
        Construct 3D covariance $\Sigma$ from $s$ and $q$ [G]. Project to 2D screen space using the Jacobian $J$ of the projective transformation:
        $$ \Sigma_{2D} = J \Sigma J^T $$
        Extract components $a = \Sigma_{2D}[0][0]$, $b = \Sigma_{2D}[1][0]$, $d = \Sigma_{2D}[1][1]$ [S1, unofficial].
    d.  **Eigen-Decomposition:**
        Compute eigenvalues $\lambda_1, \lambda_2$ and eigenvectors $e_1, e_2$ of the $2 \times 2$ covariance matrix. Add jitter to diagonal elements to prevent instability:
        $$ a' = a + 0.3, \quad d' = d + 0.3 $$
        $$ \text{det} = a'd' - b^2, \quad \text{mid} = 0.5(a' + d') $$
        $$ \text{radius} = \sqrt{\max(\text{mid}^2 - \text{det}, 0.0)} $$
        $$ \lambda_1 = \max(\text{mid} + \text{radius}, 0.01), \quad \lambda_2 = \max(\text{mid} - \text{radius}, 0.01) $$
        $$ e_1 = \begin{cases} \text{normalize}(b, \lambda_1 - a') & |b| > 10^{-5} \\ (1, 0) & a' \ge d' \\ (0, 1) & \text{otherwise} \end{cases}, \quad e_2 = (-e_1.y, e_1.x) $$
    e.  **Compute Billboard Extents:**
        Calculate 3-sigma principal half-axes in pixels:
        $$ b_1 = 3.0 \sqrt{\lambda_1} e_1, \quad b_2 = 3.0 \sqrt{\lambda_2} e_2 $$
    f.  **Compute Vertex Position:**
        For a quad corner $q_{corner} \in \{(-1,-1), (1,-1), (-1,1), (1,1)\}$:
        $$ \text{deltaPixel} = q_{corner}.x \cdot b_1 + q_{corner}.y \cdot b_2 $$
        $$ \text{deltaNdc} = \text{deltaPixel} / (\text{viewportSize} \cdot 0.5) $$
        $$ \text{gl\_Position} = [\text{ndc}.x + \text{deltaNdc}.x, \text{ndc}.y + \text{deltaNdc}.y, \text{ndc}.z, 1.0] $$
    g.  **Pass Varyings:**
        Pass $q_{corner}$ as `splatCoord`, evaluate SH color $C$ using view direction, and pass sigmoid-applied opacity $\alpha_{base} = 1 / (1 + e^{-\alpha})$ as `splatOpacity` [S1, unofficial].

5.  **Fragment Shader Execution:**
    For each fragment covered by the quad:
    a.  **Compute Gaussian Value:**
        $$ \text{power} = -4.5 \cdot \text{dot}(\text{splatCoord}, \text{splatCoord}) $$
        Discard if $\text{power} < -9.0$ (approx $e^{-9} \approx 0$) [S1, unofficial].
    b.  **Compute Final Alpha:**
        $$ \alpha_{final} = \min(0.99, \text{splatOpacity} \cdot e^{\text{power}}) $$
        Discard if $\alpha_{final} < 0.001$ [S1, unofficial].
    c.  **Output:**
        $$ \text{FragColor} = [C \cdot \alpha_{final}, \alpha_{final}] $$
        (Premultiplied alpha) [S5, S1, unofficial].

6.  **Alpha Blending:**
    Render with depth test disabled and standard alpha blending enabled:
    $$ \text{glDisable(GL\_DEPTH\_TEST)} $$
    $$ \text{glEnable(GL\_BLEND)} $$
    $$ \text{glBlendFunc(GL\_SRC\_ALPHA, GL\_ONE\_MINUS\_SRC\_ALPHA)} $$
    Issue `glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, N)` for the sorted list, or split into batches of up to 65535 instances if $N$ exceeds the 16-bit index limit [S1, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_cpu_sorted_instanced(gaussians, camera, viewport_size):
    """
    Render 3D Gaussians using CPU sorting and instanced drawing.
    gaussians: List of dicts with keys: 'mean' (3-tuple), 'scale' (3-tuple), 
               'rotation' (4-tuple), 'opacity' (float), 'sh_coeffs' (list), 'sh_degree' (int)
    camera: Dict with keys: 'view_matrix' (4x4 list), 'proj_matrix' (4x4 list), 
            'width' (int), 'height' (int), 'near' (float), 'far' (float)
    viewport_size: (width, height)
    """
    # 1. Transform and Filter
    visible_gaussians = []
    for g in gaussians:
        # Transform mean to camera space
        mean_cam = mat_vec_mul(camera['view_matrix'], (*g['mean'], 1.0))
        depth = mean_cam[2]
        
        # Frustum culling (simplified)
        if camera['near'] < depth < camera['far']:
            # Project to image
            mean_clip = mat_vec_mul(camera['proj_matrix'], mean_cam)
            mean_ndc = (mean_clip[0]/mean_clip[3], mean_clip[1]/mean_clip[3], mean_clip[2]/mean_clip[3])
            u, v = mean_ndc[0], mean_ndc[1]
            
            if 0 <= u < camera['width'] and 0 <= v < camera['height']:
                # Opacity filter
                if g['opacity'] > 0.05:
                    visible_gaussians.append({
                        'index': g.get('index', 0),
                        'mean_cam': mean_cam,
                        'depth': depth,
                        'gaussian': g
                    })

    # 2. CPU Sort (Back-to-Front)
    # Sort by increasing camera Z (far to near in OpenGL convention where Z is negative)
    visible_gaussians.sort(key=lambda x: x['depth'])

    # 3. Prepare Instance Data & Render
    # In a real implementation, this data is uploaded to GPU textures/VBOs
    # Here we simulate the vertex/fragment shader logic for clarity
    
    results = []
    
    for item in visible_gaussians:
        g = item['gaussian']
        mean_cam = item['mean_cam']
        
        # 4. Vertex Shader Logic (per instance)
        # Project 3D covariance to 2D
        # J is Jacobian of projection at mean_cam
        J = compute_jacobian(mean_cam, camera['proj_matrix'])
        Sigma_3d = compute_3d_covariance(g['scale'], g['rotation'])
        Sigma_2d = mat_mul(J, mat_mul(Sigma_3d, transpose(J)))
        
        # Eigen-decomposition with jitter
        a = Sigma_2d[0][0] + 0.3
        b = Sigma_2d[1][0]
        d = Sigma_2d[1][1] + 0.3
        
        det = a*d - b*b
        mid = 0.5 * (a + d)
        radius = math.sqrt(max(mid*mid - det, 0.0))
        lam1 = max(mid + radius, 0.01)
        lam2 = max(mid - radius, 0.01)
        
        if abs(b) > 1e-5:
            e1 = normalize((b, lam1 - a))
        else:
            e1 = (1.0, 0.0) if a >= d else (0.0, 1.0)
        e2 = (-e1[1], e1[0])
        
        # Billboard extents
        b1 = (3.0 * math.sqrt(lam1) * e1[0], 3.0 * math.sqrt(lam1) * e1[1])
        b2 = (3.0 * math.sqrt(lam2) * e2[0], 3.0 * math.sqrt(lam2) * e2[1])
        
        # Evaluate SH color
        view_dir = normalize((-mean_cam[0], -mean_cam[1], -mean_cam[2]))
        color = eval_spherical_harmonics(g['sh_coeffs'], view_dir, g['sh_degree'])
        opacity_base = 1.0 / (1.0 + math.exp(-g['opacity']))
        
        # 5. Fragment Shader Logic (per pixel in bounding box)
        # Compute bounding box in pixels
        r_x = 3.0 * math.sqrt(lam1)
        r_y = 3.0 * math.sqrt(lam2)
        u_mean = (mean_cam[0] / mean_cam[3]) * (viewport_size[0] / 2) + (viewport_size[0] / 2)
        v_mean = (mean_cam[1] / mean_cam[3]) * (viewport_size[1] / 2) + (viewport_size[1] / 2)
        
        u_min = int(max(0, u_mean - r_x))
        u_max = int(min(viewport_size[0], u_mean + r_x))
        v_min = int(max(0, v_mean - r_y))
        v_max = int(min(viewport_size[1], v_mean + r_y))
        
        for u in range(u_min, u_max):
            for v in range(v_min, v_max):
                # Convert pixel to NDC
                ndc_u = (u - viewport_size[0]/2) / (viewport_size[0]/2)
                ndc_v = (v - viewport_size[1]/2) / (viewport_size[1]/2)
                
                # Inverse covariance in image space
                Sigma_2d_inv = invert_2x2(Sigma_2d)
                pixel_vec = (u - u_mean, v - v_mean)
                dist_sq = dot(pixel_vec, mat_vec_mul(Sigma_2d_inv, pixel_vec))
                
                # Gaussian value
                power = -0.5 * dist_sq
                
                if power < -9.0:
                    continue
                    
                alpha = min(0.99, opacity_base * math.exp(power))
                if alpha < 0.001:
                    continue
                
                # Premultiplied color
                results.append((u, v, color[0]*alpha, color[1]*alpha, color[2]*alpha, alpha))

    # 6. Composite
    # Sort results by depth (already done by loop order)
    # Back-to-front blending requires iterating from nearest to farthest.
    # Our visible_gaussians is sorted far-to-near (increasing depth).
    # So we must iterate in REVERSE.
    image = [[(0.0, 0.0, 0.0, 0.0) for _ in range(viewport_size[0])] for _ in range(viewport_size[1])]
    
    for item in reversed(visible_gaussians):
        # Re-run fragment logic for this item to get pixel contributions
        # (In practice, these would be precomputed or stored)
        pass

    return image

# Helper functions
def mat_vec_mul(M, v):
    return tuple(sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M)))

def mat_mul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return tuple(x/mag for x in v) if mag > 0 else v

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def compute_jacobian(mean_cam, proj_matrix):
    # Simplified Jacobian for perspective projection
    z = mean_cam[3]
    return [[1.0/z, 0, 0, 0], [0, 1.0/z, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] # Placeholder for brevity, actual Jacobian is 2x3 or 3x3

def compute_3d_covariance(scale, rotation):
    # Simplified: assume identity for demo
    return [[scale[0]**2, 0, 0], [0, scale[1]**2, 0], [0, 0, scale[2]**2]]

def eval_spherical_harmonics(coeffs, direction, degree):
    # Simplified: return first color coefficient
    return coeffs[0] if coeffs else (1.0, 1.0, 1.0)

def invert_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]
```

## Subtopics

### [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md)
GPU-optimized, tile-based parallel rasterization. Choose for real-time training/inference on modern GPUs.

### [Gaussian Splat Rendering (Screen-Space Quad)](2075-gaussian-splat-rendering-screen-space-quad.md)
Display-only technique using CPU sorting and instanced quads. Choose for client-side visualization without GPU compute shaders.

### [Depth-First Splat Sorting](2850-depth-first-splat-sorting.md)
Preprocessing step to sort visible splats before tiling. Choose to reduce sorting overhead in tiled renderers.

### [Splatapult Gaussian Splat Renderer](6749-splatapult-gaussian-splat-renderer.md)
VR-capable renderer with configurable CPU/GPU sorting. Choose for XR applications.

### [SortFree Weighting](8006-sortfree-weighting.md)
Order-independent transparency approximation. Choose when sorting is too expensive and strict depth order is not critical.

### [Unity Mobile Implementation](9536-unity-mobile-implementation.md)
Mobile-optimized rendering in Unity. Choose for mobile AR/VR in Unity.

### [CPU-based Gaussian Splatting Thumbnailer](14038-cpu-based-gaussian-splatting-thumbnailer.md)
Pure CPU thumbnail generation. Choose for fast preview image creation.

### [Support Guard](17686-support-guard.md)
Fault mitigation for SEUs. Choose for spaceborne/robotic hardware reliability.

### [SimpleRenderer](19069-simplerenderer.md)
CPU-based painter's algorithm renderer. Choose for debugging or environments without graphics hardware.

## Operating characteristics
*   **Time Complexity:** Sorting is $O(N \log N)$ on the CPU [S5, unofficial]. Rasterization is $O(N \cdot A)$ where $A$ is the average number of pixels covered per splat [G].
*   **Memory Complexity:** $O(N)$ for storing Gaussian attributes and sorted indices [S5, unofficial]. VRAM usage is dominated by texture storage: ~28 bytes/splat for SH0, ~14 MB for 500k splats [S5, unofficial].
*   **Performance:** CPU radix sort of ~500k depth keys takes a few milliseconds on a worker thread [S5, unofficial]. Re-sorting is gated on camera movement to avoid per-frame overhead [S5, S3, unofficial].
*   **Strengths:** Simple implementation, works on hardware without compute shaders (e.g., older mobile, WebGL1/2 without specific extensions), easy to debug [S5, unofficial].
*   **Limitations:** Slower than GPU-tiled rasterization due to CPU sorting overhead and lack of early-z culling. Limited by 16-bit index buffer (65535 instances per draw call), requiring batching for large scenes [S5, unofficial].
*   **When to use:** Client-side visualization, web viewers, mobile apps where GPU compute is unavailable or too complex to implement [S3, S5, unofficial].
*   **When not to use:** Scenes with millions of splats requiring high frame rates, or when order-independent transparency is strictly required without sorting [S1, S5, unofficial].

## Background
Originating from the paper "3D Gaussian Splatting for Real-Time Radiance Field Rendering" by Kerbl et al. (2023) [S1, unofficial], this method was adapted for display-only rendering on general-purpose hardware. The CPU-sorted, instanced approach was popularized by tutorials and implementations such as "3D Gaussian Splatting in a Weekend" [S1, unofficial] and integrated into frameworks like Filament [S5, unofficial] and Ogre3D [S2, unofficial] to enable real-time visualization of 3DGS scenes on mobile and web platforms.

## Sources
[S1] 3D Gaussian Splatting in a Weekend, https://bfeldman.me/3dgs-weekend/, fetched 2026-10-26 (unofficial)
[S2] splat-ros/RVizSplat, https://github.com/splat-ros/RVizSplat, fetched 2026-10-27 (unofficial)
[S3] akbartus/Gaussian-Splatting-WebViewers, https://github.com/akbartus/Gaussian-Splatting-WebViewers, fetched 2026-10-27 (unofficial)
[S4] sascha-kirch/splaty, https://github.com/sascha-kirch/splaty, fetched 2026-10-27 (unofficial)
[S5] feat(sceneview): SplatNode — 3D Gaussian Splatting rendering (Android Filament custom material; iOS RealityKit native; web follows), https://github.com/sceneview/sceneview/issues/2646, fetched 2026-10-27 (unofficial)
[S6] feat(sceneview): SplatNode P1 — static 3D Gaussian Splat rendering ( #…, https://github.com/sceneview/sceneview/commit/9dc024089729c3822a48893901c09dbb0c1a04d4, fetched 2026-10-29 (unofficial)
