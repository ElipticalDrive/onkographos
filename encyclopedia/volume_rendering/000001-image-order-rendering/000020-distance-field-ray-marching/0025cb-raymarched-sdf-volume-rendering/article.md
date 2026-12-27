# Raymarched SDF Volume Rendering

Also called: Ray Marching / SDF Rendering, Raycasting SDF, Raymarching Signed Distance Fields, SDF Raycasting, SDF Raymarching, Signed Distance Field Raymarching

## Overview

Raymarched SDF Volume Rendering is a technique for rendering 3D scenes defined by implicit surfaces (Signed Distance Fields) without explicit triangle meshes [S1, unofficial][S2, unofficial][S4, unofficial]. It solves the problem of rendering complex, procedural, or fractal geometry by casting rays from the camera and stepping through space using distance estimates provided by the SDF [S1, unofficial][S2, unofficial]. Unlike sibling methods that rely on rasterized geometry or fixed-step voxel traversal, this method uses the mathematical guarantee of the SDF to take variable, safe steps, ensuring no surface is skipped while converging rapidly to the hit point [S2, unofficial][S4, unofficial]. It builds on [Distance-field ray marching](21-distance-field-ray-marching.md) [G].

## How it works

**Inputs and Outputs:**
*   **Input:** Camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$ per pixel), SDF evaluation function $f(\mathbf{p})$, maximum ray distance $t_{max}$, maximum iteration count $N_{max}$, and convergence threshold $\epsilon$ [S2, unofficial][G].
*   **Output:** Pixel color and depth.

**Data Structures:**
*   **SDF Function:** A procedural function or 3D texture lookup that returns the signed distance to the nearest surface for any point $\mathbf{p} \in \mathbb{R}^3$ [S1, unofficial][S2, unofficial].
    *   If procedural: Returns a scalar $d$. May also return material ID or color in a vector (e.g., `vec2` or `vec4`) [S1, unofficial][S3, unofficial].
    *   If texture-based: A 3D texture storing distance in one channel (e.g., R) and material properties in others (e.g., GBA) [S3, unofficial].
*   **Ray State:** Accumulated distance $t$, current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].

**Numbered Steps:**

1.  **Ray Construction:** For each pixel, compute the ray origin $\mathbf{o}$ (camera position) and normalized direction $\mathbf{d}$ [S2, unofficial][S6, unofficial].
    *   In screen-space rendering, $\mathbf{d}$ is derived from pixel coordinates, camera basis vectors, and focal length [S6, unofficial][S8, unofficial].
2.  **Initialization:** Set accumulated distance $t \leftarrow 0$ (or near-plane value) [S1, unofficial].
3.  **Marching Loop:** Iterate $i$ from $0$ to $N_{max}-1$:
    *   **Evaluate SDF:** Compute $d = f(\mathbf{p})$ where $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S1, unofficial].
        *   If using a 3D texture, sample the texture at $\mathbf{p}$ [S3, unofficial]. If $\mathbf{p}$ is outside the texture bounds, compute the distance to the bounding box [S3, unofficial].
    *   **Termination Check:**
        *   **Hit:** If $d < \epsilon$ (e.g., $10^{-5}$ or $0.001$), the ray has hit the surface. Break loop and record hit position $\mathbf{p}$ and accumulated distance $t$ [S1, unofficial][S3, unofficial][S8, unofficial].
        *   **Miss:** If $t \ge t_{max}$, the ray has escaped the scene. Break loop and record miss [S2, unofficial][S8, unofficial].
        *   **Out of Bounds:** If using a bounded texture, check if $\mathbf{p}$ is outside the defined volume. If so, return miss or handle as background [S3, unofficial].
    *   **Step:** Advance the ray: $t \leftarrow t + d$ [S1, unofficial].
        *   *Note:* The SDF satisfies the Lipschitz condition with constant 1, ensuring $d$ is a lower bound on the distance to the surface, so the ray cannot tunnel through it [G].
4.  **Shading:**
    *   If a hit occurred:
        *   Compute surface normal $\mathbf{n}$ using central finite differences:
            $$ \mathbf{n} = \text{normalize}\left( \begin{bmatrix} f(\mathbf{p} + \mathbf{e}_x \delta) - f(\mathbf{p} - \mathbf{e}_x \delta) \\ f(\mathbf{p} + \mathbf{e}_y \delta) - f(\mathbf{p} - \mathbf{e}_y \delta) \\ f(\mathbf{p} + \mathbf{e}_z \delta) - f(\mathbf{p} - \mathbf{e}_z \delta) \end{bmatrix} \right) $$
            where $\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z$ are unit vectors and $\delta$ is a small epsilon (e.g., $0.01$ or derived from texture resolution) [S3, unofficial][S5, unofficial][S6, unofficial].
        *   Sample material properties (color, roughness, etc.) from the SDF output or texture at $\mathbf{p}$ [S3, unofficial].
        *   Compute lighting (e.g., Lambertian diffuse) using $\mathbf{n}$ and light directions [S1, unofficial][S5, unofficial].
        *   Apply fog if necessary: $C_{final} = C_{hit} \cdot e^{-\text{density} \cdot t} + C_{bg} \cdot (1 - e^{-\text{density} \cdot t})$ [S6, unofficial].
    *   If a miss occurred: Return background color [S1, unofficial][S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raymarch_sdf(camera_origin, camera_direction, sdf_function, max_steps=128, max_dist=100.0, epsilon=1e-5):
    """
    Renders a single pixel using raymarched SDF.
    
    Args:
        camera_origin (vec3): The position of the camera.
        camera_direction (vec3): The normalized direction vector for the pixel.
        sdf_function (function): A function f(p) -> float returning signed distance.
        max_steps (int): Maximum number of marching iterations.
        max_dist (float): Maximum distance the ray can travel.
        epsilon (float): Convergence threshold for surface hit.
        
    Returns:
        tuple: (color: vec3, depth: float, hit: bool)
    """
    t = 0.0
    hit = False
    hit_pos = None
    
    for i in range(max_steps):
        # Current position on the ray
        p = camera_origin + camera_direction * t
        
        # Evaluate SDF
        d = sdf_function(p)
        
        # Check for surface hit
        if d < epsilon:
            hit = True
            hit_pos = p
            break
        
        # Check for miss (too far)
        if t >= max_dist:
            break
            
        # Advance ray by safe distance
        t += d
        
    if hit:
        # Compute normal via finite differences
        eps = 0.01 # Or derived from scene scale
        normal = normalize(vec3(
            sdf_function(p + vec3(eps, 0, 0)) - sdf_function(p - vec3(eps, 0, 0)),
            sdf_function(p + vec3(0, eps, 0)) - sdf_function(p - vec3(0, eps, 0)),
            sdf_function(p + vec3(0, 0, eps)) - sdf_function(p - vec3(0, 0, eps))
        ))
        
        # Sample material (simplified)
        color = vec3(0.5) # Placeholder for material lookup
        # Lighting calculation (Lambertian)
        light_dir = normalize(vec3(1, 1, 1))
        diff = max(dot(normal, light_dir), 0.0)
        color = color * diff
        
        return (color, t, True)
    else:
        return (vec3(0.0), float('inf'), False)
```

**Parameters with Typical Values:**
*   `max_steps`: 100–256 [S1, unofficial][S3, unofficial][S8, unofficial].
*   `max_dist`: 100.0–128.0 [S8, unofficial].
*   `epsilon`: $10^{-5}$ [S3, unofficial], $0.001$ [S1, unofficial][S8, unofficial].
*   Finite difference epsilon: $0.01$ or proportional to object scale [S5, unofficial][S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Tunnelling:** If the SDF is not a true Euclidean distance field (e.g., due to non-rigid transforms or approximations), rays may tunnel through surfaces. Conservative stepping or smaller epsilon may be required [S1, unofficial].
*   **Precision:** Floating-point precision issues near the surface can cause jitter or incorrect normals. Using a small epsilon for hit detection is critical [S3, unofficial].
*   **Out-of-Bounds:** When using texture-based SDFs, rays may exit the texture volume. Distance to the bounding box must be computed to continue marching or terminate correctly [S3, unofficial].
*   **Normal Artifacts:** Computing normals straight-on can cause artifacts. Some implementations use workarounds or higher-order finite differences [S3, unofficial].
*   **Depth Buffer:** In hybrid scenes, `gl_FragDepth` must be explicitly set to ensure correct depth sorting between SDF objects and rasterized geometry [S8, unofficial].

## Subtopics

### [Mandelbulb Sphere Tracing](4527-mandelbulb-sphere-tracing.md)
Renders fractal geometry using iterative SDFs. Chosen when rendering infinite-detail fractals; differs by using expensive iterative distance estimators instead of primitive math.

## Operating characteristics

*   **Time Complexity:** $O(N_{steps})$ per pixel, where $N_{steps}$ is the number of iterations until convergence or max steps [S3, unofficial]. Typically bounded by a constant (e.g., 128–256) [S3, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary per fragment, plus $O(N)$ for 3D texture storage if using texture-based SDFs [S3, unofficial]. Procedural SDFs require minimal memory [S4, unofficial].
*   **Measured Performance:** Real-time performance is achievable on modern GPUs due to high ALU throughput, especially for procedural SDFs [S4, unofficial]. Texture-based SDFs may be limited by memory bandwidth [S4, unofficial].
*   **Scaling:** Rendering unlimited primitives and CSG operations requires acceleration structures and more complex techniques than volume-based approaches [S4, unofficial].
*   **Strengths:** Infinite sharpness and precision for procedural geometry; small memory footprint; easy to animate and modify [S4, unofficial].
*   **Limitations:** No direct support for complex topology changes; normal estimation can be noisy; requires careful tuning of parameters (epsilon, max steps) [S1, unofficial][S3, unofficial].
*   **When to Use:** Procedural art, fractals, CAD, and scenes with simple or mathematically defined geometry [S4, unofficial].
*   **When Not to Use:** Scenes with complex, scanned, or highly detailed mesh geometry where rasterization is more efficient [S4, unofficial].

## Background

*   **Origin:** The concept of implicit surfaces using boolean operations (min/max) dates back to 1972 (A. Ricci) and 1989 (B. Wyvill and G. Wyvill) [S4, unofficial]. The first mention of raymarching SDFs for rendering 3D fractals was by Sandin, Hart, and Kauffman, though they did not coin the term "SDF" [S4, unofficial].
*   **Development:** C. Hart documented the technique in 1995, calling it "Sphere Tracing" [S4, unofficial]. Modern SDFs, constrained to be Euclidean Distance Fields, were popularized by Inigo Quilez starting in 2007, influenced by Alex Evan (2006) and Keenan Crane (2005) [S4, unofficial].
*   **History:** The technique gained prominence in the demoscene and Shadertoy communities, evolving from simple fractals to sophisticated, art-directed content with proper shading and lighting [S4, unofficial][S7, unofficial]. It is now used in professional contexts, including Pixar, for procedural content and reduced memory footprint [S4, unofficial].

## Sources

[S1] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S2] AJKKinney/Mandelbulb, https://github.com/AJKKinney/Mandelbulb, fetched 2026-10-27 (unofficial)
[S3] yeicor/sdf-viewer, https://github.com/yeicor/sdf-viewer, fetched 2026-10-27 (unofficial)
[S4] Raymarching Distance Fields, https://iquilezles.org/articles/raymarchingdf/, fetched 2026-10-27 (unofficial)
[S5] Volume Rendering Practice In Unity(Part One) - Fantasy Wang | Blog, https://github.com/wzhfantastic/wzhfantastic.github.io/issues/5, fetched 2026-10-28 (unofficial)
[S6] Advanced shaders in Unity - Volume render a death star | Habrador, https://www.habrador.com/tutorials/shaders/1-volume-rendering-death-star/, fetched 2026-10-28 (unofficial)
[S7] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
[S8] How do you integrate Signed Distance Fields (SDF) into a basic three.js scene? - Questions - three.js forum, https://discourse.threejs.org/t/how-do-you-integrate-signed-distance-fields-sdf-into-a-basic-three-js-scene/77504, fetched 2026-10-30 (unofficial)
