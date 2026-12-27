# Basic GPU Ray Generation via Fragment Shader

Also called: Fragment Shader Ray Generation, Fragment shader ray tracing, Light Program Shader, LightProgram, Ray Tracing Fragment Shader

## Overview
This method generates camera rays for ray tracing by rendering a single quad to the screen, allowing the fragment shader to compute the ray origin and direction for each pixel using interpolated vertex coordinates [S4, S6, unofficial]. It differs from [Camera Ray Generation](7456-camera-ray-generation.md) by performing all ray computation directly in the fragment shader using geometric basis vectors derived from camera parameters, rather than relying on pre-computed camera matrices [S4, S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Window resolution (`iResolution`, `vec2`), camera position (`iRayOrigin`, `vec3`), camera facing direction (`iRayDir`, `vec3`), camera up direction (`iRayUp`, `vec3`), distance to viewing plane (`iPlaneDist`, `float`), and interpolated texture coordinates (`texCoord`, `vec2`) ranging from (0,0) to (1,1) across the quad [S4, unofficial].
*   **Outputs:** A ray (origin and direction) for each pixel, which is then used for intersection testing and shading [S4, unofficial].

**Data Structures:**
*   **Uniforms:** `iResolution`, `iRayOrigin`, `iRayDir`, `iRayUp`, `iPlaneDist` [S4, unofficial].
*   **Varying/Input:** `texCoord` (`vec2`) interpolated from vertex attributes (0,0) to (1,1) [S4, unofficial].

**Steps:**
1.  **Setup Geometry:** Render a single quad (two triangles covering the screen) using a minimal vertex shader that performs no transformations [S4, S6, unofficial].
2.  **Compute Normalized Coordinates:** In the fragment shader, convert the interpolated `texCoord` (range [0,1]) to a normalized device coordinate `p` (range [-1,1]) [S4, unofficial]:
    $$ p = 2.0 \cdot \text{texCoord} - 1.0 $$
3.  **Apply Aspect Ratio:** Scale the x-component of `p` by the aspect ratio to prevent distortion [S4, S6, unofficial]:
    $$ p.x = p.x \cdot \frac{\text{iResolution}.x}{\text{iResolution}.y} $$
4.  **Compute Camera Basis Vectors:** Calculate the camera's right vector (`camSide`) using the cross product of the forward (`iRayDir`) and up (`iRayUp`) vectors [S4, unofficial]:
    $$ \text{camSide} = \text{normalize}(\text{cross}(\text{iRayDir}, \text{iRayUp})) $$
5.  **Calculate Ray Direction:** Compute the ray direction by combining the basis vectors scaled by `p` and the viewing plane distance [S4, unofficial]:
    $$ \text{raydir} = \text{normalize}(p.x \cdot \text{camSide} + p.y \cdot \text{camUp} + \text{iPlaneDist} \cdot \text{iRayDir}) $$
6.  **Set Ray Origin:** The ray origin is the camera position [S4, unofficial]:
    $$ \text{rayorig} = \text{iRayOrigin} $$
7.  **Trace and Shade:** Use the generated ray to perform intersection tests (e.g., sphere tracing) and compute the final color [S4, unofficial]. Apply Lambertian shading with albedo 0.8, light intensity 8.0, light direction vec3(-0.2, 1.0, -0.3), and shadow bias 0.0001 [S2, unofficial].

**Formulas:**
*   Normalized coordinates: $p = 2.0 \cdot \text{texCoord} - 1.0$ [S4, unofficial].
*   Aspect-scaled coordinates: $p.x = p.x \cdot \frac{\text{iResolution}.x}{\text{iResolution}.y}$ [S4, unofficial].
*   Ray direction: $\text{raydir} = \text{normalize}(p.x \cdot \text{camSide} + p.y \cdot \text{camUp} + \text{iPlaneDist} \cdot \text{iRayDir})$ [S4, unofficial].
*   Sphere intersection parameter: $t = \begin{cases} t_1 & \text{if } t_1 < t_2 \land t_1 \ge 0 \\ t_2 & \text{otherwise} \end{cases}$, where $t_1 = -OdotD + \sqrt{\text{base}}$, $t_2 = -OdotD - \sqrt{\text{base}}$, $\text{base} = OdotD^2 - OdotO + \text{radius}^2$, $OdotD = \text{dot}(\text{rayorig} - \text{pos}, \text{raydir})$, and $OdotO = \text{dot}(\text{rayorig} - \text{pos}, \text{rayorig} - \text{pos})$ [S4, unofficial].
*   Lambertian diffuse shading: $L = \frac{\text{albedo}}{\pi} \max(0, \mathbf{n} \cdot -\mathbf{l}) I_{\text{light}}$ [S2, unofficial].

**Parameters:**
*   `iResolution`: Window dimensions in pixels [S4, unofficial].
*   `albedo`: 0.8 [S2, unofficial].
*   `light_intensity`: 8.0 [S2, unofficial].
*   `light_direction`: vec3(-0.2, 1.0, -0.3) [S2, unofficial].
*   `shadow_bias`: 0.0001 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Aspect Ratio Distortion:** Failing to scale the x-coordinate by the aspect ratio (`width/height`) will distort the field of view, making circles appear as ellipses [S6, unofficial].
*   **Camera Basis Orthogonality:** The `camSide` vector is computed via `cross(iRayDir, iRayUp)` [S4, unofficial]. If `iRayUp` is not orthogonal to `iRayDir`, the resulting basis is not orthonormal, leading to skewed rays [G].
*   **Winding Order:** The quad's vertex winding order determines the interpolation direction of `texCoord` [S4, unofficial]. Ensure the quad covers the screen correctly (e.g., vertices at (0,0), (1,0), (1,1), (0,1)) and that the interpolation maps to screen space correctly (bottom-left to top-right) [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ray_direction(tex_coord, resolution, ray_dir, ray_up, plane_dist):
    p = [2.0 * tex_coord[0] - 1.0, 2.0 * tex_coord[1] - 1.0]
    p[0] *= resolution[0] / resolution[1]
    cam_side = normalize(cross(ray_dir, ray_up))
    raydir = normalize([p[0] * cam_side[0] + p[1] * ray_up[0] + plane_dist * ray_dir[0],
                        p[0] * cam_side[1] + p[1] * ray_up[1] + plane_dist * ray_dir[1],
                        p[0] * cam_side[2] + p[1] * ray_up[2] + plane_dist * ray_dir[2]])
    return raydir

def trace_sphere(rayorig, raydir, pos, radius):
    OdotD = dot(rayorig - pos, raydir)
    OdotO = dot(rayorig - pos, rayorig - pos)
    base = OdotD * OdotD - OdotO + radius * radius
    if base >= 0:
        root = math.sqrt(base)
        t1 = -OdotD + root
        t2 = -OdotD - root
        if t1 >= 0 or t2 >= 0:
            t = t1 if (t1 < t2 and t1 >= 0) else t2
            pt = [rayorig[i] + raydir[i] * t for i in range(3)]
            normal = normalize([pt[i] - pos[i] for i in range(3)])
            return {"point": pt, "normal": normal, "t": t, "hit": True}
    return {"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 0.0], "t": -1.0, "hit": False}

def shade_lambertian(hit_point, normal, light_dir, albedo, light_intensity, shadow_bias):
    light_dir_norm = normalize(light_dir)
    diff = max(0.0, dot(normal, [-light_dir_norm[i] for i in range(3)]))
    return (albedo / math.pi) * diff * light_intensity

def main():
    # Inputs from shader uniforms and attributes
    iResolution = [1920.0, 1080.0]
    iRayOrigin = [0.0, 0.0, 5.0]
    iRayDir = [0.0, 0.0, -1.0]
    iRayUp = [0.0, 1.0, 0.0]
    iPlaneDist = 1.0
    texCoord = [0.5, 0.5]
    sphere_pos = [0.0, 0.0, 0.0]
    sphere_radius = 1.0

    rayorig = iRayOrigin
    raydir = compute_ray_direction(texCoord, iResolution, iRayDir, iRayUp, iPlaneDist)
    hit = trace_sphere(rayorig, raydir, sphere_pos, sphere_radius)
    if hit["hit"]:
        light_dir = [-0.2, 1.0, -0.3]
        color = shade_lambertian(hit["point"], hit["normal"], light_dir, 0.8, 8.0, 0.0001)
    else:
        color = [0.0, 0.0, 0.0]
    fragColor = [color[0], color[1], color[2], 1.0]
```

## Subtopics

### Depth Main Shader
A depth-pass shader that generates a ray, offsets it by a pre-computed depth, and runs a raytracer to compute depth values [S7, unofficial]. It generates a camera ray $r = camera()$, offsets the ray origin by $r.p += r.v \times getDepth()$, and runs the raytracer to output depth $out\_depth = raytrace(r, stepsize, stepcount)$ [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Simple to implement, leverages GPU interpolation, minimal geometry overhead [S4, S6, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
This technique is a fundamental approach to GPU ray tracing, popularized by educational resources and demos [S4, S6, unofficial]. It allows developers to implement ray tracing in the fragment shader without complex vertex transformations [S4, S6, unofficial].

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] mxbrt/svo, https://github.com/mxbrt/svo, fetched 2026-10-26 (unofficial)
[S3] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S4] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1819/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S5] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
[S6] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S7] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
