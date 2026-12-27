# Iso-Surface Ray-Casting

Also called: Shaded iso-surface rendering

## Overview
Iso-Surface Ray-Casting is a hardware-accelerated technique for rendering illuminated isosurfaces within the GPU-based ray-casting framework [S1, unofficial][S2, unofficial]. It solves the problem of efficiently shading opaque surfaces by performing a back-to-front traversal to identify the closest intersection with a scalar threshold, followed by gradient-based lighting [S1, unofficial][S2, unofficial]. It sets itself apart from standard volume ray-casting by terminating rays at the first surface hit with opacity 1 rather than accumulating transmittance, and from surface extraction methods by avoiding explicit mesh generation [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D scalar volume texture, 3D gradient texture, scalar threshold, ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, step size $s$, and number of steps per pass $M$ [S2, unofficial].
*   **Output:** Final color $\mathbf{C}$ with opacity 1 for the closest surface intersection, or background color if no surface is hit [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **3D Scalar Texture:** Stores field values $\phi(\mathbf{x})$ for threshold testing [S2, unofficial].
*   **3D Gradient Texture:** Stores gradient information for surface lighting [S2, unofficial].
*   **Temporary Variable:** Stores the 3D position of the closest hit [S2, unofficial].
*   **Z-Buffer:** Used for early ray termination via hardware depth testing [S1, unofficial].

**Steps:**
1.  **Ray Setup (Passes 1-2):** Determine ray origins and directions by rendering front and back faces of the volume bounding box to compute ray parameters in texture space [S1, unofficial].
2.  **Traversal Passes (Passes 3 to N):** Perform $M$ steps along the ray per pass [S2, unofficial]. Traverse back-to-front within each pass (from the far end of the segment to the near end) [S2, unofficial]. For each step, fetch the scalar value from the 3D texture [S2, unofficial]. If the value is greater than or equal to the threshold, store the current position $r(t)$ in a temporary variable [S2, unofficial]. The back-to-front order ensures that only the closest intersection to the viewpoint is kept [S2, unofficial].
3.  **Z-Buffer Termination:** Render front faces of the volume bounding box and issue raster positions with each vertex [S1, unofficial]. Read accumulated opacity and write $z_{\text{far}}$ if opacity exceeds a threshold, else write $z_{\text{near}}$ [S1, unofficial]. Exploit early Z-test (`GL_GREATER`) to discard fragments occluded by previously rendered surfaces [S1, unofficial]. Blend with zero opacity to preserve color [S1, unofficial].
4.  **Lighting and Output:** Check if the temporary variable has been altered from its initial value [S1, unofficial]. Lookup the 3D gradient texture and perform surface lighting [S2, unofficial]. Assign opacity 1 to terminate the ray [S1, unofficial]. Render the final color with illumination [S2, unofficial].

**Parameters:**
*   $\phi_{\text{iso}}$: Scalar threshold. Not given in the sources.
*   $M$: Steps per pass. Not given in the sources.
*   $s$: Step size. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Conditional Execution:** Fragment shaders do not support conditional execution of expressions on older hardware (e.g., Pixel Shader 2.0) [S2, unofficial]. Gradient reconstruction and illumination are always performed even if no surface is hit, though only once every $M$ steps [S2, unofficial].
*   **Transparent/Dense Data:** For highly transparent or dense datasets where each ray needs to be traversed until it exits the volume, no performance gain is expected due to overhead from empty-space skipping and intermediate passes [S2, unofficial].
*   **Precision:** Back-to-front traversal ensures the closest hit is kept, but precision depends on step size and texture interpolation [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s): return self.__mul__(s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5

def normalize(v):
    l = v.length()
    return Vec3(v.x/l, v.y/l, v.z/l) if l > 0 else Vec3(0,0,0)

def iso_surface_ray_casting(ray_origin, ray_direction, volume_texture, gradient_texture, threshold, steps_per_pass, num_passes, t_near, t_far):
    hit_pos = None
    hit_found = False
    ray_len = t_far - t_near
    step_t = ray_len / (num_passes * steps_per_pass)
    
    for pass_idx in range(num_passes):
        seg_start_t = t_near + pass_idx * steps_per_pass * step_t
        seg_end_t = seg_start_t + steps_per_pass * step_t
        for step in range(steps_per_pass - 1, -1, -1):
            t = seg_end_t - step * step_t
            sample_pos = ray_origin + ray_direction * t
            phi = volume_texture.sample(sample_pos)
            if phi >= threshold:
                hit_pos = sample_pos
                hit_found = True
                break
        if hit_found:
            break
            
    gradient = gradient_texture.sample(hit_pos if hit_found else ray_origin)
    normal = normalize(gradient)
    light_dir = Vec3(0.5, 1.0, 0.3)
    diffuse = max(normal.dot(light_dir), 0.0)
    color = volume_texture.sample(hit_pos if hit_found else ray_origin) * diffuse
    opacity = 1.0 if hit_found else 0.0
    return color, opacity
```

## Subtopics

### [Particle-based Iso-surface Ray Casting](18567-particle-based-iso-surface-ray-casting.md)
This method renders fluid surfaces directly by extracting an iso-surface from a scalar field $\phi$ defined by particle data. It evaluates an arbitrary field quantity $\phi(\mathbf{x}): \mathbb{R}^3 \to \mathbb{R}$ along rays to find intersections with a specified iso-value $\phi_{\text{iso}}$.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Early ray termination reduces average case complexity for opaque surfaces [S2, unofficial].
*   **Memory Complexity:** Requires storage for 3D volume texture and 3D gradient texture [S1, unofficial][S2, unofficial].
*   **Performance:** RC-β (with empty-space skipping) achieved 13.6 fps for the Engine dataset (256^2 * 128) on a 512^2 viewport, compared to 6.3 fps for standard RC and 10.4 fps for SBVR [S2, unofficial].
*   **Strengths:** Efficient for opaque surfaces; avoids explicit mesh generation; leverages hardware Z-buffering [S1, unofficial][S2, unofficial].
*   **Limitations:** Overhead for transparent/dense datasets; conditional execution limitations on older hardware [S2, unofficial].
*   **When to Use:** Rendering opaque isosurfaces with lighting requirements [S1, unofficial][S2, unofficial].
*   **When Not to Use:** Highly transparent or dense datasets where full traversal is required [S2, unofficial].

## Background
Iso-Surface Ray-Casting was developed as part of the hardware-based volume ray-casting framework by Manfred Weiler and the VIS Group at the University of Stuttgart [S1, unofficial]. It was presented in the tutorial "Programming Graphics Hardware" and further detailed in the paper "Acceleration Techniques for GPU-based Volume Rendering" [S1, unofficial][S2, unofficial]. The method leverages the programmable pixel shader pipeline (e.g., DirectX 9, Pixel Shader 2.0) to perform ray traversal and shading in a single pass per segment [S2, unofficial].

## Sources
[S1] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S2] [PDF] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
