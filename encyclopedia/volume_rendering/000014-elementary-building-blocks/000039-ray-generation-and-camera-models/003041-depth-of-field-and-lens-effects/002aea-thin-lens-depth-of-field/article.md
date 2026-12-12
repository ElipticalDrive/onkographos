# Thin Lens Depth of Field

Also called: Concentric Disk Sampling for DOF, Thin Lens Camera, Thin Lens Camera Model

## Overview
The Thin Lens Depth of Field method simulates optical blur (bokeh) by modeling a camera with a finite aperture, where rays originate from random points on a lens disk rather than a single pinhole [S1, unofficial][S2, unofficial][S3, unofficial]. It differs from the pinhole camera by introducing defocus blur for objects outside the focal plane, while remaining simpler than thick-lens models that account for lens thickness and principal planes [S2, unofficial].

## How it works
**Inputs:** Camera position ($P$), orientation basis vectors (right $\mathbf{r}$, up $\mathbf{u}$, forward $\mathbf{f}$), aperture diameter ($A$), focus distance ($d_f$), and pixel coordinates $(u, v)$ within the normalized device coordinate (NDC) range $[-1, 1]$ [S3, unofficial].
**Outputs:** A ray defined by origin $O$ and direction $D$ [S3, unofficial].

**Data Structures:**
*   `Ray`: Struct containing `origin` (vec3) and `direction` (vec3).
*   `random_in_unit_disk()`: Returns a uniformly distributed point $(x, y)$ in the unit disk ($x^2 + y^2 \le 1$) [G].

**Steps:**
1.  **Compute Base Ray Direction:** Calculate the direction from the camera center through the pixel center in NDC space [S3, unofficial].
    $$ \mathbf{d}_{base} = \text{normalize}(\mathbf{f} + u \cdot \frac{W}{2} \cdot \mathbf{r} + v \cdot \frac{H}{2} \cdot \mathbf{u}) $$
    where $W$ and $H$ are viewport scaling factors applied to the NDC coordinates [S3, unofficial].
2.  **Sample Aperture:** Generate a random offset on the lens disk. The radius of the sampled disk is $A/2$ [S3, unofficial].
    $$ \text{disk} = \frac{A}{2} \cdot \text{random\_in\_unit\_disk}() $$
    Let $\text{disk} = (d_x, d_y)$ [S3, unofficial].
3.  **Compute Lens Origin:** Shift the ray origin from the camera center by the sampled disk offset projected onto the camera's local basis [S3, unofficial].
    $$ O = P + d_x \cdot \mathbf{r} + d_y \cdot \mathbf{u} $$
    [S3, unofficial].
4.  **Compute Focus Point:** Determine the point in world space that lies on the focal plane along the base ray direction [S3, unofficial].
    $$ F = P + d_f \cdot \text{normalize}(\mathbf{d}_{base}) $$
    [S3, unofficial].
5.  **Compute Ray Direction:** The ray direction points from the shifted origin $O$ to the focus point $F$ [S3, unofficial].
    $$ D = \text{normalize}(F - O) $$
    [S3, unofficial].
6.  **Return Ray:** Return $\text{Ray}(O, D)$ [S3, unofficial].

**Parameters:**
*   `aperture`: Lens diameter. Larger values increase the blur radius for out-of-focus objects [S3, unofficial].
*   `focus_distance`: Distance from the camera position to the focal plane. Objects at this distance are sharp [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0:
        return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def random_in_unit_disk():
    while True:
        x = random.uniform(-1.0, 1.0)
        y = random.uniform(-1.0, 1.0)
        if x*x + y*y <= 1.0:
            return (x, y)

def generate_thin_lens_ray(position, right, up, forward, aperture, focus_distance, u, v, viewport_width, viewport_height):
    # 1. Compute base ray direction from NDC coordinates
    ndc_x = u
    ndc_y = v
    ray_dir_base = normalize((
        forward[0] + ndc_x * (viewport_width / 2.0) * right[0] + ndc_y * (viewport_height / 2.0) * up[0],
        forward[1] + ndc_x * (viewport_width / 2.0) * right[1] + ndc_y * (viewport_height / 2.0) * up[1],
        forward[2] + ndc_x * (viewport_width / 2.0) * right[2] + ndc_y * (viewport_height / 2.0) * up[2]
    ))

    # 2. Sample aperture using concentric disk sampling
    disk_sample = random_in_unit_disk()
    disk = (aperture * 0.5 * disk_sample[0], aperture * 0.5 * disk_sample[1])

    # 3. Compute new lens origin
    lens_origin = (
        position[0] + disk[0] * right[0] + disk[1] * up[0],
        position[1] + disk[0] * right[1] + disk[1] * up[1],
        position[2] + disk[0] * right[2] + disk[1] * up[2]
    )

    # 4. Compute focus point
    focus_point = (
        position[0] + focus_distance * ray_dir_base[0],
        position[1] + focus_distance * ray_dir_base[1],
        position[2] + focus_distance * ray_dir_base[2]
    )

    # 5. Compute new ray direction
    direction = normalize((
        focus_point[0] - lens_origin[0],
        focus_point[1] - lens_origin[1],
        focus_point[2] - lens_origin[2]
    ))

    # 6. Return ray
    return Ray(lens_origin, direction)
```

**Edge Cases and Pitfalls:**
*   **Precision:** If `aperture` is very large relative to `focus_distance`, the ray direction calculation may suffer from precision loss if $O$ and $F$ are far apart [G].
*   **Boundary Conditions:** If `focus_distance` is 0, the focus point coincides with the camera position, resulting in undefined ray directions for non-zero aperture samples [G].

## Subtopics

### [Polygonal Bokeh via Thin Lens Aperture](5576-polygonal-bokeh-via-thin-lens-aperture.md)
Polygonal Bokeh via Thin Lens Aperture renders depth-of-field effects where out-of-focus highlights appear as regular polygons defined by $N$ camera blades, rather than circles. It differs from its parent [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md) by replacing concentric disk sampling with area-uniform sampling of a rotated $N$-sided polygon. While describes a general scatter-based bokeh rendering technique using kernel weighting, it does not explicitly implement the polygonal aperture shape, focusing instead on the blur radius calculation and kernel weighting.

## Operating characteristics
Not given in the sources.

## Background
The thin lens model is a standard approximation in computer graphics for simulating depth of field [G]. It ignores the optical effects caused by lens thickness, focusing instead on the aperture and focal plane to create the circle of confusion effect [S2, unofficial]. The method uses concentric disk sampling for aperture sampling [S1, unofficial][S3, unofficial].

## Sources
[S1] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S2] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S3] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
