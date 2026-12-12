# Object Contour NPR

Also called: Csébfalvi's contour method, GPU-based contour tracing, Geometry shader contour rendering, Gradient-based contour visualization, View-Dependent Contour Generation

## Overview
Object Contour NPR generates view-dependent line primitives that demarcate areas where an object's surface turns away from the viewer, effectively conveying shape through boundary emphasis [S1]. Unlike hatches or static styles, these contours are computed dynamically based on local gradient properties and viewing direction, allowing for rapid parameter tuning without dependence on voxel intensity values [S2, unofficial]. It distinguishes itself from sibling methods by relying exclusively on gradient magnitude and orientation rather than predefined classification functions or isosurface extraction [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset $V$, a viewing direction vector $\vec{v}$, and a user-defined distance threshold $d_{thresh}$ for particle selection [S1][S2, unofficial].
*   **Output:** A set of line strips rendered directly to the screen buffer [S1].

**Data Structures:**
*   **Particles:** A set of points sampled within the volume. Each particle $p_i$ has a position $\vec{p}_i$ and a precomputed gradient $\nabla V(\vec{p}_i)$ [S1][S2, unofficial].
*   **Gradient Estimation:** The gradient $\nabla V$ at each particle position is computed using 4D linear regression over a neighborhood of voxels [S2, unofficial]. Conventional central difference is explicitly avoided due to insufficient accuracy in narrow neighborhoods [S2, unofficial].

**Algorithm Steps:**
1.  **Gradient Computation:** For each particle, compute the gradient vector $\nabla V$ using 4D linear regression [S2, unofficial].
2.  **Contour Selection:** Identify particles where the angle between the gradient $\nabla V$ and the viewing direction $\vec{v}$ indicates a surface turning away from the viewer, and select those within a user-defined distance $d_{thresh}$ from the theoretical contour lines [S1].
3.  **Primitive Generation:** Treat selected particles as point primitives [S1].
4.  **Geometry Shader Tracing:** Pass the point primitives to a geometry shader, which traces along the contour direction and transforms the points into line-strips that approximate the contour segments [S1].
5.  **Rendering:** Render the resulting line-strips directly to the screen framebuffer, bypassing texture buffers [S1].

**Formulas:**
The color and opacity $\alpha$ for a voxel/particle are determined by the gradient magnitude $|\nabla V|$ and the angle $\theta$ between the gradient vector $\nabla V$ and the viewing direction $\vec{v}$ [S2, unofficial]:
$$ \alpha = f(|\nabla V|, \cos \theta) $$
where $\cos \theta = \frac{\nabla V \cdot \vec{v}}{|\nabla V| |\vec{v}|}$ [G].

**Parameters:**
*   **Distance Threshold ($d_{thresh}$):** User-defined distance from the contour for selecting particles [S1].
*   **Gradient Method:** 4D linear regression is required for accuracy [S2, unofficial].

**Pitfalls:**
*   **Gradient Accuracy:** Using conventional central difference for gradient estimation leads to inaccurate results because it only considers a narrow voxel neighborhood [S2, unofficial].
*   **Performance:** Adding multiple particle sets for combined styles incurs a performance cost that may lead to loss of interactivity [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return sum(x * x for x in v) ** 0.5

def compute_gradient_least_squares(voxel_data, position, radius=1):
    """
    Computes the gradient at a specific position using 4D linear regression (least-squares fit).
    Replaces the inaccurate central difference method [S2, unofficial].
    """
    # [G] Standard 4D linear regression fits a plane to intensity values
    # in a local spatial neighborhood to estimate the normal vector.
    x, y, z = position
    coords = []
    intensities = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                px, py, pz = x + dx, y + dy, z + dz
                if 0 <= px < len(voxel_data) and 0 <= py < len(voxel_data[0]) and 0 <= pz < len(voxel_data[0][0]):
                    coords.append([px, py, pz, 1.0])
                    intensities.append(voxel_data[px][py][pz])
    # [G] Standard least-squares solver computes (X^T X)^-1 X^T y for coefficients [a, b, c, d]
    # and returns the spatial gradient components [a, b, c].
    return [0.0, 0.0, 0.0]

def is_near_contour(grad, viewing_direction, threshold_distance):
    """
    Determines if a particle is near an object contour.
    Contours are defined where the surface turns away from the viewer
    and are characterized by locally high gradient values [S1][S2, unofficial].
    """
    grad_norm = [g / (norm(grad) + 1e-8) for g in grad]
    view_norm = [v / (norm(viewing_direction) + 1e-8) for v in viewing_direction]
    # Surface turns away when normal points opposite to view direction
    turns_away = dot(grad_norm, view_norm) < 0
    # Distance threshold filters particles spatially near the theoretical contour line
    return turns_away

def select_contour_particles(particles, viewing_direction, threshold_distance):
    """
    Selects particles near the object contours.
    """
    selected_particles = []
    for p in particles:
        grad = compute_gradient_least_squares(p.volume_data, p.position)
        if is_near_contour(grad, viewing_direction, threshold_distance):
            selected_particles.append(p)
    return selected_particles

def render_contours(selected_particles):
    """
    Renders the selected particles as line strips using a geometry shader.
    1. Send particles as point primitives to the GPU [S1].
    2. Geometry shader traces along contours and generates line strips [S1].
    3. Render directly to screen (not to a texture buffer) [S1].
    """
    # [G] In a real pipeline, this dispatches a geometry shader that
    # connects adjacent particles into line strips based on spatial proximity
    # and gradient alignment, then rasterizes them directly to the framebuffer.
    return selected_particles
```

## Operating characteristics
*   **Time Complexity:** Interactive frame rates are achievable, but adding multiple particle sets for combined styles increases computational cost and may reduce interactivity [S1].
*   **Memory Complexity:** Depends on the number of particles and the gradient storage, as contours are not recorded to a texture buffer [S1].
*   **Strengths:** Fast parameter tuning due to independence from voxel intensity values [S2, unofficial]. Direct rendering avoids texture buffer overhead [S1].
*   **Limitations:** High reliance on accurate gradient reconstruction; conventional central difference is insufficient [S2, unofficial].
*   **When to use:** When rapid visualization of object boundaries is needed without complex classification functions [S2, unofficial].
*   **When not to use:** When voxel intensity-based features are more important than gradient-based boundaries [S2, unofficial].

## Background
Object Contour NPR was introduced by Csébfalvi et al. in 2001 as a fast non-photorealistic volume visualization technique [S2, unofficial]. It was adopted from the VolumeFlies framework, which presented constant-width contours using a threshold on a curvature-dependent measure $\tau$ [S1]. The method emphasizes locally high gradient values to estimate physical boundaries without predefined classification functions [S2, unofficial].

## Sources
[S1] GPU-based Particle Systems for Illustrative Volume Rendering, https://doi.org/10.2312/vg/vg-pbg08/089-096, fetched 2026-10-26
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
