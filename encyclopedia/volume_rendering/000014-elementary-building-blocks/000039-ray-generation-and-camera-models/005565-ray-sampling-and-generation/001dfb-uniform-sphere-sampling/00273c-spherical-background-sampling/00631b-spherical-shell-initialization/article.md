# Spherical Shell Initialization

Also called: Outer Spherical Shell Initialization

## Overview
Spherical Shell Initialization represents the scene background as a volumetric shell between two concentric spheres, addressing the unreliability of sparse point clouds in distant regions [S1].

## How it works
**Inputs:**
*   $O$: Center of the spherical shell, typically the scene centroid [S1].
*   $R_i$: Inner radius, representing the foreground-background separation threshold [S1].
*   $R_o$: Outer radius, denoting the maximum scene limit [S1].
*   Metric distance maps: Spatial fields providing the distance from $O$ to the nearest surface along a given direction [S1].
*   Input images: RGB images used for color averaging [S1].
*   Tessellation grid: Vertices of a finely tessellated geodesic dome centered at $O$ [S1].

**Outputs:**
*   A set of background points positioned within the shell $[R_i, R_o]$ [S1].
*   Initial view-independent color components for each point [S1].

**Data Structures:**
*   **Point Cloud:** A list of points $P = \{p_1, ..., p_N\}$, where each point $p_i$ stores a position vector $\mathbf{p}_i$ and a color vector $\mathbf{c}_i$ [G].
*   **Distance Map:** A spatial field providing the metric distance from the center $O$ to the nearest surface for any given direction [G].

**Parameters:**
*   $R_i$: Threshold for foreground-background separation [S1].
*   $R_o$: Empirically set to 10 times the diameter of the navigation area, approximated by the maximum distance between estimated camera positions [S1].

**Algorithm Steps:**
1.  **Generate Base Geometry:** Place initial points at the vertices of a finely tessellated geodesic dome centered at $O$ [S1].
2.  **Determine Radial Distance:** For each point, calculate its distance $d$ from the center $O$ using the metric distance maps [S1].
3.  **Clamp or Randomize Radius:** If $d > R_o$, set the radial coordinate precisely to $R_o$ to represent features at infinity (e.g., sky or mountains) [S1]. If $d < R_o$, set the radial coordinate to a random value sampled uniformly from the range $[R_i, R_o]$ [S1].
4.  **Initialize Color:** Assign each point an initial view-independent color equal to the average of the RGB values found in the intersection of the corresponding ray (from $O$ through the point's angular position) and the input images [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_spherical_shell(O, R_i, R_o, distance_map, images, dome_vertices):
    """
    Initialize background points in a spherical shell.
    
    Args:
        O: Center of the shell (vector).
        R_i: Inner radius (scalar).
        R_o: Outer radius (scalar).
        distance_map: Function returning metric distance from O along a direction.
        images: List of input RGB images with camera intrinsics/extrinsics.
        dome_vertices: Array of unit vectors representing the geodesic dome tessellation.
        
    Returns:
        points: List of initialized background points with position and color.
    """
    points = []
    
    for vertex in dome_vertices:
        direction = vertex  # Unit vector from center O
        d = distance_map(O, direction)
        
        if d > R_o:
            r = R_o
        else:
            r = random.uniform(R_i, R_o)
            
        position = O + direction * r
        color = compute_average_color(O, direction, images)
        points.append({'position': position, 'color': color})
        
    return points

def compute_average_color(origin, direction, images):
    colors = []
    for img in images:
        u, v = project_ray_to_image(origin, direction, img.K, img.R, img.t, img.width, img.height)
        if is_valid_pixel(u, v, img.width, img.height):
            colors.append(img.get_rgb(u, v))
            
    if not colors:
        return [0.0, 0.0, 0.0]
        
    return [sum(c[0] for c in colors)/len(colors),
            sum(c[1] for c in colors)/len(colors),
            sum(c[2] for c in colors)/len(colors)]

def project_ray_to_image(origin, direction, K, R, t, width, height):
    # Transform ray to camera coordinates
    ray_dir_cam = R @ direction
    ray_orig_cam = R @ (origin - t)
    # Intersect ray with image plane at z=1
    if abs(ray_dir_cam[2]) < 1e-6:
        return -1, -1
    t_intersect = -ray_orig_cam[2] / ray_dir_cam[2]
    point_cam = ray_orig_cam + t_intersect * ray_dir_cam
    uv = K @ point_cam
    return uv[0]/uv[2], uv[1]/uv[2]

def is_valid_pixel(u, v, width, height):
    return 0 <= u < width and 0 <= v < height
```

**Edge Cases and Pitfalls:**
*   **Precision:** The random sampling in $[R_i, R_o]$ for $d < R_o$ introduces stochasticity. Using the exact depth $d$ directly was tested but found not to improve convergence in the outer shell [S1].
*   **Boundary Conditions:** Points with $d > R_o$ are clamped to $R_o$, creating a dense layer at the outer boundary for distant features [S1].

## Subtopics

### Background Sphere Modeling
A technique to model the background using a single sphere covering the entire scene, primarily used in point cloud-guided NeRF models like NeuralEditor to prevent the growth of erroneous points in incomplete background masks [S2]. Unlike the shell which has thickness $[R_i, R_o]$, this method uses the sphere as a direct representation of the background, avoiding the need to grow new points for background regions [S2]. It is chosen when the primary issue is "growing wrong points" due to mask inaccuracies rather than initializing a volumetric background shell [S2].

## Operating characteristics
*   **Complexity:** Initialization is $O(N)$ where $N$ is the number of dome vertices. Color averaging requires ray-image intersections, scaling with the number of input images [S1].
*   **Performance:** The method replaces unreliable sparse COLMAP points in distant regions, improving reconstruction stability for outdoor scenes [S1].
*   **Strengths:** Prevents artifacts from incomplete background masks; provides a bounded parallax limit via $R_o$ [S1].
*   **Limitations:** $R_o$ is empirical and scene-dependent; random radial placement may not perfectly align with actual geometry, though convergence is not significantly harmed [S1].
*   **Use Case:** Outdoor Gaussian reconstruction where background points are sparse or noisy [S1].

## Background
Originated in "EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking" (Pintani et al., 2026) [S1]. The method was developed to address the limitations of sparse point clouds (e.g., from COLMAP) in distant regions of outdoor scenes [S1]. A related concept, "Background Sphere Modeling," was introduced in "NeuralEditor" (2023) to solve similar issues in NeRFs by preventing erroneous point growth [S2].

## Sources
[S1] EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking, https://doi.org/10.1007/s00371-026-04593-w, fetched 2026-10-29
[S2] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
