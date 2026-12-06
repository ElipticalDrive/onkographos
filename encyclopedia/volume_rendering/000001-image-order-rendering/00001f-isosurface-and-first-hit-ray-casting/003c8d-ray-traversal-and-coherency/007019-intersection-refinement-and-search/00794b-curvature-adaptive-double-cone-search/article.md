# Curvature-Adaptive Double Cone Search

Also called: Double cone interface search, Search-angle based ray casting

## Overview
A method to locate a corresponding interface point in a volumetric dataset for each surface point on a CAD model by defining a search region (double cone) based on local surface curvature [S1, unofficial]. It differs from standard ray casting by using the geometric properties of the source mesh (CAD) to adaptively constrain the search space, ensuring that the volumetric interface found is spatially and topologically consistent with the high-curvature features of the model [S1, unofficial].

## How it works
**Inputs:**
- A triangular mesh representing a CAD model [S1, unofficial].
- A volumetric dataset (e.g., 3DCT) with scalar density values [S1, unofficial].
- A user-specified gradient threshold $\tau_g$ [S1, unofficial].
- Ray sampling step size $h$ (distance between consecutive samples along a ray) [G].

**Outputs:**
- For each surface point on the CAD model:
  - The spatial location of the corresponding interface point in the volume [S1, unofficial].
  - The nappe identifier (inside or outside relative to the CAD surface) [S1, unofficial].
  - The gradient magnitude at the interface point [S1, unofficial].

**Data Structures:**
- **Surface Point:** Contains position $\mathbf{p}$, facet normal $\mathbf{n}_f$, and vertex normals $\{\mathbf{n}_{v1}, \mathbf{n}_{v2}, \mathbf{n}_{v3}\}$ [S1, unofficial].
- **Search Cone:** Defined by apex $\mathbf{p}$, axis $\mathbf{n}_f$, and half-angle $\alpha$ [S1, unofficial].
- **Ray:** Defined by origin $\mathbf{p}$ and direction $\mathbf{d}$ [G].
- **Density Profile:** Array of scalar values sampled along the ray [S1, unofficial].

**Steps:**

1.  **Evaluate Local Curvature (Search-Angle):**
    For each triangle in the CAD model:
    a. Compute the facet normal $\mathbf{n}_f$ (normalized cross product of edge vectors) [S1, unofficial].
    b. Retrieve the three vertex normals $\mathbf{n}_{v1}, \mathbf{n}_{v2}, \mathbf{n}_{v3}$ (normalized) [S1, unofficial].
    c. Compute the angle $\theta_i$ between $\mathbf{n}_f$ and each vertex normal $\mathbf{n}_{vi}$:
       $$ \theta_i = \arccos(\mathbf{n}_f \cdot \mathbf{n}_{vi}) $$
    d. Determine the **search-angle** $\alpha$:
       $$ \alpha = \max(\theta_1, \theta_2, \theta_3) $$
       [S1, unofficial]

2.  **Construct Double Cone:**
    a. Place the apex of the double cone at the surface point $\mathbf{p}$ [S1, unofficial].
    b. Orient the axis of the double cone along the facet normal $\mathbf{n}_f$ [S1, unofficial].
    c. Set the opening angle of the double cone to $2\alpha$ [S1, unofficial].
    d. Define two nappes: the "outside" nappe (in the direction of $\mathbf{n}_f$) and the "inside" nappe (opposite to $\mathbf{n}_f$) [S1, unofficial].

3.  **Distribute Rays:**
    a. Distribute rays originating from $\mathbf{p}$ towards the two bases of the double cone [S1, unofficial].
    b. Arrange ray directions in concentric circles within the base of the cone [S1, unofficial].
    c. Maintain nearly constant ray density by increasing the number of rays in outer circles compared to inner circles [S1, unofficial].

4.  **Sample Density Profiles:**
    For each ray $\mathbf{r}$:
    a. Traverse the volumetric dataset along $\mathbf{r}$ [S1, unofficial].
    b. Sample the scalar field values to create a 1D density profile $D(t)$ [S1, unofficial].

5.  **Noise Reduction:**
    Apply a median filter to the density profile $D(t)$ to reduce noise [S1, unofficial].

6.  **Identify Interface Point:**
    a. Compute the first derivative of the filtered density profile, $D'(t)$ [S1, unofficial].
    b. Identify candidate points where $|D'(t)| > \tau_g$ [S1, unofficial].
    c. Select the first peak or valley where the absolute value of the first derivative exceeds $\tau_g$ [S1, unofficial]. This position is the candidate interface point $t_{cand}$ [S1, unofficial].

7.  **Select Best Interface:**
    a. Collect all candidate interface points from all rays [S1, unofficial].
    b. Select the point with the minimum Euclidean distance to the apex $\mathbf{p}$ [S1, unofficial].
    c. Store the position, the nappe (determined by the sign of $\mathbf{d} \cdot \mathbf{n}_f$), and the gradient magnitude [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def norm(a): return math.sqrt(dot(a, a))
def normalize(a): n = norm(a); return (a[0]/n, a[1]/n, a[2]/n)

def curvature_adaptive_double_cone_search(cad_mesh, volume_data, gradient_threshold, ray_step=1.0):
    results = []
    for triangle in cad_mesh:
        v0, v1, v2 = triangle.vertices
        n_f = normalize(cross((v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]),
                              (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])))
        n_v1, n_v2, n_v3 = triangle.vertex_normals

        theta1 = math.acos(max(-1.0, min(1.0, dot(n_f, n_v1))))
        theta2 = math.acos(max(-1.0, min(1.0, dot(n_f, n_v2))))
        theta3 = math.acos(max(-1.0, min(1.0, dot(n_f, n_v3))))
        alpha = max(theta1, theta2, theta3)

        surface_point = triangle.centroid
        ray_directions = []
        num_rings = 5
        rays_per_ring = [3, 6, 9, 12, 15]
        for ring_idx, count in enumerate(rays_per_ring):
            angle = (ring_idx + 1) * alpha / num_rings
            sin_a, cos_a = math.sin(angle), math.cos(angle)
            for i in range(count):
                phi = 2 * math.pi * i / count
                sin_p, cos_p = math.sin(phi), math.cos(phi)
                local_dir = (sin_a * cos_p, sin_a * sin_p, cos_a)
                # Align local_dir with n_f
                if abs(n_f[2]) < 0.999:
                    u = normalize(cross((0,0,1), n_f))
                    w = cross(n_f, u)
                else:
                    u, w = (1,0,0), (0,1,0)
                dir_world = (local_dir[0]*u[0]+local_dir[1]*w[0]+local_dir[2]*n_f[0],
                             local_dir[0]*u[1]+local_dir[1]*w[1]+local_dir[2]*n_f[1],
                             local_dir[0]*u[2]+local_dir[1]*w[2]+local_dir[2]*n_f[2])
                dir_world = normalize(dir_world)
                ray_directions.append(dir_world)
                ray_directions.append((-dir_world[0], -dir_world[1], -dir_world[2]))

        best_candidate = None
        min_dist = float('inf')

        for direction in ray_directions:
            profile = []
            t = 0.0
            while t < 100.0:
                pos = (surface_point[0]+direction[0]*t, surface_point[1]+direction[1]*t, surface_point[2]+direction[2]*t)
                profile.append(volume_data[pos[0]][pos[1]][pos[2]])
                t += ray_step

            # Median filter
            window = 3
            filtered = [max(0, min(len(profile)-1, i)) for i in range(len(profile))]
            filtered = [sorted(profile[max(0, i-window//2):min(len(profile), i+window//2+1)])[window//2] for i in range(len(profile))]

            # First derivative
            first_deriv = [(filtered[i+1]-filtered[i-1])/(2*ray_step) for i in range(1, len(filtered)-1)]

            # Find interface
            interface_t = None
            for i in range(1, len(first_deriv)-1):
                if abs(first_deriv[i]) > gradient_threshold:
                    is_peak = first_deriv[i] > first_deriv[i-1] and first_deriv[i] > first_deriv[i+1]
                    is_valley = first_deriv[i] < first_deriv[i-1] and first_deriv[i] < first_deriv[i+1]
                    if is_peak or is_valley:
                        interface_t = (i+1) * ray_step
                        break

            if interface_t is not None:
                candidate_pos = (surface_point[0]+direction[0]*interface_t, surface_point[1]+direction[1]*interface_t, surface_point[2]+direction[2]*interface_t)
                dist = norm((candidate_pos[0]-surface_point[0], candidate_pos[1]-surface_point[1], candidate_pos[2]-surface_point[2]))
                nappe = "outside" if dot(direction, n_f) > 0 else "inside"

                if dist < min_dist:
                    min_dist = dist
                    best_candidate = {"position": candidate_pos, "nappe": nappe, "gradient": abs(first_deriv[i])}
        if best_candidate:
            results.append(best_candidate)
    return results
```

**Parameters:**
- **Gradient Threshold ($\tau_g$):** A user-specified threshold for gradient magnitude. Locations with gradient magnitude below this are not considered interface points to filter out small changes [S1, unofficial]. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
- **High Curvature:** In areas of high curvature, the search-angle $\alpha$ will be large, resulting in a wider double cone. This increases the search space and computational cost [S1, unofficial].
- **Planar Areas:** In planar areas, $\alpha$ approaches zero, narrowing the search space [S1, unofficial].
- **Noise:** Without median filtering, noise in the volume data can lead to false interface detections [S1, unofficial].

## Subtopics

### [Distance Analysis with Uncertainty](24201-distance-analysis-with-uncertainty.md)
Visualizes Euclidean deviation between CAD and volume by incorporating local uncertainty metrics. Builds on this method by utilizing the nappe information and search geometry established during the intersection refinement phase.

## Operating characteristics
- **Time Complexity:** Proportional to the number of surface points on the CAD model multiplied by the number of rays per point and the length of the ray traversal [G]. The number of rays is adaptive based on curvature, leading to higher cost in high-curvature regions [G].
- **Memory Complexity:** Linear with respect to the size of the volumetric dataset for storage, plus linear with respect to the number of surface points for storing results [G].
- **Strengths:** Adapts to local geometry, ensuring accurate interface detection even in complex curved regions. Robust to noise via median filtering [G].
- **Limitations:** Computationally intensive due to the need to traverse multiple rays per surface point. Requires a well-defined CAD model with normals [G].
- **When to Use:** When precise correspondence between a CAD model and a volumetric dataset is required, especially for features with significant curvature [G].
- **When Not to Use:** For real-time applications where performance is critical, or when the CAD model lacks accurate normal information [G].

## Background
Originated in the context of feature-centric volume visualization, specifically for comparing CAD models with volumetric datasets like 3DCT [S1, unofficial]. The method was developed to address the challenge of finding corresponding points in noisy volumetric data that align with specific geometric features of a CAD model [S1, unofficial].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
