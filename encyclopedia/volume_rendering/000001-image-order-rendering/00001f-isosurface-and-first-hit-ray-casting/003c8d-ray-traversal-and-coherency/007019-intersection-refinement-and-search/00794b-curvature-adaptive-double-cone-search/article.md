# Curvature-Adaptive Double Cone Search

Also called: Double cone interface search, Search-angle based ray casting

## Overview
Curvature-Adaptive Double Cone Search is a method to locate a corresponding interface point in a volumetric dataset for each surface point on a CAD model by defining a search region (double cone) based on local surface curvature [S1, unofficial].

## How it works
**Inputs:**
- A triangular mesh representing a CAD model (surface points, facet normals, vertex normals) [S1, unofficial].
- A volumetric dataset (scalar field $f(\mathbf{p})$, typically density) [S1, unofficial].
- A gradient threshold $\tau_g$ for interface detection [S1, unofficial].

**Outputs:**
- For each surface point: the spatial location of the corresponding interface point, the nappe classification (inside/outside), and the gradient magnitude at that point [S1, unofficial].

**Data Structures:**
- Surface Point: Contains position $\mathbf{p}$, facet normal $\mathbf{n}_f$, and vertex normals $\{\mathbf{n}_v^i\}$ [S1, unofficial].
- Ray: Origin $\mathbf{p}$, direction $\mathbf{d}$, length determined by cone geometry [G].
- Density Profile: Array of sampled scalar values along a ray [S1, unofficial].

**Steps:**

1.  **Compute Search Angle:**
    For each triangle, evaluate the facet normal $\mathbf{n}_f$ and the three vertex normals $\mathbf{n}_v^i$ ($i=1,2,3$) [S1, unofficial]. Compute the angle $\alpha_i$ between $\mathbf{n}_f$ and each $\mathbf{n}_v^i$:
    $$ \alpha_i = \arccos(\mathbf{n}_f \cdot \mathbf{n}_v^i) $$
    Store the maximum of these angles as the search-angle $\alpha_{max}$:
    $$ \alpha_{max} = \max(\alpha_1, \alpha_2, \alpha_3) $$
    This angle indicates local curvature; $\alpha_{max} \to 0$ in planar areas, and is larger in high-curvature regions [S1, unofficial].

2.  **Construct Double Cone:**
    Define a double cone with apex at the surface point $\mathbf{p}$ and axis aligned with $\mathbf{n}_f$ [S1, unofficial]. The opening angle of the cone is $2\alpha_{max}$ [S1, unofficial]. The cone is bisected by the triangle at its apex [S1, unofficial]. The nappe in front of the triangle is the "outside" nappe; the one behind is the "inside" nappe [S1, unofficial].

3.  **Distribute Rays:**
    Distribute rays originating from $\mathbf{p}$ towards the two bases of the double cone [S1, unofficial]. Rays are distributed in concentric circles on the base of the cone [S1, unofficial]. To maintain nearly constant ray density, outer circles contain more rays than inner circles [S1, unofficial].

4.  **Sample Density Profile:**
    For each ray, sample the volumetric data to create a density profile [S1, unofficial]. Apply a median filter to the density values to reduce noise [S1, unofficial].

5.  **Identify Interface Point:**
    For each density profile, compute the first derivative [S1, unofficial]. Identify the interface point as the position with the highest gradient magnitude, defined as the first peak or valley where the absolute value of the first derivative exceeds $\tau_g$ and the second derivative is zero [S1, unofficial]. Locations with gradient magnitude below $\tau_g$ are ignored to filter out small changes [S1, unofficial].

6.  **Select Best Match:**
    Among all interface points found on all rays, select the one with the minimum Euclidean distance to the surface point $\mathbf{p}$ [S1, unofficial].

7.  **Store Results:**
    Store the spatial location of the selected interface point, the nappe (inside or outside) in which it was found, and the gradient value [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def curvature_adaptive_double_cone_search(surface_mesh, volume_data, gradient_threshold, voxel_size=1.0):
    """
    Finds corresponding interface points in volume data for surface points on a CAD model.
    """
    results = []
    # Extract surface points from mesh triangles
    surface_points = []
    for tri in surface_mesh:
        v0, v1, v2 = tri.vertices
        p = (v0 + v1 + v2) / 3.0  # Centroid as surface point
        n_f = tri.facet_normal
        n_v_list = [tri.vertex_normals[0], tri.vertex_normals[1], tri.vertex_normals[2]]
        surface_points.append({'p': p, 'n_f': n_f, 'n_v': n_v_list})

    for point in surface_points:
        p = point['p']
        n_f = point['n_f']
        n_v_list = point['n_v']

        # Step 1: Compute Search Angle
        angles = []
        for n_v in n_v_list:
            dot_product = np.dot(n_f, n_v)
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle = math.acos(dot_product)
            angles.append(angle)
        search_angle = max(angles)

        # Step 2 & 3: Construct Cone and Distribute Rays
        cone_axis = n_f
        cone_half_angle = search_angle
        cone_length = 10.0 * voxel_size  # [G] Heuristic based on expected interface proximity
        rays = []
        num_circles = 5
        rays_per_circle_base = 10
        for sign in [1, -1]:
            cone_axis_dir = cone_axis * sign
            for i in range(1, num_circles + 1):
                r = cone_length * math.tan(cone_half_angle) * (i / num_circles)
                num_rays = rays_per_circle_base * i
                for j in range(num_rays):
                    angle = 2 * math.pi * j / num_rays
                    perp_axis = get_perpendicular_vector(cone_axis_dir)
                    dir_vec = math.cos(angle) * perp_axis + math.sin(angle) * np.cross(cone_axis_dir, perp_axis)
                    dir_vec = dir_vec / np.linalg.norm(dir_vec)
                    dir_vec = dir_vec * math.cos(cone_half_angle) + cone_axis_dir * math.sin(cone_half_angle)
                    dir_vec = dir_vec / np.linalg.norm(dir_vec)
                    rays.append({'origin': p, 'direction': dir_vec, 'length': cone_length})

        best_interface = None
        min_dist = float('inf')

        # Step 4 & 5: Sample and Identify Interface
        for ray in rays:
            density_profile = sample_density_profile(ray['origin'], ray['direction'], ray['length'], volume_data, voxel_size)
            filtered_profile = median_filter(density_profile, window_size=3)
            first_deriv = np.gradient(filtered_profile, voxel_size)
            second_deriv = np.gradient(first_deriv, voxel_size)

            for i in range(1, len(first_deriv) - 1):
                if abs(first_deriv[i]) <= gradient_threshold:
                    continue
                # Check for extremum: second derivative is zero
                if abs(second_deriv[i]) < 1e-6:
                    dist = i * voxel_size
                    nappe = "outside" if np.dot(ray['direction'], n_f) > 0 else "inside"
                    interface_point = ray['origin'] + ray['direction'] * dist
                    gradient_val = abs(first_deriv[i])

                    # Step 6: Select Best Match
                    if dist < min_dist:
                        min_dist = dist
                        best_interface = {
                            'position': interface_point,
                            'nappe': nappe,
                            'gradient': gradient_val,
                            'distance': dist
                        }

        if best_interface:
            results.append(best_interface)
        else:
            results.append(None)
    return results

def get_perpendicular_vector(v):
    if abs(v[0]) < abs(v[1]) and abs(v[0]) < abs(v[2]):
        return np.array([1.0, 0.0, 0.0])
    elif abs(v[1]) < abs(v[2]):
        return np.array([0.0, 1.0, 0.0])
    else:
        return np.array([0.0, 0.0, 1.0])

def sample_density_profile(origin, direction, length, volume_data, step_size):
    profile = []
    num_samples = int(length / step_size)
    for i in range(num_samples):
        t = i * step_size
        pos = origin + direction * t
        # [G] Standard trilinear interpolation assumed for volume_data.sample
        val = volume_data.sample(pos)
        profile.append(val)
    return profile

def median_filter(data, window_size=3):
    filtered = np.copy(data)
    half_w = window_size // 2
    for i in range(half_w, len(data) - half_w):
        window = data[i-half_w:i+half_w+1]
        filtered[i] = np.median(window)
    return filtered
```

**Parameters:**
- Gradient Threshold ($\tau_g$): User-specified threshold for gradient magnitude. Locations with gradient magnitude below this are not considered interface points [S1, unofficial]. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
- **High Curvature:** In areas of high curvature, the search-angle is large, requiring a wider cone [S1, unofficial].
- **Noise:** Density noise can create false gradients. A median filter is applied to mitigate this [S1, unofficial].

## Subtopics

### [Distance Analysis with Uncertainty](24201-distance-analysis-with-uncertainty.md)
Computes Euclidean distance between CAD model points and volume interface points, using the nappe classification and search geometry from this method. It adds an uncertainty metric based on local distance variations. Choose this when you need to quantify deviations between CAD and volume data.

## Operating characteristics
- **Time Complexity:** Proportional to the number of surface points multiplied by the number of rays per point and the length of each ray [G]. The number of rays depends on the curvature (search-angle) [G]. High curvature regions require more rays or a larger cone, increasing cost [G].
- **Memory Complexity:** Linear with respect to the number of surface points and rays [G]. The density profile for each ray is processed sequentially, so memory usage is low per ray [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Adapts to local geometry, ensuring robust interface detection in high-curvature regions [G]. Simple to implement [G].
- **Limitations:** Computationally intensive due to ray casting [G]. Sensitive to noise (requires filtering) [G]. Dependent on the quality of the CAD model normals [G].
- **When to Use:** When matching CAD models to volumetric data (e.g., CT scans) where geometric accuracy is critical and curvature varies significantly [G].
- **When Not to Use:** For real-time rendering where performance is paramount, or for volumes with very low contrast/noise where gradient-based detection is unreliable [G].

## Background
The method was introduced in the context of feature-centric volume visualization, specifically for comparing CAD models with volumetric datasets like 3DCT scans [S1, unofficial]. It was developed to address the challenge of accurately locating interface points in volumes that correspond to points on a continuous CAD surface, particularly in regions of high curvature where standard normal-aligned searches might fail [S1, unofficial]. The approach leverages the geometric properties of the CAD model to define an adaptive search space [S1, unofficial].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
