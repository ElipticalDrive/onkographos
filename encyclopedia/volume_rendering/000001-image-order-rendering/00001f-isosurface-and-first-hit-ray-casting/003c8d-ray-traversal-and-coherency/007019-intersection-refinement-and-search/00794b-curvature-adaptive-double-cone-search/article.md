# Curvature-Adaptive Double Cone Search

Also called: Double cone interface search, Search-angle based ray casting

## Overview
Curvature-Adaptive Double Cone Search is a method to locate a corresponding interface point in a volumetric dataset for each surface point on a CAD model by defining a search region (double cone) based on local surface curvature [S1, unofficial]. It sets itself apart from standard ray-casting siblings by adapting the search aperture to the local geometry of the source surface, ensuring robust correspondence in high-curvature regions where fixed-step or fixed-angle searches might miss the interface or pick up noise [S1, unofficial].

## How it works
**Inputs:**
- A triangulated CAD model (surface points, facet normals, vertex normals) [S1, unofficial].
- A volumetric dataset (scalar field, e.g., density or CT values) [S1, unofficial].
- Gradient threshold parameter $T_{grad}$ [S1, unofficial].

**Outputs:**
- For each surface point: the spatial location of the corresponding interface point in the volume, the nappe classification (inside/outside), and the gradient magnitude at that point [S1, unofficial].

**Data Structures:**
- Surface Point: Contains position $\mathbf{p}_{surf}$, facet normal $\mathbf{n}_{facet}$, and vertex normals $\{\mathbf{n}_{v1}, \mathbf{n}_{v2}, \mathbf{n}_{v3}\}$ [S1, unofficial].
- Ray: Origin $\mathbf{o} = \mathbf{p}_{surf}$, direction $\mathbf{d}$, and a list of sampled density values [S1, unofficial].

**Steps:**
1. **Compute Search Angle:** For each triangle, evaluate the facet normal $\mathbf{n}_{facet}$ and the three vertex normals $\mathbf{n}_{vi}$ [S1, unofficial]. Compute the angle $\theta_i$ between $\mathbf{n}_{facet}$ and each $\mathbf{n}_{vi}$ using $\theta_i = \arccos(\mathbf{n}_{facet} \cdot \mathbf{n}_{vi})$ [S1, unofficial]. The search angle $\alpha$ is the maximum of these three angles: $\alpha = \max(\theta_1, \theta_2, \theta_3)$ [S1, unofficial].
2. **Construct Double Cone:** Place the apex of a double cone at the surface point $\mathbf{p}_{surf}$ [S1, unofficial]. Orient the axis along $\mathbf{n}_{facet}$ [S1, unofficial]. The opening angle of the double cone is $2\alpha$ [S1, unofficial]. The cone is bisected by the triangle at its apex [S1, unofficial].
3. **Distribute Rays:** Distribute rays originating from $\mathbf{p}_{surf}$ towards the two bases of the double cone [S1, unofficial]. Rays are distributed in concentric circles in the base of the double cone [S1, unofficial]. To keep ray density almost constant, more rays are taken in outer circles compared to inner circles [S1, unofficial].
4. **Sample Density Profiles:** For each ray, compute the density profile of the volumetric data along the ray direction [S1, unofficial].
5. **Filter Noise:** Apply a median filter to the density values to reduce noise [S1, unofficial].
6. **Identify Interface Point:** For each ray, identify the interface point as the position with the highest gradient magnitude [S1, unofficial]. This is defined as the first peak or valley where the absolute value of the first derivative exceeds $T_{grad}$ and the second derivative is zero [S1, unofficial].
7. **Select Best Match:** Among all considered rays, select the interface point with the minimum Euclidean distance to the surface point $\mathbf{p}_{surf}$ [S1, unofficial].
8. **Store Results:** Store the spatial location of the interface point, the nappe (inside or outside) in which it was found, and the gradient value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def curvature_adaptive_double_cone_search(cad_mesh, volume_data, gradient_threshold):
    results = []
    
    for triangle in cad_mesh.triangles:
        p_surf = triangle.center
        n_facet = normalize(triangle.normal)
        n_verts = [normalize(n) for n in triangle.vertex_normals]
        
        # Step 1: Compute Search Angle
        angles = [math.acos(max(-1.0, min(1.0, dot(n_facet, n_v)))) for n_v in n_verts]
        alpha = max(angles)
        
        # Step 2 & 3: Construct Double Cone and Distribute Rays
        rays = generate_cone_rays(p_surf, n_facet, 2 * alpha)
        
        best_interface_point = None
        min_dist = float('inf')
        best_nappe = None
        best_gradient = None
        
        # Step 4, 5, 6: Sample, Filter, and Identify Interface for each ray
        for ray in rays:
            density_profile = [volume_data.sample(ray.origin + t * ray.direction) for t in ray.sample_points]
            filtered_density = median_filter(density_profile, window_size=3)
            
            first_deriv = [filtered_density[i+1] - filtered_density[i] for i in range(len(filtered_density)-1)]
            second_deriv = [first_deriv[i+1] - first_deriv[i] for i in range(len(first_deriv)-1)]
            
            interface_t = None
            for i in range(1, len(second_deriv)):
                if abs(first_deriv[i]) > gradient_threshold and abs(second_deriv[i]) < 1e-6:
                    interface_t = ray.sample_points[i]
                    break
            
            if interface_t is not None:
                interface_point = ray.origin + interface_t * ray.direction
                dist = norm(interface_point - p_surf)
                
                vec_to_interface = interface_point - p_surf
                nappe = "outside" if dot(vec_to_interface, n_facet) > 0 else "inside"
                
                grad_mag = abs(first_deriv[ray.sample_points.index(interface_t)])
                
                # Step 7: Select best match (minimum distance)
                if dist < min_dist:
                    min_dist = dist
                    best_interface_point = interface_point
                    best_nappe = nappe
                    best_gradient = grad_mag
        
        # Step 8: Store results
        results.append({
            "surface_point": p_surf,
            "interface_point": best_interface_point,
            "nappe": best_nappe,
            "gradient": best_gradient
        })
        
    return results

def generate_cone_rays(apex, axis, opening_angle):
    rays = []
    half_angle = opening_angle / 2.0
    num_circles = 10
    for i in range(1, num_circles + 1):
        r = math.tan(half_angle) * (i / num_circles)
        num_rays = int(2 * math.pi * r * (i / num_circles))
        for j in range(num_rays):
            azimuth = 2 * math.pi * j / num_rays
            dir_vec = cone_direction(axis, half_angle, azimuth)
            rays.append(Ray(apex, dir_vec))
            rays.append(Ray(apex, negate(dir_vec)))
    return rays

def cone_direction(axis, half_angle, azimuth):
    axis = normalize(axis)
    arbitrary = vec3(1, 0, 0) if abs(axis[0]) < 0.9 else vec3(0, 1, 0)
    u = normalize(cross(axis, arbitrary))
    v = cross(axis, u)
    sin_h = math.sin(half_angle)
    cos_h = math.cos(half_angle)
    return normalize(vec3(
        sin_h * (math.cos(azimuth) * u[0] + math.sin(azimuth) * v[0]) + cos_h * axis[0],
        sin_h * (math.cos(azimuth) * u[1] + math.sin(azimuth) * v[1]) + cos_h * axis[1],
        sin_h * (math.cos(azimuth) * u[2] + math.sin(azimuth) * v[2]) + cos_h * axis[2]
    ))

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def negate(v):
    return (-v[0], -v[1], -v[2])

def vec3(x, y, z):
    return (x, y, z)

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def median_filter(data, window_size):
    filtered = list(data)
    half_w = window_size // 2
    for i in range(half_w, len(data) - half_w):
        window = sorted(data[i - half_w : i + half_w + 1])
        filtered[i] = window[len(window) // 2]
    return filtered

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction
        self.sample_points = [t * 0.01 for t in range(100)]
```

**Parameters:**
- Gradient Threshold ($T_{grad}$): A user-specified threshold for gradient magnitude [S1, unofficial]. Locations with gradient magnitude below this are not considered interface points to filter out small changes [S1, unofficial].

**Edge Cases and Pitfalls:**
- High curvature regions require a larger search angle, which increases the number of rays and computational cost [S1, unofficial].
- Noise in the volumetric data is reduced by applying a median filter to the density values [S1, unofficial].

## Subtopics

### [Distance Analysis with Uncertainty](24201-distance-analysis-with-uncertainty.md)
Computes Euclidean distance between CAD model points and volumetric interface points, using the nappe classification and search geometry from this method to visualize deviations.

## Operating characteristics
- **Time Complexity:** Proportional to the number of surface points on the CAD model multiplied by the number of rays per point [S1, unofficial]. The number of rays depends on the local curvature (search angle) and the desired ray density [S1, unofficial].
- **Memory Complexity:** Proportional to the size of the volumetric dataset and the number of surface points [S1, unofficial].
- **Strengths:** Adapts to local surface geometry, ensuring robust correspondence in high-curvature regions [S1, unofficial].
- **Limitations:** Computationally intensive due to the need to sample multiple rays per surface point [S1, unofficial].
- **When to use:** When precise correspondence between a CAD model and a volumetric dataset is required, especially for surfaces with varying curvature [S1, unofficial].

## Background
The method was introduced in the context of feature-centric volume visualization, specifically for comparing CAD models with volumetric data such as 3DCT scans [S1, unofficial]. It was developed to address the challenge of finding corresponding points between a discrete volumetric dataset and a continuous CAD surface, particularly in regions with high curvature where traditional methods might fail [S1, unofficial].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
