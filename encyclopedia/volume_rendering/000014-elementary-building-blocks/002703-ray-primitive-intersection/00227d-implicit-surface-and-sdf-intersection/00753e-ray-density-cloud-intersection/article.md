# Ray-Density Cloud Intersection

Also called: Density Cloud, Density Cloud Intersection, Metaball / Density Cloud Intersection, Metaball Intersection

## Overview
Ray-Density Cloud Intersection computes the intersection of a ray with a complex implicit surface defined by the fused intensity distribution of multiple atomic centers, typically modeled as Gaussian bumps [S1]. It solves the problem of rendering volumetric structures like electron clouds or metaballs where the surface is defined by a threshold of the summed density field [S1]. Unlike sibling methods that may perform culling during the rendering loop, this method incorporates culling into the enumeration phase to minimize overhead for large atom counts [S1].

## How it works
**Inputs and Outputs**
- **Input**: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, a set of $N$ atoms where each atom $i$ has a center position $\mathbf{c}_i$ and a density profile function, and a threshold value $\tau$ defining the surface [S1].
- **Output**: Intersection distance $t$ along the ray, or null if no intersection exists [S1].

**Data Structures**
- **Atom**: A structure containing the 3D position $\mathbf{c}_i$ and parameters for the density function (e.g., width/sigma for Gaussian) [S1].
- **Sphere of Influence**: For each atom, a bounding sphere is derived from the allowable error threshold [S1]. This sphere encloses the region where the atom's density influence is above the threshold [S1].

**Formulas**
The intensity distribution of each atom $i$ is defined as a Gaussian bump [S1]:
$$ D_i(\mathbf{p}) = A_i e^{-\frac{\|\mathbf{p} - \mathbf{c}_i\|^2}{2\sigma_i^2}} $$
where $\mathbf{p}$ is a point in space, $A_i$ is the amplitude, and $\sigma_i$ controls the spread [S1]. The total intensity at point $\mathbf{p}$ is the summation over all atoms:
$$ D(\mathbf{p}) = \sum_{i=1}^{N} D_i(\mathbf{p}) $$
The surface is defined by the isosurface $D(\mathbf{p}) = \tau$ [S1].

**Parameters**
- **Allowable error threshold**: A user-defined value that determines the sphere of influence for culling atoms [S1]. An atom is considered "close" if its density influence is above this threshold [S1].

**Steps**
1. **Preprocessing (Enumeration Phase)**:
   - For each atom, compute its sphere of influence based on the allowable error threshold [S1].
   - Enumerate voxels or spatial regions and associate them with atoms whose spheres of influence contain them [S1]. This allows culling of irrelevant atoms during ray intersection [S1].
2. **Ray Intersection Calculation**:
   - Since the equation $D(\mathbf{o} + t\mathbf{d}) = \tau$ cannot be solved algebraically due to the summation of Gaussian functions, numerical methods are required [S1].
   - Use **Regula Falsi** and **Newton iteration** to find the root $t$ [S1].
   - During the evaluation of $D(\mathbf{o} + t\mathbf{d})$, only include atoms whose spheres of influence contain the current point $\mathbf{o} + t\mathbf{d}$ [S1]. This culling is performed during enumeration, not in the inner rendering loop [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_density_cloud_intersection(ray_origin, ray_direction, atoms, threshold, tolerance=1e-6, max_iter=50):
    """
    Computes the intersection of a ray with a density cloud surface.
    
    Args:
        ray_origin: 3D list/tuple, origin of the ray.
        ray_direction: 3D list/tuple, direction of the ray (normalized).
        atoms: List of Atom objects, each with position 'center', 'sigma', 'amplitude', and 'influence_radius_sq'.
        threshold: Float, the density threshold defining the surface.
        tolerance: Float, convergence tolerance for numerical solver.
        max_iter: Int, maximum iterations for Newton's method.
        
    Returns:
        Float: Intersection distance t, or None if no intersection.
    """
    
    def dist_sq(p1, p2):
        return (p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2

    def get_influencing(point):
        # Culling uses the sphere of influence derived from the allowable error threshold during enumeration [S1].
        return [a for a in atoms if dist_sq(point, a.center) <= a.influence_radius_sq]

    def total_density(point, influencing):
        density = 0.0
        for a in influencing:
            ds = dist_sq(point, a.center)
            density += a.amplitude * math.exp(-ds / (2 * a.sigma**2))
        return density

    def density_derivative(point, influencing):
        deriv = 0.0
        for a in influencing:
            ds = dist_sq(point, a.center)
            d_val = a.amplitude * math.exp(-ds / (2 * a.sigma**2))
            diff = [point[0]-a.center[0], point[1]-a.center[1], point[2]-a.center[2]]
            # Gradient contribution: grad(D_i) = -D_i * (p - c_i) / sigma^2
            grad = [-d_val * diff[0] / (a.sigma**2), -d_val * diff[1] / (a.sigma**2), -d_val * diff[2] / (a.sigma**2)]
            deriv += grad[0]*ray_direction[0] + grad[1]*ray_direction[1] + grad[2]*ray_direction[2]
        return deriv

    # Bracketing phase to find an interval [t_a, t_b] containing the root
    t_a = 0.0
    p_a = ray_origin
    f_a = total_density(p_a, get_influencing(p_a)) - threshold
    if abs(f_a) < tolerance:
        return 0.0

    t_b = 0.1
    p_b = [ray_origin[0] + t_b*ray_direction[0], ray_origin[1] + t_b*ray_direction[1], ray_origin[2] + t_b*ray_direction[2]]
    f_b = total_density(p_b, get_influencing(p_b)) - threshold

    # Expand interval until sign change or max distance
    max_t = 1000.0
    while (f_a * f_b > 0) and t_b < max_t:
        t_a = t_b
        f_a = f_b
        t_b *= 2.0
        if t_b > max_t: t_b = max_t
        p_b = [ray_origin[0] + t_b*ray_direction[0], ray_origin[1] + t_b*ray_direction[1], ray_origin[2] + t_b*ray_direction[2]]
        f_b = total_density(p_b, get_influencing(p_b))

    if f_a * f_b > 0:
        return None # No intersection found in range

    # Newton-Raphson iteration with Regula Falsi fallback [S1]
    current_t = t_b
    for i in range(max_iter):
        p = [ray_origin[0] + current_t*ray_direction[0], ray_origin[1] + current_t*ray_direction[1], ray_origin[2] + current_t*ray_direction[2]]
        influencing = get_influencing(p)
        f = total_density(p, influencing) - threshold
        if abs(f) < tolerance:
            return current_t

        df = density_derivative(p, influencing)
        if abs(df) < 1e-12:
            # Fallback to Regula Falsi if derivative is near zero
            if abs(f_b - f_a) < 1e-12:
                break
            next_t = t_b - f * (t_a - t_b) / (f_b - f_a)
        else:
            next_t = current_t - f / df

        # Clamp to bracket to ensure convergence
        if next_t < t_a or next_t > t_b:
            next_t = (t_a + t_b) / 2.0

        # Update bracket
        p_next = [ray_origin[0] + next_t*ray_direction[0], ray_origin[1] + next_t*ray_direction[1], ray_origin[2] + next_t*ray_direction[2]]
        f_next = total_density(p_next, get_influencing(p_next)) - threshold

        if f * f_next < 0:
            t_b = next_t
            f_b = f_next
        else:
            t_a = next_t
            f_a = f_next
        current_t = next_t

    return current_t if abs(total_density([ray_origin[0]+current_t*ray_direction[0], ray_origin[1]+current_t*ray_direction[1], ray_origin[2]+current_t*ray_direction[2]], get_influencing([ray_origin[0]+current_t*ray_direction[0], ray_origin[1]+current_t*ray_direction[1], ray_origin[2]+current_t*ray_direction[2]])) - threshold) < tolerance else None
```

**Subtopics**
- [Kalra & Barr Implicit Surface Intersection](1278-kalra-barr-implicit-surface-intersection.md): Uses marching cubes for isosurface extraction rather than ray intersection. Choose when rasterization is preferred over ray tracing.
- [SDF Raycast Collision Detection](2417-sdf-raycast-collision-detection.md): Uses Signed Distance Functions for collision detection. Choose when exact distance to surface is needed for physics, not just visual intersection.
- [Ray Tracing Implicit Surfaces](2814-ray-tracing-implicit-surfaces.md): General category for ray-implicit intersection. This method is a specific instance for density clouds.
- [LevelSetHDDA](2875-levelsethdda.md): Uses Hierarchical Depth-First Approach for level sets. Choose for hierarchical data structures.
- [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md): Analytical intersection for ellipsoids. Choose for simple primitive shapes.
- [RayImplicitIntersection](3591-rayimplicitintersection.md): General implicit surface intersection. This method is a specific implementation for density clouds.
- [Edge Point Re-parametrization](10270-edge-point-re-parametrization.md): Technique for refining intersection points. Use as a post-processing step for accuracy.
- [Logit-based Root Finding (L-Tracing)](18793-logit-based-root-finding-l-tracing.md): Alternative root-finding method. Choose for better stability in certain density profiles.

## Operating characteristics
- **Time Complexity**: The intersection calculation is expensive because it requires numerical iteration (Regula Falsi and Newton) for each ray [S1]. The cost depends on the number of influencing atoms at each iteration step [S1].
- **Memory Complexity**: Depends on the storage of atom positions and precomputed spheres of influence [S1].
- **Measured Performance**: For a model with 64 atoms, culling time is less than 30% of total rendering time [S1]. For a model with 7,011 atoms (Brain density cloud), rendering took 45 minutes on a VAX 11/785, with 8 seconds of preprocessing [S1]. Enumeration time for the 7,011 atom model was less than 10 seconds, a negligible fraction of the total rendering time [S1].
- **Strengths**: Culling is performed during the enumeration phase, which is more efficient than Blinn's scheme that performs culling in the inner rendering loop [S1]. This makes it scalable to larger atom counts [S1].
- **Limitations**: Numerical solution is required, which is slower than algebraic solutions [S1]. The Gaussian function spreads to infinity, requiring careful culling [S1].
- **When to use**: When rendering metaballs or density clouds where visual fidelity of fused surfaces is required [S1].
- **When not to use**: When performance is critical and the number of atoms is very large, or when an algebraic solution is possible (e.g., using polynomial functions like biquadratic) [S1].

## Background
The metaball or density cloud primitive was first introduced by Nishimura in the Links ray-tracing system [S1]. It was later independently introduced by Blinn in English-language literature [S1]. The method was implemented in the ART (Accelerated Ray-Tracing) system, where it was used to render complex structures like the "Brain" density cloud based on a DNA model [S1].

## Sources
[S1] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
