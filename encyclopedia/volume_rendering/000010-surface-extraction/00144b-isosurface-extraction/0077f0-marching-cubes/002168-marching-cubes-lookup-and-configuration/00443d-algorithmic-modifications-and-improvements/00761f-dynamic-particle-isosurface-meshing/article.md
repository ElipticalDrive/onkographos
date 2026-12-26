# Dynamic Particle Isosurface Meshing

Also called: Delaunay-based Particle Meshing, Particle-based Isosurface Extraction

## Overview
Dynamic Particle Isosurface Meshing constructs isosurface triangulations of sampled volumetric scalar fields by using a system of dynamic particles to optimally sample an implicit function, ensuring the particles' relative positions produce a topologically correct Delaunay triangulation via global placement of triangle vertices [S1]. Unlike advancing front methods that must handle self-intersections and colliding wavefronts (often requiring heuristics like wavefront smoothing or edge swapping that degrade triangle quality), this method uses global particle placement to avoid these topological issues entirely [S1].

## How it works
**Inputs:**
*   Implicit surface function $F \subset \mathbb{R}^3$ (or a discrete volumetric representation from which an implicit surface is derived) [S1].
*   Sampling density factor $\epsilon$ [S1].

**Outputs:**
*   A triangle mesh $T$ representing the isosurface [S1].

**Data Structures:**
1.  **Medial Axis (MA):** A set of points $M \subset \mathbb{R}^3$ representing the locus of centers of maximal spheres tangent to the surface in more than one location [S1].
2.  **Sizing Field:** A scalar field $S: \mathbb{R}^3 \to \mathbb{R}^+$ defining the desired local spacing between particles [S1].
3.  **Particle System:** A set of points $P \subset \mathbb{R}^3$ representing the sampled surface locations [S1].
4.  **Delaunay Triangulation:** A triangulation of $P$ such that no point in $P$ is inside the circumsphere of any tetrahedron in the triangulation [G].

**Definitions:**
*   **Medial Axis (MA):** The set of points $m \in \mathbb{R}^3$ such that the nearest point on the surface $F$ to $m$ is not unique [S1]. Equivalently, the set of points where there exists a sphere that does not intersect the surface and is tangent to the surface in more than one location [S1].
*   **Local Feature Size (lfs):** For a point $s \in F$, the distance to the nearest point on the medial axis:
    $$ \text{lfs}(s) = \min_{m \in MA} |s - m| $$
*   **$\epsilon$-sample:** A discrete set of surface points $P$ is an $\epsilon$-sample of $F$ if for any point $s \in F$, the Euclidean distance to the closest sample point $p \in P$ satisfies:
    $$ |s - p| \le \epsilon \cdot \text{lfs}(s) $$

**Parameters:**
*   $\epsilon$: The sampling density factor. Theoretical results for 3D surfaces suggest $\epsilon = 0.06$ is sufficient [S1]. However, empirical results indicate the actual bound might be looser, with several authors conjecturing that $\epsilon = 0.5$ may be closer to the necessary bound [S1].

**Algorithm Steps:**

1.  **Compute Medial Axis:** Compute the medial axis $MA$ from a distance transform of the implicit surface [S1].
2.  **Construct Initial Sizing Field:** Build an initial sizing field $S_{init}$ based on the local feature size and the radius of curvature [S1]. Compute the local feature size $\text{lfs}(s)$ using the distance to the medial axis [S1]. *Pitfall:* The radius of curvature is an upper bound for local feature size but is not a suitable proxy for it, because feature size can be very small on thinly separated, flat objects that have a very large radius of curvature [S1]. Therefore, the sizing field must incorporate the medial axis distance to capture thin features correctly [S1].
3.  **Smooth Sizing Field:** Generate a smoothed sizing field $S_{smooth}$ by limiting the gradient of the initial sizing field [S1]. This step prevents abrupt changes in particle density, which could lead to poor triangle quality or numerical instability during particle placement [G].
4.  **Dynamic Particle Placement:** Use a dynamic particle system to position a large number of samples with inter-point distances that respect the smoothed sizing field $S_{smooth}$ [S1]. Particles are initialized on a coarse grid [G]. A repulsive force field is defined based on $S_{smooth}$, such that particles repel each other with a strength inversely proportional to the desired spacing [G]. Particles are attracted to the implicit surface $F$ [G]. The system evolves over time (simulating physical dynamics) until particles settle into a stable configuration where they are close to the surface and spaced according to $S_{smooth}$ [G]. The resulting set of particle positions $P$ constitutes an $\epsilon$-sample of $F$ if $\epsilon$ is chosen appropriately [S1].
5.  **Delaunay Triangulation:** Triangulate the resulting particle samples $P$ using a Delaunay-based meshing algorithm [S1]. Compute the 3D Delaunay triangulation of the points $P$ [G]. Extract the surface mesh by selecting triangles that lie on the boundary of the convex hull of $P$ or by using a surface reconstruction algorithm on the Delaunay triangulation to identify the isosurface triangles [G]. The global nature of the Delaunay triangulation ensures topological correctness provided the sampling density $\epsilon$ is sufficient [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_particle_isosurface_meshing(implicit_field, grid_spacing, epsilon, max_iterations=1000):
    # Step 1: Compute distance transform and medial axis [S1]
    dist_field = compute_distance_transform(implicit_field, grid_spacing)
    medial_axis = find_local_maxima(dist_field)  # [G] standard approximation of MA from distance field

    # Step 2: Construct initial sizing field [S1]
    # lfs(s) = min_{m in MA} |s - m|
    lfs_field = compute_distance_to_set(dist_field, medial_axis)
    # Radius of curvature R(s) is an upper bound for lfs(s), not a proxy [S1]
    # We use lfs_field directly; R(s) is only used as a theoretical bound [G]
    sizing_field = lfs_field

    # Step 3: Smooth sizing field by limiting gradient [S1]
    smoothed_sizing = clamp_gradient_magnitude(sizing_field, max_slope=0.5)

    # Step 4: Dynamic particle placement [S1]
    particles = initialize_on_grid(implicit_field, grid_spacing)
    for _ in range(max_iterations):
        forces = []
        for p in particles:
            f = [0.0, 0.0, 0.0]
            # Attraction to implicit surface
            val = implicit_field.evaluate(p)
            grad = implicit_field.gradient(p)
            for i in range(3): f[i] -= val * grad[i]
            # Repulsion based on smoothed sizing field
            spacing = smoothed_sizing.evaluate(p)
            for q in particles:
                if p is q: continue
                dx, dy, dz = p[0]-q[0], p[1]-q[1], p[2]-q[2]
                d = sqrt(dx*dx + dy*dy + dz*dz)
                if d < spacing and d > 1e-6:
                    scale = (spacing - d) / d
                    for i in range(3): f[i] += scale * [dx, dy, dz][i]
            forces.append(f)
        # Update positions with boundary clamping
        new_particles = []
        for p, f in zip(particles, forces):
            step = [0.0, 0.0, 0.0]
            for i in range(3): step[i] = p[i] + 0.1 * f[i]
            new_particles.append(clamp_to_bounds(step, implicit_field.bounds))
        particles = new_particles
        if max_norm([distance(p, q) for p in particles for q in particles if p is not q]) < 1e-4:
            break

    # Step 5: Delaunay triangulation [S1]
    tetrahedra = compute_delaunay_tetrahedralization(particles)
    triangles = extract_surface_triangles(tetrahedra, particles, implicit_field)
    return triangles
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Produces consistently high-quality triangles suitable for accurate interpolation of scalar and vector-valued quantities [S1]. Avoids topological issues like self-intersections and colliding wavefronts inherent in advancing front methods [S1]. Provides a theoretically grounded sampling criterion ($\epsilon$-sample) for topological correctness [S1].
*   **Limitations:** Computationally expensive due to the global nature of the particle placement and the need for medial axis approximation [G]. The choice of $\epsilon$ is critical; too small leads to excessive sampling, too large may result in topological errors or poor geometric approximation [S1]. The method relies on the assumption that the medial axis can be accurately approximated [G].
*   **When to use:** When high-quality, topologically correct meshes are required for visualization or numerical simulation, and computational resources allow for the global optimization step [S1].
*   **When not to use:** For real-time applications where speed is critical, or when the surface geometry is extremely complex and the medial axis approximation becomes unstable [G].

## Background
The method was proposed in the paper "Topology, Accuracy, and Quality of Isosurface Meshes Using Dynamic Particles" [S1]. It integrates dynamic particle systems with surface sampling theory and PDE-based methods for controlling the local variability of particle densities [S1]. The approach is motivated by the limitations of local construction methods like advancing front algorithms, which struggle with topological consistency and triangle quality in complex geometries [S1]. By relying on global placement of vertices, the method ensures that the resulting Delaunay triangulation is topologically correct under the $\epsilon$-sampling condition [S1].

## Sources
[S1] Topology, Accuracy, and Quality of Isosurface Meshes Using Dynamic Particles, https://doi.org/10.1109/tvcg.2007.70604, fetched 2026-10-30
