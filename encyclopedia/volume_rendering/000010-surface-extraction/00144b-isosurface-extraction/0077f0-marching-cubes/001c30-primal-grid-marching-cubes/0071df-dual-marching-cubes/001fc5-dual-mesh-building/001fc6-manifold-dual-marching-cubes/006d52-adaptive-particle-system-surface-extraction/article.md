# Adaptive Particle System Surface Extraction

Also called: Adaptive surface sampling algorithm based on a particle system, PS(Adaptive)

## Overview
Adaptive Particle System Surface Extraction generates high-quality, adaptive sampling point clouds from industrial CT data by decoupling force mechanisms and using adaptive weighted projection to drive particles to precise edges [S1, unofficial]. It sets itself apart from sibling methods like Manifold Dual Marching Cubes by replacing fixed-grid topological construction with an iterative, physics-based particle optimization process that adapts sampling density to local curvature, significantly reducing vertex count while improving distribution uniformity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Industrial CT slice data (grayscale volume) [S1, unofficial].
*   **Output:** A set of 3D points representing the isosurface, optimized for uniform distribution and precise edge sampling [S1, unofficial].

**Data Structures:**
1.  **Multi-scale Voxel Pyramid:** A hierarchy of voxel grids constructed from CT slice data via edge-preserving filtering and downsampling [S1, unofficial]. Each voxel unit stores its spatial position, refinement level, and associated mean curvature [S1, unofficial]. Voxels are adaptively subdivided in a coarse-to-fine manner based on curvature information [S1, unofficial].
2.  **Particle System:** Each particle stores its position $\mathbf{p}$ and its current voxel container [G]. The voxel container acts as the fundamental unit for particle behavior, controlling parameters such as the number of internal particles and repulsion radius based on its refinement degree [S1, unofficial].

**Parameters:**
*   **Neighbor Search Radius:** Defined as the 26-neighborhood of the voxel unit containing the target particle [S1, unofficial].
*   **Pyramid Levels:** The number of scales in the voxel pyramid; too many levels cause coarse-scale blurring [S1, unofficial].

**Steps:**

1.  **Construct Multi-scale Voxel Pyramid:**
    *   Apply edge-preserving filtering to the input CT slice data [S1, unofficial].
    *   Perform downsampling to create a hierarchy of voxel grids across multiple levels [S1, unofficial].
    *   Calculate the mean curvature field for each level [S1, unofficial].

2.  **Adaptive Refinement:**
    *   Iterate through the pyramid levels from coarse to fine [S1, unofficial].
    *   Subdivide voxel units based on their mean curvature values; high-curvature regions are refined more aggressively [S1, unofficial].
    *   The refined voxel units become the basic containers for particle placement and behavior [S1, unofficial].

3.  **Initialize Particles:**
    *   Place initial particles within the refined voxel units [S1, unofficial].
    *   The number of particles per voxel is controlled by the voxel's refinement degree [S1, unofficial].

4.  **Iterative Force Optimization (Decoupled in Time Domain):**
    *   The algorithm decouples attractive and repulsive forces in the time domain to improve stability and efficiency [S1, unofficial].
    *   **Attractive Force (Weighted Projection):** Replace traditional isosurface gravitational attraction with an adaptive weighted projection based on grayscale and second-order gradient [S1, unofficial]. This force drives particles toward precise edges of the isosurface [S1, unofficial]. The displacement $\Delta \mathbf{p}$ is proportional to a weighted combination of the grayscale value $I$ and the second-order gradient $\nabla^2 I$ [S1, unofficial].
    *   **Repulsive Force (Local Short-range):** Treat repulsion as a local short-range force to improve computational efficiency [S1, unofficial]. For each particle, search for interacting particles within the 26-neighborhood of its containing voxel unit [S1, unofficial]. Calculate repulsive forces between the target particle and its neighbors [S1, unofficial]. Extract the tangential component of the repulsive force relative to the surface normal to enhance particle distribution uniformity while reducing the impact on projection accuracy [S1, unofficial]. Update particle positions based on the combined attractive and tangential repulsive forces [S1, unofficial].
    *   Repeat the force calculation and position update until the system approaches equilibrium [S1, unofficial].

5.  **Incremental Particle Insertion (Voronoi-based):**
    *   After iteration approaches equilibrium, estimate regions with sparse particle distribution [S1, unofficial].
    *   Use a local Voronoi diagram to identify sparse regions [S1, unofficial].
    *   Insert new particles incrementally in a manner that minimizes system energy variation [S1, unofficial].
    *   Re-run the force optimization for the newly inserted particles [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pyramid Level Excess:** If the number of pyramid levels is too high, coarse scales become blurred due to downsampling, losing detailed information and constraining subsequent progressive refinement [S1, unofficial].
*   **Noise Sensitivity:** The second-order gradient used in the attractive force is sensitive to noise, which may sacrifice surface flatness; however, the multi-scale pyramid and improved weighted projection mitigate this to some extent [S1, unofficial].
*   **Auxiliary Memory Demand:** Storing voxel, gradient, and curvature information at each level of the voxel pyramid imposes high demands on runtime memory [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_particle_surface_extraction(ct_data):
    """
    Extracts surface points from CT data using an adaptive particle system.
    
    Args:
        ct_data: 3D list of lists of lists of grayscale values from CT slices.
        
    Returns:
        points: List of 3D tuples representing the extracted surface.
    """
    # Step 1: Construct Multi-scale Voxel Pyramid
    filtered_data = edge_preserving_filter(ct_data)
    
    pyramid_levels = []
    current_data = filtered_data
    while len(current_data) > 1 and len(current_data[0]) > 1 and len(current_data[0][0]) > 1:
        pyramid_levels.append(current_data)
        current_data = downsample(current_data)
    pyramid_levels.append(current_data)
    
    curvature_fields = []
    for level_data in pyramid_levels:
        curvature_fields.append(calculate_mean_curvature(level_data))
        
    # Step 2: Adaptive Refinement
    voxel_units = []
    for level_idx, level_data in enumerate(pyramid_levels):
        refined_voxels = adaptive_subdivide(level_data, curvature_fields[level_idx])
        voxel_units.append(refined_voxels)
        
    # Step 3: Initialize Particles
    particles = []
    for level_idx, voxels in enumerate(voxel_units):
        for voxel in voxels:
            num_particles = get_particle_count_for_voxel(voxel)
            for _ in range(num_particles):
                p = random_point_in_voxel(voxel)
                particles.append({'pos': p, 'voxel_idx': level_idx, 'voxel_id': voxel['id']})
                
    # Step 4: Iterative Force Optimization
    max_iterations = 1000
    convergence_threshold = 1e-6
    
    for iteration in range(max_iterations):
        total_displacement = 0.0
        
        for particle in particles:
            pos = particle['pos']
            voxel_idx = particle['voxel_idx']
            
            # A. Attractive Force: Grayscale-Second-Order Gradient Weighted Projection
            attractive_force = compute_weighted_projection_force(pos, ct_data, curvature_fields[voxel_idx])
            
            # B. Repulsive Force: Local Short-range (26-neighborhood)
            neighbor_particles = find_neighbors_in_26_neighborhood(particle, particles, voxel_idx)
            
            repulsive_force = [0.0, 0.0, 0.0]
            for neighbor in neighbor_particles:
                if neighbor is particle:
                    continue
                dist = vector_norm(neighbor['pos'] - pos)
                if dist < get_repulsion_radius(particle):
                    force_vec = vector_scale(normalize(neighbor['pos'] - pos), 1.0 / (dist ** 2))
                    repulsive_force = vector_add(repulsive_force, force_vec)
            
            # Extract tangential component of repulsive force
            normal = estimate_surface_normal(pos, ct_data)
            dot_prod = vector_dot(repulsive_force, normal)
            repulsive_tangential = vector_sub(repulsive_force, vector_scale(normal, dot_prod))
            
            # Combine forces
            displacement = vector_add(attractive_force, repulsive_tangential)
            
            # Update position
            step_size = get_step_size(particle)
            new_pos = vector_add(pos, vector_scale(displacement, step_size))
            particle['pos'] = new_pos
            total_displacement += vector_norm(displacement)
            
        if total_displacement < convergence_threshold:
            break
            
    # Step 5: Incremental Particle Insertion (Voronoi-based)
    voronoi_diagram = compute_local_voronoi(particles)
    sparse_regions = identify_sparse_regions(voronoi_diagram)
    
    for region in sparse_regions:
        new_particle_pos = insert_particle_in_region(region, particles)
        new_particle = {'pos': new_particle_pos, 'voxel_idx': get_voxel_for_point(new_particle_pos, voxel_units), 'voxel_id': None}
        particles.append(new_particle)
        
        # Re-optimize for new particle
        pos = new_particle_pos
        voxel_idx = new_particle['voxel_idx']
        attractive_force = compute_weighted_projection_force(pos, ct_data, curvature_fields[voxel_idx])
        neighbor_particles = find_neighbors_in_26_neighborhood(new_particle, particles, voxel_idx)
        repulsive_force = [0.0, 0.0, 0.0]
        for neighbor in neighbor_particles:
            if neighbor is new_particle:
                continue
            dist = vector_norm(neighbor['pos'] - pos)
            if dist < get_repulsion_radius(new_particle):
                force_vec = vector_scale(normalize(neighbor['pos'] - pos), 1.0 / (dist ** 2))
                repulsive_force = vector_add(repulsive_force, force_vec)
        normal = estimate_surface_normal(pos, ct_data)
        dot_prod = vector_dot(repulsive_force, normal)
        repulsive_tangential = vector_sub(repulsive_force, vector_scale(normal, dot_prod))
        new_particle['pos'] = vector_add(pos, vector_scale(vector_add(attractive_force, repulsive_tangential), get_step_size(new_particle)))
        
    points = [p['pos'] for p in particles]
    return points

# Helper functions (standard operations or defined per source requirements)
def edge_preserving_filter(data):
    # Edge-preserving filter (e.g., Bilateral Filter or Anisotropic Diffusion)
    # Not specified in sources [S1, unofficial]
    return data 

def downsample(data):
    # Simple average pooling with stride 2
    return [[[data[i][j][k] for k in range(0, len(data[0][0]), 2)] for j in range(0, len(data[0]), 2)] for i in range(0, len(data), 2)]

def calculate_mean_curvature(volume):
    # Calculate mean curvature from volume data
    # Not specified in sources [S1, unofficial]
    return [[[0.0 for _ in row] for row in plane] for plane in volume]

def adaptive_subdivide(volume, curvature):
    # Subdivide voxels based on curvature threshold
    # Not specified in sources [S1, unofficial]
    voxels = []
    for i, plane in enumerate(volume):
        for j, row in enumerate(plane):
            for k, val in enumerate(row):
                voxels.append({'id': (i, j, k), 'curvature': curvature[i][j][k], 'bounds': (i, j, k)})
    return voxels

def get_particle_count_for_voxel(voxel):
    # Determine number of particles based on voxel refinement
    # Not specified in sources [S1, unofficial]
    return 1

def random_point_in_voxel(voxel):
    # Generate random point within voxel bounds
    return (float(voxel['bounds'][0]), float(voxel['bounds'][1]), float(voxel['bounds'][2]))

def find_neighbors_in_26_neighborhood(particle, particles, voxel_idx):
    # Find particles in the same or adjacent voxels (26-neighborhood)
    # Not specified in sources [S1, unofficial]
    return [p for p in particles if p['voxel_idx'] == voxel_idx]

def compute_weighted_projection_force(pos, ct_data, curvature):
    # Compute attractive force based on grayscale and second-order gradient
    # Exact formula not provided [S1, unofficial]
    return [0.0, 0.0, 0.0]

def estimate_surface_normal(pos, ct_data):
    # Estimate normal from gradient of CT data
    return [0.0, 0.0, 1.0]

def get_step_size(particle):
    # Step size may depend on voxel refinement
    return 0.1

def compute_local_voronoi(particles):
    # Compute Voronoi diagram for particles
    # Standard computational geometry step [G]
    return []

def identify_sparse_regions(voronoi_diagram):
    # Identify regions with large Voronoi cells
    return []

def insert_particle_in_region(region, particles):
    # Insert new particle in sparse region
    return (0.0, 0.0, 0.0)

def get_voxel_for_point(pos, voxel_units):
    # Find which voxel unit contains the point
    return 0

def vector_add(a, b): return [a[i] + b[i] for i in range(3)]
def vector_sub(a, b): return [a[i] - b[i] for i in range(3)]
def vector_scale(v, s): return [v[i] * s for i in range(3)]
def vector_dot(a, b): return sum(a[i] * b[i] for i in range(3))
def vector_norm(v): return math.sqrt(sum(v[i] ** 2 for i in range(3)))
def normalize(v): s = vector_norm(v); return [v[i] / s for i in range(3)]
```

## Subtopics

### Dual Marching Cubes with Adaptive Octree and QEF Feature Isolation
Uses an adaptive octree and Quadratic Error Function for feature isolation, focusing on hierarchical grid refinement rather than particle dynamics. [Link](2291-dual-marching-cubes-with-adaptive-octree-and-qef-feature-iso.md)

### Curvature/Normal Similarity Loss
A loss function used in learning-based surface extraction to preserve geometric features, not a direct surface extraction algorithm. [Link](4354-curvature-normal-similarity-loss.md)

### Parallel Processing and Pipeline Optimization
General techniques for accelerating surface extraction algorithms, including particle systems, on GPUs. [Link](6411-parallel-processing-and-pipeline-optimization.md)

### Ambiguity and Manifoldness Resolution
A specific step in Dual Marching Cubes for generating dual nodes and handling connectivity, distinct from particle-based sampling. [Link](22850-ambiguity-and-manifoldness-resolution.md)

## Operating characteristics
*   **Time Complexity:** The algorithm involves iterative force calculations with a local 26-neighborhood search for repulsion, which improves efficiency over global pairwise calculations [S1, unofficial]. The iterative nature and Voronoi-based insertion add overhead [S1, unofficial].
*   **Memory Complexity:** High auxiliary memory demand due to storing voxel, gradient, and curvature information at each level of the voxel pyramid [S1, unofficial].
*   **Measured Performance:**
    *   **Vertex Count:** Reduces the number of vertices by approximately 70% compared to traditional surface extraction algorithms (MC, DMC) [S1, unofficial].
    *   **Sampling Time:** Significantly slower than MC and DMC. For Sample 1, MC took 5.046s, DMC 4.698s, while the proposed method took 2281.178s; for Sample 2, MC took 4.698s, DMC 31.198s, while the proposed method took 1858.603s [S1, unofficial].
    *   **Distribution Quality:** Achieves significantly better sampling distribution quality than MC (which exhibits clustering) and DMC (moderate improvement) due to iterative repulsion optimization [S1, unofficial].
    *   **Accuracy:** Improves dimensional accuracy via second-order gradient correction but may sacrifice surface flatness; multi-scale pyramid and weighted projection mitigate this [S1, unofficial].
*   **Strengths:** High-quality adaptive sampling, robust against noise/artifacts, superior distribution uniformity, reduced storage burden (fewer vertices) [S1, unofficial].
*   **Limitations:** High computational cost, high auxiliary memory usage, sensitivity to pyramid level settings (too many levels cause blurring), potential sacrifice of surface flatness due to second-order gradient noise sensitivity [S1, unofficial].
*   **When to Use:** Industrial metrological CT data analysis where high-precision, adaptive point clouds are needed for subsequent mesh fitting, and computational time is less critical than sampling quality and vertex reduction [S1, unofficial].
*   **When Not to Use:** Real-time applications, scenes with very fine details that require many pyramid levels (risk of blurring), or when surface flatness is more critical than dimensional accuracy [S1, unofficial].

## Background
The method was proposed by researchers from Dalian University of Technology, China, in a paper titled "Surface Extraction for Industrial CT Based On Adaptive Particle System" [S1, unofficial]. It builds upon traditional particle system-based surface extraction methods by introducing multi-scale pyramid characteristics and a decoupled force mechanism [S1, unofficial]. The authors suggest future work could reference the topological construction approach of the Dual Marching Cubes (DMC) algorithm to build a rough mesh model with complete topological information [S1, unofficial].

## Sources
[S1] Surface Extraction for Industrial CT Based On Adaptive Particle System, https://doi.org/10.21203/rs.3.rs-9502773/v1, fetched 2026-10-26 (unofficial)
