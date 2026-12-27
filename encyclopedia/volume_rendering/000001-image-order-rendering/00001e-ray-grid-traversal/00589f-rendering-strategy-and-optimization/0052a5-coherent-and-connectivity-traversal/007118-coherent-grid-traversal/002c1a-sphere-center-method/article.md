# Sphere-Center Method

Also called: Coherent Grid Traversal (CGT) for Particle Visualization, Modified CGT, Sphere-center grid

## Overview
The Sphere-Center Method is an optimization for glyph-based particle visualization within the Coherent Grid Traversal (CGT) framework [S1, S2, S3]. It solves the problems of data duplication, lack of locality of reference, and redundant intersection tests inherent in standard grid-based particle rendering [S2, S3]. By storing each spherical particle in exactly one grid cell (the one containing its center) and traversing an enlarged frustum, it eliminates the need for mailboxes and redundant storage [S2, S3]. Unlike standard CGT, which may require mailboxes to handle primitives overlapping multiple cells, this method guarantees each sphere is intersected no more than once [S2, S3].

## How it works
**Inputs and Outputs:**
- **Input:** A set of particles, each defined by a center $C$, radius $r$, and up to four additional simulation properties [S1, S3]. A ray packet defined by a frustum $F$ [S1, S2, S3].
- **Output:** A list of spheres intersecting the ray packet, ready for shading [S1, S2, S3].

**Data Structures:**
- **Grid:** A multi-level grid structure. The method uses a two-level macrocell hierarchy: one level of macrocells imposed on top of the actual grid, where each macrocell corresponds to an $M \times M \times M$ block of cells [S1].
- **Cell Content:** Each cell stores references to particles whose centers lie within that cell [S2, S3].
- **Macrocell Content:** Each macrocell stores the minimum and maximum values of each data variable across all particles it contains to support parameter range culling [S1].
- **Particle Data:** Each particle stores its position, radius, and up to four additional property values (e.g., temperature, density) [S1].

**Parameters:**
- $r_{max}$: The maximum radius across all particles in the dataset. This value is determined once during initialization and cached for subsequent build and traversal steps [S2, S3].
- $M$: The block size for macrocells (Not given in the sources).

**Algorithm Steps:**

1. **Initialization:** Determine $r_{max}$ across all particles [S2, S3].
2. **Grid Construction:**
   - For each particle with center $C$ (expressed in grid coordinates as floating-point values):
     - Truncate the floating-point coordinates of $C$ to integers to determine the target grid cell index [S2, S3].
     - Store the particle directly in that single cell [S2, S3].
     - Update the macrocell min/max values for the particle's properties [S1].
   - *Note:* This replaces expensive primitive/cell or bounding box/cell overlap tests with a simple float-to-int truncation, which requires only one SIMD operation on modern CPUs [S2].
3. **Frustum Enlargement:**
   - Given the original frustum $F$ with bounding planes defined by $u = u_0 + t \cdot dU$ (where $dU$ is the direction vector of the plane's normal) [S2, S3]:
   - Calculate the shift distance $s$ for the bounding planes:
     $$s = r_{max} \sqrt{1 + dU^2}$$
     [S2, S3]
   - Shift the bounding planes:
     - Add $s$ to $u_0$ for the maximum bounding plane.
     - Subtract $s$ from $u_0$ for the minimum bounding plane [S2, S3].
   - Shift the near and far planes of the frustum by $r_{max}$ in the $-\vec{K}$ and $+\vec{K}$ directions, respectively [S2, S3].
   - The resulting structure is the enlarged frustum $F_r$ [S1, S2, S3].
4. **Traversal:**
   - Traverse the grid using the enlarged frustum $F_r$ [S1, S2, S3].
   - Identify candidate spheres: Only spheres whose centers lie inside $F_r$ are considered [S1, S2, S3].
   - **Culling:** For each candidate sphere with center $C$ and radius $r$:
     - Test if the distance from $C$ to any plane of the *original* frustum $F$ is greater than $r$. If so, cull the sphere [S1].
     - Alternatively, test if the distance from $C$ to any plane of $F$ is less than $r$ to confirm intersection [S1, S3].
   - **Parameter Culling:** Cull particles whose stored parameter values do not overlap the currently valid user-defined range [S1].
   - **Intersection:** Intersect the ray packet with the remaining spheres [S2, S3].
   - **Early Ray Termination:** Adjust early ray termination criteria to accommodate potentially intersecting spheres whose centers lie in the next slice [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_center_method(particles, frustum, r_max, grid, macrocells):
    """
    Renders particles using the Sphere-Center Method.
    
    Args:
        particles: List of particle objects with attributes:
                   - center: (x, y, z) float
                   - radius: float
                   - properties: list of floats (up to 4)
        frustum: Object defining the viewing frustum with planes.
                 Each plane has a normal direction dU and offset u0.
                 Also has near and far planes along K direction.
        r_max: Maximum radius across all particles.
        grid: 3D array of lists representing the finest grid level.
        macrocells: 3D array of objects representing macrocells.
                    Each macrocell has min/max properties for culling.
    
    Returns:
        List of intersected spheres for the ray packet.
    """
    
    # Step 1: Construct Enlarged Frustum Fr
    # Shift bounding planes
    shifted_planes = []
    for plane in frustum.bounding_planes:
        # dU is the direction vector of the plane's normal
        dU = plane.normal_direction
        # Calculate shift distance s
        # s = r_max * sqrt(1 + dU^2)
        # Note: dU is a vector, so dU^2 implies the squared magnitude of the 
        # 2D projection or specific component defined in source. 
        # Source [S2] defines dU as "direction vector of the given plane's normal"
        # and uses it in scalar projection context. 
        # Assuming dU here refers to the relevant component magnitude for the shift calculation.
        # Based on source [S2]: s = r_max * sqrt(1 + dU^2)
        dU_mag_sq = dU.x**2 + dU.y**2 + dU.z**2 # General vector magnitude squared
        # However, source [S2] reduces to 2D: direction vector of normal is <-dU, 1>.
        # This implies dU in the formula refers to the horizontal component magnitude.
        # Let's assume dU in the formula represents the magnitude of the horizontal 
        # component of the normal vector for the specific plane.
        # For implementation, we need the specific dU component for each plane.
        # Let's assume plane has a 'dU_component' attribute representing the 
        # horizontal magnitude of the normal.
        s = r_max * (1 + plane.dU_component**2)**0.5
        
        if plane.is_maximum_plane:
            shifted_planes.append(Plane(plane.normal_direction, plane.u0 + s))
        else:
            shifted_planes.append(Plane(plane.normal_direction, plane.u0 - s))
            
    # Shift near and far planes
    shifted_near = frustum.near_plane + r_max # Shift in -K direction (assuming K is forward)
    shifted_far = frustum.far_plane - r_max   # Shift in +K direction
    # Note: Source [S2] says "shifted by rmax in the -K and +K directions".
    # If K is the view direction, near plane moves back (away from camera) and far plane moves forward.
    # Implementation detail: Adjust frustum bounds accordingly.
    
    enlarged_frustum = Frustum(shifted_planes, shifted_near, shifted_far)
    
    # Step 2: Traverse Grid with Enlarged Frustum
    candidate_spheres = []
    
    # Traverse cells intersecting enlarged_frustum
    for cell in grid.traverse(enlarged_frustum):
        
        # Step 3: Parameter Culling (Optional but recommended)
        # Check if particle properties overlap valid range
        # This requires macrocell min/max data
        # If using macrocells, check macrocell bounds first
        # If direct cell access, check each particle
        
        for particle in cell.particles:
            
            # Parameter Culling
            if not parameter_range_overlaps(particle.properties, valid_range):
                continue
                
            # Step 4: Sphere-Center Culling
            # Test if distance from center C to any plane of ORIGINAL frustum F is < r
            # Or equivalently, if C is inside the r-neighborhood of F
            is_intersecting = True
            for plane in frustum.bounding_planes:
                # Distance from point C to plane defined by normal N and offset u0
                # dist = dot(C, N) - u0 (assuming N is normalized)
                # Source [S1]: "distance from C to any of the bounding planes of F is less than r"
                dist = distance_point_to_plane(particle.center, plane)
                if dist > particle.radius:
                    is_intersecting = False
                    break
            
            if is_intersecting:
                candidate_spheres.append(particle)
                
    # Step 5: Intersect Rays with Candidate Spheres
    intersected_spheres = []
    for sphere in candidate_spheres:
        if ray_packet_intersects_sphere(frustum.rays, sphere):
            intersected_spheres.append(sphere)
            
    return intersected_spheres

def distance_point_to_plane(point, plane):
    """
    Calculates the signed distance from a point to a plane.
    Plane is defined by normal vector N and offset u0 such that dot(N, X) = u0.
    """
    # Assuming plane.normal is normalized
    return dot(point, plane.normal) - plane.u0
```

**Edge Cases and Pitfalls:**
- **Wide Radius Range:** If particle radii span several orders of magnitude, the benefit of single storage may be outweighed by intersecting many more spheres than necessary due to the enlarged frustum [S2]. Frustum culling is required to mitigate this [S2].
- **SIMD Shaft Culling:** SIMD shaft culling, used in original CGT, is not appropriate for spheres because it relies on primitives with planar edges, which spheres lack [S1].
- **Early Ray Termination:** Must be adjusted to account for spheres whose centers lie in the next slice but still intersect the rays [S3].
- **Frustum Computation Cost:** The cost of computing the enlarged frustum is subsumed by the benefits of single-cell storage and access, especially with SIMD optimization [S2].

## Operating characteristics
- **Time Complexity:** Grid construction is $O(N)$ where $N$ is the number of particles, due to simple truncation [S2]. Traversal complexity depends on the number of candidate spheres intersecting the enlarged frustum [S2].
- **Memory Complexity:** $O(N)$ for particle data storage, with no duplication or reference overhead [S2].
- **Measured Performance:**
  - **Frame Rates (Modified CGT vs RTRT/GPU):** Cylinder 100.20 fps, JP8 99.88 fps, Bullet 126.93 fps, Thunder 40.86 fps, Foam 14.33 fps, BulletTorso 18.31 fps [S1].
  - **Speed-up over Standard Grid:** Cylinder 1.11x, JP8 1.02x, Bullet 1.02x, Thunder 1.24x, Foam 1.21x, BulletTorso 1.27x [S2].
  - **Memory Footprint:** BulletTorso (35M particles) uses 1.04 GB with Sphere-Center vs 3.11 GB with Standard Grid (1 GB data + 2.11 GB references) [S2].
  - **Grid Construction Time:** JP8 dataset construction drops from 1407.27 ms to 510.96 ms (2.75x faster); insertion phase from 797.71 ms to 260.13 ms (3.07x faster) [S2].
- **Strengths:** Eliminates data duplication, improves locality of reference, removes need for mailboxes, simplifies grid construction, and reduces memory footprint [S2, S3].
- **Limitations:** Requires uniform or narrowly ranged particle radii; performance degrades if radii vary widely without effective frustum culling [S2]. Not suitable for non-spherical primitives without modification [S2].
- **When to Use:** Particle-based simulations with uniform or narrowly ranged spherical particles [S1, S3].
- **When Not to Use:** Particles with widely varying radii (several orders of magnitude) or non-spherical shapes [S2].

## Background
- **Origin:** Introduced by Gribble et al. in 2006 as an optimization for the Coherent Grid Traversal (CGT) algorithm [S1, S2, S3].
- **History:** Developed to address the limitations of standard grid-based particle visualization, specifically data duplication and redundant intersection tests [S2, S3]. It builds on the concept of offset surfaces used in collision detection [S3].
- **Usage:** Used in interactive particle visualization systems, particularly for material point method (MPM) simulations of structural mechanics [S3]. It is applicable to other particle simulation data [S3].

## Sources
[S1] A Coherent Grid Traversal Approach to Visualizing Particle-Based ..., https://www.rtvtk.org/~cgribble/research/papers/gribble06coherent.pdf, fetched 2026-10-25
[S2] A coherent grid traversal approach to visualizing particle-based simulation data, https://ieeexplore.ieee.org/abstract/document/4293019/, fetched 2026-10-25
[S3] A Coherent Grid Traversal Approach to Visualizing Particle ..., https://www.sci.utah.edu/~thiago/papers/pcgt_revised.pdf, fetched 2026-10-25
