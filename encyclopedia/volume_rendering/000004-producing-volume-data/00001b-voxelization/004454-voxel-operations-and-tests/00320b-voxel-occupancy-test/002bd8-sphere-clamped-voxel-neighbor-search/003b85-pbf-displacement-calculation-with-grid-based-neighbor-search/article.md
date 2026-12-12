# PBF Displacement Calculation with Grid-Based Neighbor Search
## Overview
PBF Displacement Calculation with Grid-Based Neighbor Search is a Particle-Based Fluid (PBF) simulation step that calculates particle displacements to enforce incompressibility constraints [S1, unofficial]. It solves the problem of particle overlap by identifying neighboring particles within a search radius using a spatial hash grid and applying separation forces [S1, unofficial]. It is distinguished from sibling methods like Moore Neighbourhood Sampling by its specific implementation of a 3x3x3 voxel neighbor search combined with a density-based repulsion force derived from particle radii, rather than simple geometric occupancy checks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `positionBufferIN` (array of `vec4<f32>`, read-only), where `.rgb` is the particle position and `.a` encodes the radius/identifier [S1, unofficial].
*   **Output:** `positionBufferOUT` (array of `vec4<f32>`, read-write), storing the updated positions [S1, unofficial].
*   **Auxiliary Input:** `indicesBuffer` (array of `u32`, read-only), storing particle indices for each voxel in the spatial hash grid [S1, unofficial].
*   **Uniforms:** `uResolution` (grid resolution), `maxParticlesPerVoxel` (capacity of each voxel bucket), `separation` (target separation distance), `uSearchRadius` (implied by separation logic), `currentFrame`, `vertical` [S1, unofficial].

**Data Structures:**
1.  **Spatial Hash Grid:** Implicitly defined by `uResolution` [S1, unofficial]. Voxels are indexed linearly as `x + y * resolution + z * resolution * resolution` [S1, unofficial].
2.  **Neighbor Offsets:** A static array of 27 `vec3<i32>` values representing the current voxel and its 26 adjacent neighbors (faces, edges, corners) [S1, unofficial]. Offsets range from `(-1,-1,-1)` to `(1,1,1)` [S1, unofficial].

**Parameters:**
*   `uResolution`: The dimension of the cubic grid [S1, unofficial].
*   `maxParticlesPerVoxel`: The maximum number of particle indices stored per voxel bucket [S1, unofficial].
*   `separation`: Target separation distance, often derived from radii [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** For each particle, initialize a global displacement vector `deltaPosition` to `vec3<f32>(0.)` [S1, unofficial].
2.  **Grid Position Calculation:** For each particle `i` with index `index1D`:
    *   Read `particlePosition` from `positionBufferIN[index1D]` [S1, unofficial].
    *   Extract the radius `r_i` from `particlePosition.a` [S1, unofficial]. The source implies a packing scheme where `r1 = floor(particlePosition.a) / 4` [S1, unofficial].
    *   Compute the voxel grid position: `gridPosition = vec3<i32>(floor(particlePosition.rgb))` [S1, unofficial].
3.  **Neighbor Voxel Iteration:**
    *   Define the 27 offsets for the 3x3x3 neighborhood [S1, unofficial].
    *   Loop `k` from 0 to 26:
        *   Calculate `neighborsVoxel = gridPosition + offsets[k]` [S1, unofficial].
        *   Calculate `voxelIndex = neighborsVoxel.x + neighborsVoxel.y * uResolution + neighborsVoxel.z * uResolution * uResolution` [S1, unofficial].
4.  **Particle Neighbor Iteration:**
    *   Retrieve the list of particle indices stored in `indicesBuffer` for `voxelIndex` [S1, unofficial].
    *   Iterate through up to `maxParticlesPerVoxel` entries [S1, unofficial]. Let the neighbor particle index be `j`.
    *   Read `neighborParticlePosition` from `positionBufferIN[j]` [S1, unofficial].
    *   Extract `r_j` from `neighborParticlePosition.a` using `r2 = floor(neighborParticlePosition.a) / 4` [S1, unofficial].
5.  **Distance and Repulsion Calculation:**
    *   Calculate the distance vector: `distVec = particlePosition.rgb - neighborParticlePosition.rgb` [S1, unofficial].
    *   Calculate the distance magnitude: `r = length(distVec)` [S1, unofficial].
    *   Calculate the target separation: `separation = 0.5 * (r1 + r2)` [S1, unofficial].
    *   **Constraint Check:** If `r > 0` and `r < separation`:
        *   Calculate the normalized direction: `normDist = normalize(distVec)` [S1, unofficial].
        *   Update displacement:
            $$ \text{deltaPosition} \ -= \ (r - \text{separation}) \times \text{normDist} \times \frac{r_2}{r_1 + r_2} $$ [S1, unofficial].
        *   This formula applies a repulsive force proportional to the penetration depth `(r - separation)`, weighted by the neighbor's radius ratio [S1, unofficial].
6.  **Apply Displacement:**
    *   After checking all 27 voxels and their contained particles, add `deltaPosition` to `particlePosition.rgb` [S1, unofficial].
    *   Write the updated position to `positionBufferOUT[index1D]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
NUM_OFFSETS = 27
OFFSET_ARRAY = [
    (-1,-1,-1), (-1,-1,0), (-1,-1,1), (-1,0,-1), (-1,0,0), (-1,0,1), (-1,1,-1), (-1,1,0), (-1,1,1),
    (0,-1,-1), (0,-1,0), (0,-1,1), (0,0,-1), (0,0,0), (0,0,1), (0,1,-1), (0,1,0), (0,1,1),
    (1,-1,-1), (1,-1,0), (1,-1,1), (1,0,-1), (1,0,0), (1,0,1), (1,1,-1), (1,1,0), (1,1,1)
]

def calculate_displacements(position_buffer_in, indices_buffer, position_buffer_out, u_resolution, max_particles_per_voxel):
    num_particles = len(position_buffer_in)
    offsets = OFFSET_ARRAY
    
    for index1D in range(num_particles):
        # 1. Initialize delta position
        delta_position = vec3(0.0, 0.0, 0.0)
        
        # 2. Read input and compute grid position
        pos_in = position_buffer_in[index1D]
        particle_pos = vec3(pos_in.x, pos_in.y, pos_in.z)
        particle_radius_encoded = pos_in.w
        
        # Extract radius: r1 = floor(radius_encoded) / 4
        r1 = floor(particle_radius_encoded) / 4.0
        
        # Compute voxel grid position
        grid_pos = vec3(
            floor(particle_pos.x),
            floor(particle_pos.y),
            floor(particle_pos.z)
        )
        
        # 3. Iterate over 3x3x3 neighbor voxels
        for k in range(NUM_OFFSETS):
            offset = offsets[k]
            neighbor_voxel = vec3(
                grid_pos.x + offset.x,
                grid_pos.y + offset.y,
                grid_pos.z + offset.z
            )
            
            # Calculate linear voxel index
            voxel_index = (
                neighbor_voxel.x +
                neighbor_voxel.y * u_resolution +
                neighbor_voxel.z * u_resolution * u_resolution
            )
            
            # 4. Iterate over particles in the voxel
            # [G] indices_buffer is assumed to be a flat array where each voxel's 
            # particles are stored sequentially in contiguous blocks of max_particles_per_voxel.
            base_idx = voxel_index * max_particles_per_voxel
            for j in range(max_particles_per_voxel):
                neighbor_idx = indices_buffer[base_idx + j]
                if neighbor_idx < 0:
                    break
                    
                neighbor_pos_in = position_buffer_in[neighbor_idx]
                neighbor_pos = vec3(neighbor_pos_in.x, neighbor_pos_in.y, neighbor_pos_in.z)
                neighbor_radius_encoded = neighbor_pos_in.w
                
                # Extract neighbor radius
                r2 = floor(neighbor_radius_encoded) / 4.0
                
                # 5. Distance and Repulsion
                dist_vec = particle_pos - neighbor_pos
                r = length(dist_vec)
                
                # Avoid division by zero
                if r > 0:
                    separation = 0.5 * (r1 + r2)
                    
                    if r < separation:
                        norm_dist = normalize(dist_vec)
                        penetration = r - separation
                        
                        # Apply repulsion
                        weight = r2 / (r1 + r2)
                        delta_position -= penetration * norm_dist * weight
                        
        # 6. Apply displacement
        new_pos = particle_pos + delta_position
        position_buffer_out[index1D] = vec4(new_pos.x, new_pos.y, new_pos.z, particle_radius_encoded)
```

**Edge Cases and Pitfalls:**
*   **Zero Distance:** If `r` is 0 (particles at identical positions), `normalize` is undefined. The check `r > 0` prevents this [S1, unofficial].
*   **Radius Encoding:** The formula `r1 = floor(particlePosition.a) / 4` implies a specific integer packing of the radius into the `w` component. If the radius is not packed this way, the separation calculation will be incorrect [S1, unofficial].
*   **Boundary Conditions:** The 3x3x3 search assumes the grid boundaries are handled or that particles near the edge have neighbors outside the grid (which may be empty or require boundary conditions) [S1, unofficial].
*   **Precision:** Using `floor` for grid position and radius extraction can introduce quantization errors [S1, unofficial].

## Subtopics

### [Local Short-Range Repulsion](15114-local-short-range-repulsion.md)
Local Short-Range Repulsion is a particle distribution optimization step that treats repulsive interactions as local short-range forces to optimize particle distribution. It consists of searching for neighboring particle sets, calculating the repulsive force, and iterating the tangential repulsive force. This variant focuses on uniformity rather than just incompressibility, often using a distance threshold $d_0$ to push apart particles that are too close, defined by the constraint $D_{ij} = \min\{0, \|p_i - p_j\| - d_0\}$.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of particles and $K$ is the average number of particles per voxel (bounded by `maxParticlesPerVoxel` and the 27 voxel search). The grid lookup is $O(1)$ per particle [G].
*   **Memory Complexity:** $O(N + V)$, where $V$ is the number of voxels in the grid. Requires storage for positions, indices, and the grid structure [G].
*   **Strengths:** Efficient neighbor search via spatial hashing; explicit enforcement of incompressibility; simple implementation [S1, unofficial].
*   **Limitations:** Sensitive to grid resolution; requires careful tuning of `maxParticlesPerVoxel` and separation parameters; the specific radius encoding limits flexibility [S1, unofficial].
*   **When to use:** Real-time fluid simulation where performance is critical and approximate incompressibility is acceptable [S1, unofficial].
*   **When not to use:** High-fidelity scientific simulation requiring precise density conservation or complex boundary conditions not supported by the simple voxel grid [S1, unofficial].

## Background
The method originates from Particle-Based Fluid (PBF) simulation techniques, which use position-based dynamics to enforce incompressibility [S1, unofficial]. The implementation is found in the WebGPU Voxel Cone Tracing repository [S1, unofficial]. The concept of distance constraints for particle distribution is also discussed in the context of Gaussian Splashing, where such constraints promote uniform particle distribution [S2].

## Sources
[S1] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S2] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
