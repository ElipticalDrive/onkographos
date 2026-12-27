# Implicit Field Composition

Also called: Density Function Composition, Density Function for Scene Generation, Implicit Field Combination

## Overview
Implicit Field Composition constructs a single scalar field by combining multiple primitive fields (such as terrain, spheres, and cuboids) using Boolean-like operations (max, min, negation) [S1, S2, unofficial]. It solves the problem of defining complex, continuous geometry without discrete topological data by evaluating analytical filter functions at arbitrary points in space [S1, unofficial]. It sets itself apart from explicit surface definitions by allowing smooth morphing and organic blending of shapes through analytical composition [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A 3D position vector $\vec{x}$ (world coordinates).
- **Output**: A scalar value $f(\vec{x})$ representing the signed distance or implicit field value at that position.

**Data Structures**
No persistent data structures are required for the composition function itself. The method relies on evaluating stateless primitive functions.

**Primitive Field Functions**
The composition relies on three base primitives: Fractal Noise (Terrain), Sphere, and Cuboid.

1.  **Fractal Noise (Terrain)**
    Generates a heightmap-like scalar field.
    -   **Parameters**:
        -   `octaves`: Number of noise layers (typically 4) [S2, unofficial].
        -   `frequency`: Base frequency scaling (typically 0.5343) [S2, unofficial].
        -   `lacunarity`: Frequency multiplier per octave (typically 2.2324) [S2, unofficial].
        -   `persistence`: Amplitude multiplier per octave (typically 0.68324) [S2, unofficial].
        -   `SCALE`: Position scaling factor (typically $1/128$) [S2, unofficial].
    -   **Formula**:
        $$ N(\vec{p}) = 0.5 + 0.5 \sum_{i=0}^{octaves-1} \text{Perlin}(\vec{p}_i) \cdot a_i $$
        Where:
        -   $\vec{p}_0 = \vec{p}_{base} \cdot \text{SCALE} \cdot \text{frequency}$
        -   $\vec{p}_{i+1} = \vec{p}_i \cdot \text{lacunarity}$
        -   $a_0 = 1.0$
        -   $a_{i+1} = a_i \cdot \text{persistence}$
        -   $\vec{p}_{base}$ is the 2D horizontal position $(x, z)$ [S1, S2, unofficial].

2.  **Sphere**
    -   **Parameters**: Origin $\vec{o}$, Radius $r$.
    -   **Formula**:
        $$ S(\vec{x}) = \| \vec{x} - \vec{o} \| - r $$

3.  **Cuboid**
    -   **Parameters**: Origin $\vec{o}$, Half-dimensions $\vec{h}$.
    -   **Formula**:
        Let $\vec{l} = \vec{x} - \vec{o}$.
        Let $\vec{d} = (|l_x|, |l_y|, |l_z|) - \vec{h}$.
        Let $m = \max(d_x, d_y, d_z)$.
        Let $\vec{d}_{pos} = \max(\vec{d}, \vec{0})$ (component-wise).
        $$ C(\vec{x}) = \min(m, \| \vec{d}_{pos} \|) $$

**Composition Steps**
The final field $F(\vec{x})$ is computed by combining the primitives. Both sources use the same logical structure but differ in variable naming:
1.  Compute Terrain: $T(\vec{x}) = \vec{x}_y - 20 \cdot N(\vec{x}_{xz})$ [S1, S2, unofficial].
2.  Compute Sphere: $S(\vec{x})$ using Sphere function [S1, S2, unofficial].
3.  Compute Cuboid: $C(\vec{x})$ using Cuboid function [S1, S2, unofficial].
4.  Combine:
    $$ F(\vec{x}) = \max(-C(\vec{x}), \min(S(\vec{x}), T(\vec{x}))) $$
    This formula represents a Boolean union with the terrain (via min with terrain, effectively clipping), intersected with the negated cuboid (creating a hole or exclusion), and unioned with the sphere [S1, S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def implicit_field_composition(position: Vector3) -> float:
    # 1. Compute Terrain
    # Extract x, z for noise; use y for height offset
    noise_val = fractal_noise(
        octaves=4,
        frequency=0.5343,
        lacunarity=2.2324,
        persistence=0.68324,
        scale=1.0/128.0,
        position_2d=Vector2(position.x, position.z)
    )
    terrain = position.y - (20.0 * noise_val)

    # 2. Compute Sphere
    # Parameters from [S2, unofficial]: origin=(15, 2.5, 1), radius=16
    sphere_origin = Vector3(15.0, 2.5, 1.0)
    sphere_radius = 16.0
    sphere = vector_magnitude(position - sphere_origin) - sphere_radius

    # 3. Compute Cuboid
    # Parameters from [S2, unofficial]: origin=(-4, 10, -4), halfDimensions=(12, 12, 12)
    cuboid_origin = Vector3(-4.0, 10.0, -4.0)
    cuboid_half_dims = Vector3(12.0, 12.0, 12.0)
    
    local_pos = position - cuboid_origin
    abs_local = Vector3(abs(local_pos.x), abs(local_pos.y), abs(local_pos.z))
    d = abs_local - cuboid_half_dims
    
    m = max(d.x, max(d.y, d.z))
    
    # Component-wise max with 0
    d_pos = Vector3(max(d.x, 0.0), max(d.y, 0.0), max(d.z, 0.0))
    dist_d_pos = vector_magnitude(d_pos)
    
    cuboid = min(m, dist_d_pos)

    # 4. Combine
    # Formula: max(-cuboid, min(sphere, terrain))
    result = max(-cuboid, min(sphere, terrain))
    
    return result

def fractal_noise(octaves, frequency, lacunarity, persistence, scale, position_2d) -> float:
    p = position_2d * scale
    p *= frequency
    noise = 0.0
    amplitude = 1.0
    
    for i in range(octaves):
        # Perlin noise function assumed to return value in [-1, 1] or similar range
        # Note: Source [S2, unofficial] uses Perlin(p.x, p.y)
        noise += perlin_noise(p.x, p.y) * amplitude
        p *= lacunarity
        amplitude *= persistence
        
    # Final normalization to [0, 1] as per source formula 0.5 + 0.5 * sum
    # However, standard Perlin is often [-1, 1]. 
    # Source [S1, unofficial] formula: N = 0.5 + 0.5 * sum(...)
    # Source [S2, unofficial] code: noise += ...; Result: 0.5 + 0.5*noise
    # We assume the sum accumulates raw noise values.
    return 0.5 + 0.5 * noise
```

## Subtopics

### [Implicit Surface Primitives](1800-implicit-surface-primitives.md)
Represents geometry as the zero-level set of a scalar field. Sets itself apart by focusing on the analytical definition of shapes rather than their composition into a single field.

### [Signed Distance Function (SDF) Generation and Processing](5342-signed-distance-function-sdf-generation-and-processing.md)
Provides mechanisms to generate, smooth, and query SDF values. Builds on Implicit Field Composition by handling the specific processing required for dual contouring inputs.

### [Implicit Extrusion Fields](24148-implicit-extrusion-fields.md)
Generates 3D volumes by extruding 2D profiles along trajectories. Sets itself apart by allowing arbitrary free-form profiles and operating on general potential fields rather than strict distance fields.

## Operating characteristics
- **Time Complexity**: $O(O \cdot N)$ per query, where $O$ is the number of octaves in the noise function and $N$ is the number of primitives in the composition. The noise evaluation dominates if octaves are high.
- **Memory Complexity**: $O(1)$. No mesh or voxel data is stored; only primitive parameters are needed.
- **Strengths**: Infinite resolution; easy to modify geometry by changing parameters; no mesh artifacts.
- **Limitations**: No explicit topology; difficult to apply standard mesh-based optimizations (like occlusion culling based on bounding volumes without raycasting); performance degrades with complex compositions or high-octave noise.
- **When to use**: Real-time procedural generation, dual contouring inputs, scenes requiring infinite detail or dynamic modification.
- **When not to use**: When explicit mesh topology is required for physics or lighting, or when performance is critical and the geometry is static (pre-baking is better).

## Background
Implicit Field Composition is a technique used in procedural geometry generation and dual contouring implementations. It allows for the creation of complex scenes by combining simple analytical primitives. The method is exemplified in open-source dual contouring samples [S1, S2, unofficial].

## Sources
[S1] DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S2] DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
