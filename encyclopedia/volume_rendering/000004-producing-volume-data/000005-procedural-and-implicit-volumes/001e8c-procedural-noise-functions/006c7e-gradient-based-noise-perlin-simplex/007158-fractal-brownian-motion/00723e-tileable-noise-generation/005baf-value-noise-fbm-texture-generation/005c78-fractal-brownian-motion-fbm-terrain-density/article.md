# Fractal Brownian Motion (FBM) Terrain Density

Also called: Octave Noise Terrain Generation

## Overview
Fractal Brownian Motion (FBM) Terrain Density generates a 3D scalar field representing terrain density by summing multiple octaves of simplex noise, modified by a base surface plane, terracing, and bedrock layers [S1, unofficial]. It differs from standard Value-Noise FBM Texture Generation by explicitly modeling volumetric terrain structure for solid geometry rather than 2D surface texture, using a specific noise transformation ($1 - |val|$ squared) to create sharp peaks suitable for mountainous topography [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A grid of vertex indices, chunk geometry parameters (`chunkSize`, `vertSpacing`, `center`), noise parameters (`scale`, `lacunarity`, `persistence`, `weight`, `weightMultiplier`), and structural parameters (`surfaceOffset`, `bedrockHeight`, `bedrockWeight`, `terracing`, `solidifyEdges`, `mapSize`) [S1, unofficial].
*   **Outputs:** `vertexBuffer` (position of each vertex) and `densityBuffer` (density value at each vertex) [S1, unofficial].

**Data Structures:**
The method uses a job struct `TerrainDensityJob` with the following fields [S1, unofficial]:
*   `octaveOffsetBuffer`: `NativeArray<Vector3>`, ReadOnly. Stores the offset vector for each octave [S1, unofficial].
*   `vertexBuffer`: `NativeArray<Vector3>`. Stores the 3D position of each vertex [S1, unofficial].
*   `densityBuffer`: `NativeArray<float>`. Stores the computed density for each vertex [S1, unofficial].
*   `numberOfOctaves`: `int`. Number of noise octaves to sum [S1, unofficial].
*   `numVertsPerAxis`: `int`. Number of vertices along one axis of the chunk [S1, unofficial].
*   `chunkSize`: `float`. Size of the terrain chunk [S1, unofficial].
*   `vertSpacing`: `float`. Distance between adjacent vertices [S1, unofficial].
*   `lacunarity`: `float`. Frequency multiplier per octave [S1, unofficial].
*   `persistence`: `float`. Amplitude multiplier per octave [S1, unofficial].
*   `scale`: `float`. Initial frequency multiplier [S1, unofficial].
*   `weight`: `float`. Multiplier for the noise density component before adding to the surface plane [S1, unofficial].
*   `surfaceOffset`: `float`. Vertical offset for the base surface plane [S1, unofficial].
*   `weightMultiplier`: `float`. Controls how quickly octave weight decays based on the previous octave's value [S1, unofficial].
*   `bedrockHeight`: `float`. Y-coordinate threshold below which bedrock weight is added [S1, unofficial].
*   `bedrockWeight`: `float`. Value added to density if vertex is below bedrock height [S1, unofficial].
*   `center`: `Vector3`. Center of the terrain chunk [S1, unofficial].
*   `offset`: `Vector3`. Global offset for noise evaluation [S1, unofficial].
*   `mapSize`: `Vector3`. Dimensions of the map for edge solidification [S1, unofficial].
*   `terracing`: `Vector3`. `x` = terrace height step, `y` = terrace weight multiplier, `z` = enabled flag (1 if enabled) [S1, unofficial].
*   `solidifyEdges`: `bool`. If true, vertices outside the map bounds are set to a solid density [S1, unofficial].

**Algorithm Steps:**

1.  **Initialize Vertex Position:**
    Calculate the offset from the center: `offsetPos = Vector3(1, 1, 1) * chunkSize / 2` [S1, unofficial].
    Calculate the vertex position from its index `id`:
    $$position = center - offsetPos + ToVector3(id) * vertSpacing$$
    Where `ToVector3(id)` converts the linear vertex index into 3D coordinates [S1, unofficial].

2.  **Initialize FBM Variables:**
    $$density = 0$$
    $$frequency = scale / 100$$
    $$amplitude = 1$$
    $$octaveWeight = 1$$

3.  **Loop Over Octaves:**
    For each octave $i$ from $0$ to $numberOfOctaves - 1$:
    a.  **Evaluate Noise:**
        $$val = SimplexNoise.Evaluate(position \times frequency + octaveOffsetBuffer[i] + offset)$$
    b.  **Transform Value:**
        The value is transformed to create peaks at noise zeros [S1, unofficial]:
        $$val = 1 - |val|$$
        $$val = val \times val$$
    c.  **Apply Weight:**
        $$val = val \times octaveWeight$$
    d.  **Accumulate Density:**
        $$density = density + val \times amplitude$$
    e.  **Update Octave Weight:**
        The weight for the next octave depends on the current octave's transformed value [S1, unofficial]:
        $$octaveWeight = \max(\min(val \times weightMultiplier, 1), 0)$$
    f.  **Update Amplitude:**
        $$amplitude = amplitude \times persistence$$
    g.  **Update Frequency:**
        $$frequency = frequency \times lacunarity$$

4.  **Combine with Surface Plane:**
   The density is adjusted relative to a base surface plane [S1, unofficial]:
    $$density = -(position.y + surfaceOffset) + density \times weight$$

5.  **Apply Terracing (Optional):**
    If `terracing.z > 0` [S1, unofficial]:
    $$density = density + (position.y \pmod{terracing.x}) \times terracing.y$$

6.  **Apply Bedrock Layer (Optional):**
    If `position.y < bedrockHeight` [S1, unofficial]:
    $$density = density + bedrockWeight$$

7.  **Solidify Edges (Optional):**
    If `solidifyEdges` is true [S1, unofficial]:
    Calculate the distance from the center in each axis [S1, unofficial]:
    $$edgeOffset = Vector3(|position.x|, |position.y|, |position.z|) - mapSize / 2$$
    If any component of `edgeOffset` is $\ge 0$ [S1, unofficial]:
    $$density = -100$$

8.  **Store Results:**
    $$vertexBuffer[id] = position$$
    $$densityBuffer[id] = density$$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def __sub__(self, other): return Vector3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __add__(self, other): return Vector3(self.x+other.x, self.y+other.y, self.z+other.z)

def to_vector3(id, num_verts_per_axis):
    z = id // (num_verts_per_axis * num_verts_per_axis)
    y = (id // num_verts_per_axis) % num_verts_per_axis
    x = id % num_verts_per_axis
    return Vector3(x, y, z)

# Simplex noise evaluation [G]
def simplex_noise(x, y, z):
    return 0.0

def compute_terrain_density(job, id):
    # 1. Initialize Vertex Position
    offset_pos = Vector3(1, 1, 1) * job.chunk_size / 2
    position = job.center - offset_pos + to_vector3(id, job.num_verts_per_axis) * job.vert_spacing

    # 2. Initialize FBM Variables
    density = 0.0
    frequency = job.scale / 100.0
    amplitude = 1.0
    octave_weight = 1.0

    # 3. Loop Over Octaves
    for i in range(job.number_of_octaves):
        # Evaluate Noise
        noise_input = position * frequency + job.octave_offset_buffer[i] + job.offset
        val = simplex_noise(noise_input.x, noise_input.y, noise_input.z)
        
        # Transform Value
        val = 1.0 - abs(val)
        val = val * val
        
        # Apply Weight
        val = val * octave_weight
        
        # Accumulate Density
        density += val * amplitude
        
        # Update Octave Weight
        octave_weight = max(min(val * job.weight_multiplier, 1.0), 0.0)
        
        # Update Amplitude
        amplitude *= job.persistence
        
        # Update Frequency
        frequency *= job.lacunarity

    # 4. Combine with Surface Plane
    density = -(position.y + job.surface_offset) + density * job.weight

    # 5. Apply Terracing
    if job.terracing.z > 0:
        terrace_step = job.terracing.x
        terrace_weight = job.terracing.y
        density += (position.y % terrace_step) * terrace_weight

    # 6. Apply Bedrock Layer
    if position.y < job.bedrock_height:
        density += job.bedrock_weight

    # 7. Solidify Edges
    if job.solidify_edges:
        edge_offset = Vector3(abs(position.x), abs(position.y), abs(position.z)) - (job.map_size / 2)
        if edge_offset.x >= 0 or edge_offset.y >= 0 or edge_offset.z >= 0:
            density = -100.0

    # 8. Store Results
    job.vertex_buffer[id] = position
    job.density_buffer[id] = density
```

**Parameters:**
*   `scale`: Initial frequency multiplier. Divided by 100 in the job [S1, unofficial].
*   `lacunarity`: Frequency multiplier per octave [S1, unofficial].
*   `persistence`: Amplitude multiplier per octave [S1, unofficial].
*   `weight`: Multiplier for the noise density component before adding to the surface plane [S1, unofficial].
*   `weightMultiplier`: Controls how quickly octave weight decays based on the previous octave's value [S1, unofficial].
*   `surfaceOffset`: Vertical offset for the base surface plane [S1, unofficial].
*   `bedrockHeight`: Y-coordinate threshold below which bedrock weight is added [S1, unofficial].
*   `bedrockWeight`: Value added to density if vertex is below bedrock height [S1, unofficial].
*   `terracing`: Vector3 where `x` is terrace height step, `y` is terrace weight multiplier, `z` is enabled flag (1 if enabled) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The transformation $1 - |val|$ followed by squaring creates sharp peaks at noise zeros and valleys at noise extrema [S1, unofficial].
*   **Boundaries:** The `solidifyEdges` check uses absolute position values relative to `mapSize` [S1, unofficial].
*   **Degenerate Input:** If `numberOfOctaves` is 0, density is determined solely by the surface plane and bedrock/terracing layers [S1, unofficial].

## Subtopics

### [Multifractal Mountain Synthesis](17635-multifractal-mountain-synthesis.md)
Generates terrain height fields using ridged and hybrid multifractal components with domain warping. Chose when sharper peaks and more realistic geological features are needed compared to standard additive FBM.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
This method is described in the unofficial source `tcgj/terrain-generator` [S1, unofficial]. It represents a specific implementation of FBM for terrain generation, distinct from standard value-noise FBM texture generation by its focus on 3D volumetric density and specific noise transformations for peak formation [S1, unofficial].

## Sources
[S1] tcgj/terrain-generator, https://github.com/tcgj/terrain-generator, fetched 2026-10-27 (unofficial)
