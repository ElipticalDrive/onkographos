# Line-Based Pipe Volume Generation

Also called: Line-Based Cave Generation, Simplex Pipe Volume

## Overview
Generates a 3D volume density field along predefined line paths using OpenSimplex noise to create pipe-like cave structures, which are later meshed via marching cubes [S1, unofficial]. It differs from general noise-based density generation by anchoring the procedural noise to specific geometric line segments rather than evaluating noise over a uniform grid independently of geometry [S1, unofficial].

## How it works
**Inputs:**
- A set of line segments defined by nodes and properties [S1, unofficial].
- Voxel grid parameters: `_voxel.numVertex` (used for compute dispatch), `_voxel.numVoxel` (used for marching cubes dispatch), `_voxel.totalVertex`, and `_voxel.boundaryWorldPos` [S1, unofficial].
- Parameters: `isWorldSpaceNoise` (bool), `noiseIntensity` (float), `noiseScale` (float), `smoothingFactor` (float), `frequency` (float), `lacunarity` (float), `offset` (Vector3) [S1, unofficial].

**Outputs:**
- A density field stored in `_pointsBuffer` (ComputeBuffer, size `_voxel.totalVertex`, stride 16 bytes, Vector4) [S1, unofficial].
- A mesh generated via marching cubes from the density field [S1, unofficial].

**Data Structures:**
- `_pointsBuffer`: ComputeBuffer, size `_voxel.totalVertex`, stride 16 bytes (Vector4). Stores density values [S1, unofficial].
- `_linePropBuffer`: ComputeBuffer, size `_lineGenerator.line.Count`, stride 52 bytes. Stores line segment properties [S1, unofficial].
- `_nodePositionBuffer`: ComputeBuffer, size `_lineGenerator.node.Count`, stride 20 bytes. Stores node positions [S1, unofficial].

**Algorithm Steps:**
1. **Initialization**: Calculate thread group dimensions for the density shader dispatch.
   $$
   \text{numThreadGroup}.x = \lceil \frac{\text{numVertex}.x}{8} \rceil + 1
   $$
   $$
   \text{numThreadGroup}.y = \lceil \frac{\text{numVertex}.y}{8} \rceil + 1
   $$
   $$
   \text{numThreadGroup}.z = \lceil \frac{\text{numVertex}.z}{8} \rceil + 1
   $$
   Where `numVertex` refers to `_voxel.numVertex`, used specifically for compute shader dispatch sizing [S1, unofficial].

2. **Iteration**: Loop through the generated mesh objects (indexed by $i, j, k$).
   - Calculate offset for the current chunk:
     $$
     \text{offset}.x = i \times \text{boundaryWorldPos}.x
     $$
     $$
     \text{offset}.y = j \times \text{boundaryWorldPos}.y
     $$
     $$
     \text{offset}.z = k \times \text{boundaryWorldPos}.z
     $$
   - Calculate global index:
     $$
     \text{index} = i + (k \times \text{chunkCounts}.x) + (j \times (\text{chunkCounts}.x \times \text{chunkCounts}.z))
     $$
   - Set general shader inputs [S1, unofficial].

3. **Data Upload**:
   - Upload line properties to `_linePropBuffer` using `_lineGenerator.GetLineProps()` [S1, unofficial].
   - Upload node positions to `_nodePositionBuffer` using `_lineGenerator.GetNodes()` [S1, unofficial].

4. **Shader Configuration**:
   - Set buffers: `nodeProps` to `_nodePositionBuffer`, `lineProps` to `_linePropBuffer` [S1, unofficial].
   - Set parameters: `isWorldSpaceNoise`, `noiseIntensity`, `noiseScale`, `smoothingFactor`, `offset` [S1, unofficial].

5. **Density Generation Dispatch**:
   - Dispatch the density shader with calculated thread groups [S1, unofficial].

6. **Meshing**:
   - Dispatch marching cubes shader with `isoLevel` [S1, unofficial].
   - Read triangle count from `_meshBuffer` using `CopyCount` [S1, unofficial].
   - Retrieve triangles into a `Triangle` array [S1, unofficial].
   - Construct mesh vertices and indices [S1, unofficial].
   - Recalculate normals and refresh mesh filter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for the density generation and meshing pipeline
# Based on [S1, unofficial]

from math import ceil
from collections import namedtuple

Vector3 = namedtuple('Vector3', ['x', 'y', 'z'])
ChunkCounts = namedtuple('ChunkCounts', ['x', 'y', 'z'])

class ComputeBuffer:
    def __init__(self, size, stride):
        self.size = size
        self.stride = stride
        self.data = []
    def set_data(self, data):
        self.data = data
    def get_data(self, count, offset=0):
        return self.data[offset:offset+count]

def generate_line_based_pipe_volume(voxel, line_generator, density_shader, marching_cube_shader, iso_level, chunk_counts):
    num_threads = 8
    num_thread_group_x = int(ceil(voxel.numVertex.x / num_threads)) + 1
    num_thread_group_y = int(ceil(voxel.numVertex.y / num_threads)) + 1
    num_thread_group_z = int(ceil(voxel.numVertex.z / num_threads)) + 1
    
    for k in range(chunk_counts.z):
        for j in range(chunk_counts.y):
            for i in range(chunk_counts.x):
                offset = Vector3(
                    i * voxel.boundaryWorldPos.x,
                    j * voxel.boundaryWorldPos.y,
                    k * voxel.boundaryWorldPos.z
                )
                index = i + (k * chunk_counts.x) + (j * (chunk_counts.x * chunk_counts.z))
                
                # Set general shader inputs (not detailed in sources) [S1, unofficial]
                
                line_props = line_generator.get_line_props()
                node_positions = line_generator.get_nodes()
                line_prop_buffer.set_data(line_props)
                node_position_buffer.set_data(node_positions)
                
                density_shader.set_buffer(0, "nodeProps", node_position_buffer)
                density_shader.set_buffer(0, "lineProps", line_prop_buffer)
                density_shader.set_bool("isWorldSpaceNoise", True)
                density_shader.set_float("noiseIntensity", 1.0)
                density_shader.set_float("noiseScale", 1.0)
                density_shader.set_float("smoothingFactor", 0.5)
                density_shader.set_vector("offset", offset)
                
                density_shader.dispatch(0, num_thread_group_x, num_thread_group_y, num_thread_group_z)
                
                marching_cube_shader.set_buffer(0, "triangles", mesh_buffer)
                marching_cube_shader.set_float("isoLevel", iso_level)
                marching_cube_shader.dispatch(0, voxel.numVoxel.x, voxel.numVoxel.y, voxel.numVoxel.z)
                
                tri_count_buffer = ComputeBuffer(1, 4)
                tri_count_buffer.set_data([0])
                # Simulate CopyCount: copy count from mesh_buffer to tri_count_buffer
                tri_count_buffer.data[0] = len(mesh_buffer.data) // 3 
                
                num_tris = tri_count_buffer.data[0]
                triangles = mesh_buffer.get_data(num_tris)
                
                vert = [Vector3(0.0, 0.0, 0.0) for _ in range(num_tris * 3)]
                mesh_triangles = [0] * (num_tris * 3)
                
                for t in range(num_tris):
                    for v in range(3):
                        mesh_triangles[t * 3 + v] = t * 3 + v
                        vert[t * 3 + v] = triangles[t][v]
                
                # Standard mesh creation and assignment
                gen_mesh = ComputeBuffer(0, 0) # Placeholder for mesh object reference
                gen_mesh.clear()
                gen_mesh.set_vertices(vert)
                gen_mesh.set_triangles(mesh_triangles, 0)
                gen_mesh.recalculate_normals()
                # Standard mesh filter refresh
                gen_mesh.refresh_filter()

def set_general_inputs(shader):
    # Placeholder for setting other general inputs not detailed in sources [S1, unofficial]
    pass
```

**Parameters:**
- `isWorldSpaceNoise` (bool): Determines whether noise input coordinates use world space. If disabled, coordinates are automatically converted to the line's local coordinate system [S1, unofficial].
- `noiseIntensity` (float): Multiplier applied to the noise output to control density magnitude [S1, unofficial].
- `noiseScale` (float): Spatial scaling factor for the noise function [S1, unofficial].
- `smoothingFactor` (float): Range [0,1]. Used to smooth the generated density field [S1, unofficial].
- `frequency` (float): Fractal frequency parameter for multi-octave noise generation [S1, unofficial].
- `lacunarity` (float): Fractal lacunarity parameter controlling the gap between frequency octaves [S1, unofficial].
- `offset` (Vector3): Spatial offset applied per chunk during iteration [S1, unofficial].

**Edge Cases and Pitfalls:**
- Boundary/edge case issue occurs at the 0th line index during pipe volume generation [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Thread group dimensions are calculated as $\lceil \frac{\text{numVertex}}{8} \rceil + 1$ per axis, with 8 threads per group [S1, unofficial].
- **Memory Complexity**: Uses ComputeBuffers for points, line properties, and node positions. Buffer sizes are fixed to `_voxel.totalVertex`, `_lineGenerator.line.Count`, and `_lineGenerator.node.Count` respectively [S1, unofficial].
- **Strengths**: Efficiently generates complex pipe-like structures along predefined paths [S1, unofficial].
- **Limitations**: Potential issues at the 0th line index [S1, unofficial].

## Background
Originated in the `lineBasedCave_Simplex` project by sachPico, first committed on 16/04/2020 [S1, unofficial]. The algorithm was initially based on basic pipe volume generation and later updated to use OpenSimplex noise [S1, unofficial]. Auto-update mesh functionality was added on 20/04/2020, along with fixes for the pipe volume generation algorithm and the addition of world-space noise input options [S1, unofficial].

## Sources
[S1] sachPico/lineBasedCave_Simplex, https://github.com/sachPico/lineBasedCave_Simplex, fetched 2026-10-27 (unofficial)
