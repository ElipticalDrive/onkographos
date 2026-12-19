# Chunked Voxel Evaluation (Top-Down Procedural Generation)
Also called: Chunked Evaluation, Top-Down Procedural Generation

## Overview
This method generates voxel data on-demand by evaluating procedural objects per chunk, passing high-level parameters from the CPU to the GPU to derive local coordinates for rendering objects that span multiple chunks [S1, unofficial]. It differs from pre-baked generation by computing voxel values directly in the shader based on camera locality, allowing for seamless normal calculation through chunk redundancy [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A list of high-level object parameters (bounds, control points, thicknesses) defined in C++, a world seed for determinism, and the current camera position [S1, unofficial].
- **Output:** A voxel grid for each active chunk, generated in the GPU shader [S1, unofficial].

**Data Structures:**
- **Object Definition (C++):** Structs containing start/end points, control points, start/end thicknesses, and a computed bounding box [S1, unofficial].
- **Chunk Definition:** Contains start and end world-space coordinates defining its bounding box [S1, unofficial].
- **Shader Input:** A uniform buffer or array containing the list of active objects and their parameters [S1, unofficial].

**Numbered Steps:**
1. **Generate High-Level Structures (CPU):** Create a deterministic world map, then place cities, roads, and neighborhoods based on the seed [S1, unofficial]. Define objects (e.g., tree branches) with their geometric parameters in C++ [S1, unofficial].
2. **Compute Bounding Boxes (CPU):** For each object or branch, compute its world-space bounding box [S1, unofficial].
3. **Identify Active Chunks (CPU):** Determine which chunks intersect with the bounding box of each object [S1, unofficial].
4. **Pass Parameters to GPU (CPU):** Send the list of active objects and their parameters to the shader [S1, unofficial].
5. **Evaluate Voxel (GPU Shader):** For each voxel in the chunk:
   a. Determine the voxel's world-space coordinate [S1, unofficial].
   b. Derive the relative (object-space) coordinate from the bounding box [S1, unofficial].
   c. Determine where a given voxel is on the current object being rendered [S1, unofficial].
   d. Evaluate each object per chunk in the shader based on locality to the camera to generate the voxel representation [S1, unofficial].
6. **Render/Output:** Render the chunk within its bounds [S1, unofficial]. Chunks are generated with redundant voxels (approximately 1.25× the dimensions) to allow seamless normal calculation inside the shader [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
High-level bounds, control points, and thicknesses are described in C++ [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Seams:** Without redundant voxels, normal calculation at chunk boundaries will be discontinuous [S1, unofficial].
- **Redundancy Scaling:** Voxels are generated at approximately 1.25× the render dimensions to enable parallel chunk production without seams [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_world(seed):
    # Deterministic generation of world map, cities, roads, neighborhoods
    return deterministic_map_generation(seed)

def define_objects(world_map):
    objects = []
    for neighborhood in world_map.neighborhoods:
        obj = {
            'start_point': (0.0, 0.0, 0.0),
            'end_point': (10.0, 0.0, 0.0),
            'control_point': (5.0, 2.0, 0.0),
            'start_thickness': 1.0,
            'end_thickness': 0.5,
            'bounding_box': compute_bounding_box(obj)
        }
        objects.append(obj)
    return objects

def get_active_chunks(objects, chunk_grid):
    active_chunks = set()
    for obj in objects:
        for chunk in chunk_grid:
            if intersects(chunk.bounding_box, obj.bounding_box):
                active_chunks.add(chunk)
    return active_chunks

def evaluate_chunk(chunk, objects, camera_pos):
    chunk_voxels = []
    for voxel_pos in chunk.voxel_grid:
        # Derive relative coordinates from bounding box
        rel_pos = [voxel_pos[i] - chunk.bounding_box['min'][i] for i in range(3)]
        for obj in objects:
            if all(obj.bounding_box['min'][i] <= voxel_pos[i] <= obj.bounding_box['max'][i] for i in range(3)):
                # Determine where voxel is on current object
                # Evaluate based on locality to camera
                is_inside = determine_voxel_on_object(rel_pos, obj)
                if is_inside:
                    chunk_voxels.append(voxel_pos)
                    break
    return chunk_voxels

def determine_voxel_on_object(rel_pos, obj):
    # Specific geometric evaluation not given in sources [G]
    return True

# Helper definitions for completeness
def deterministic_map_generation(seed): return {}
def compute_bounding_box(obj): return {'min': (0,0,0), 'max': (10,10,10)}
def intersects(box1, box2): return True
```

## Subtopics

### [Chunk Redundancy for Seamless Normals](15485-chunk-redundancy-for-seamless-normals.md)
Generates chunks with redundant voxels beyond render bounds to allow seamless normal calculation inside the shader. Enables parallel chunk production without seams by expanding the generation domain relative to the rendering domain.

## Operating characteristics
- **Time Complexity:** O(N * M) where N is the number of voxels in the chunk and M is the number of active objects per chunk [S1, unofficial].
- **Memory Complexity:** O(M) for storing object parameters on the GPU [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of active objects and chunk size [S1, unofficial]. Redundant voxels increase memory usage by approximately 1.25× in dimensions [S1, unofficial].
- **Strengths:** On-demand generation, seamless normals, parallel chunk production, deterministic [S1, unofficial].
- **Limitations:** Requires GPU shader evaluation, redundant voxel generation [S1, unofficial].
- **When to use:** When on-demand generation and seamless normals are required [S1, unofficial].
- **When not to use:** When pre-baked data is preferred or GPU shader evaluation is not feasible [S1, unofficial].

## Background
Originated in the development of VoxelQuest, a voxel-based game engine [S1, unofficial]. The method was described in a blog post titled "How Does It Work?" in 2014 [S1, unofficial]. It is used in procedural voxel world generation where objects span multiple chunks and seamless normals are desired [S1, unofficial].

## Sources
[S1] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
