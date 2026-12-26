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
5. **Evaluate Voxel (GPU Shader):** For each voxel in the chunk: specify start and end coordinates in world space (bounding box) [S1, unofficial]. Derive the relative (object-space) coordinate from the bounding box [S1, unofficial]. Determine where a given voxel is on the current object being rendered [S1, unofficial]. Evaluate each object per chunk in the shader based on locality to the camera to generate the voxel representation [S1, unofficial].
6. **Render/Output:** Render the chunk within its bounds [S1, unofficial]. Chunks are generated with redundant voxels (approximately 1.25× the dimensions) to allow seamless normal calculation inside the shader [S1, unofficial].

**Formulas:**
Not given in the sources [S1, unofficial].

**Parameters:**
High-level bounds, control points, and thicknesses are described in C++ [S1, unofficial]. Typical values are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Seams:** Redundant voxels (~1.25× render dimensions) prevent discontinuous normal calculation at chunk boundaries [S1, unofficial].
- **Redundancy Scaling:** Voxels are generated at approximately 1.25× the render dimensions to enable parallel chunk production without seams [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_world(seed):
    # Deterministic generation of world map, cities, roads, neighborhoods [S1, unofficial]
    return {"seed": seed, "map": []}

def define_objects(world_map):
    objects = []
    for neighborhood in world_map["map"]:
        obj = {
            "start_point": (0.0, 0.0, 0.0),
            "end_point": (10.0, 0.0, 0.0),
            "control_point": (5.0, 2.0, 0.0),
            "start_thickness": 1.0,
            "end_thickness": 0.5
        }
        # Compute bounding box from parameters [G]
        min_x = min(obj["start_point"][0], obj["end_point"][0], obj["control_point"][0])
        min_y = min(obj["start_point"][1], obj["end_point"][1], obj["control_point"][1])
        min_z = min(obj["start_point"][2], obj["end_point"][2], obj["control_point"][2])
        max_x = max(obj["start_point"][0], obj["end_point"][0], obj["control_point"][0])
        max_y = max(obj["start_point"][1], obj["end_point"][1], obj["control_point"][1])
        max_z = max(obj["start_point"][2], obj["end_point"][2], obj["control_point"][2])
        obj["bounding_box"] = {"min": (min_x, min_y, min_z), "max": (max_x, max_y, max_z)}
        objects.append(obj)
    return objects

def get_active_chunks(objects, chunk_grid):
    active_chunks = set()
    for obj in objects:
        for chunk in chunk_grid:
            # Check AABB intersection [G]
            if (chunk["bbox"]["min"][0] <= obj["bounding_box"]["max"][0] and
                chunk["bbox"]["max"][0] >= obj["bounding_box"]["min"][0] and
                chunk["bbox"]["min"][1] <= obj["bounding_box"]["max"][1] and
                chunk["bbox"]["max"][1] >= obj["bounding_box"]["min"][1] and
                chunk["bbox"]["min"][2] <= obj["bounding_box"]["max"][2] and
                chunk["bbox"]["max"][2] >= obj["bounding_box"]["min"][2]):
                active_chunks.add(chunk)
    return active_chunks

def evaluate_chunk(chunk, objects, camera_pos):
    chunk_voxels = []
    rel_offset = chunk["bbox"]["min"]
    for x in range(chunk["size"][0]):
        for y in range(chunk["size"][1]):
            for z in range(chunk["size"][2]):
                world_pos = (chunk["bbox"]["min"][0] + x, chunk["bbox"]["min"][1] + y, chunk["bbox"]["min"][2] + z)
                # Derive relative coordinates from bounding box [S1, unofficial]
                rel_pos = (world_pos[0] - rel_offset[0], world_pos[1] - rel_offset[1], world_pos[2] - rel_offset[2])
                for obj in objects:
                    if (obj["bounding_box"]["min"][0] <= world_pos[0] <= obj["bounding_box"]["max"][0] and
                        obj["bounding_box"]["min"][1] <= world_pos[1] <= obj["bounding_box"]["max"][1] and
                        obj["bounding_box"]["min"][2] <= world_pos[2] <= obj["bounding_box"]["max"][2]):
                        # Determine where voxel is on current object [S1, unofficial]
                        # Evaluate based on locality to camera [S1, unofficial]
                        # Specific geometric evaluation not given in sources [G]
                        is_inside = True
                        if is_inside:
                            chunk_voxels.append(world_pos)
                            break
    return chunk_voxels
```

## Subtopics

### [Chunk Redundancy for Seamless Normals](15485-chunk-redundancy-for-seamless-normals.md)
Generates chunks with redundant voxels beyond render bounds to allow seamless normal calculation inside the shader. Enables parallel chunk production without seams by expanding the generation domain relative to the rendering domain.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Scales with the number of active objects and chunk size [S1, unofficial]. Redundant voxels increase memory usage by approximately 1.25× in dimensions [S1, unofficial].
- **Strengths:** On-demand generation, seamless normals, parallel chunk production, deterministic [S1, unofficial].
- **Limitations:** Requires GPU shader evaluation, redundant voxel generation [S1, unofficial].
- **When to use:** When on-demand generation and seamless normals are required [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method describes a top-down procedural generation pipeline where high-level structures are defined in C++ and voxel evaluation occurs in a GLSL shader based on camera locality [S1, unofficial]. Generation is deterministic based on a seed, proceeding from world maps to cities, roads, neighborhoods, and finally street and building layouts [S1, unofficial].

## Sources
[S1] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
