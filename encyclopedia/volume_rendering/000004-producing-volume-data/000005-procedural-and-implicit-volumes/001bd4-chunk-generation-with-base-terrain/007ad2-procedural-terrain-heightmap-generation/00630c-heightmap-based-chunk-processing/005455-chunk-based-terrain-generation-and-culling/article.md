# Chunk-based Terrain Generation and Culling

Also called: MeshOctree Terrain Generation and Culling

## Overview
This method generates procedural terrain heightmaps and meshes for a chunked octree structure, dispatching work asynchronously based on camera proximity and Level of Detail (LOD) thresholds [S1, unofficial]. It integrates culling checks directly into the task dispatch pipeline to avoid processing invisible or outdated LOD levels [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera position ($P_{cam}$), terrain frequency parameter ($f$), maximum height ($H_{max}$), chunk position ($pos$), current LOD level ($lod$), maximum octree depth ($max\_depth$), LOD distance bounds array ($lod\_bounds$), LOD distance multiplier ($lod\_thresh$), and chunk resolution ($PCS$) [S1, unofficial].
- **Outputs:** A generated terrain chunk associated with an octree node, or a stale task marker if culling fails [S1, unofficial].

**Data Structures:**
- **Octree Node:** Contains a generation counter, a solid voxel count (`num_solid`), and data flags (`DataFlagsTerrainGenDirty`) [S1, unofficial].
- **Chunk:** Contains a grid mask (`grid.mask`) for solid voxel counting [S1, unofficial].
- **Task Queue:** `to_mesh_queue_` stores pending generation tasks indexed by chunk position and LOD [S1, unofficial].

**Numbered Steps:**
1. **Heightmap Generation:** For a chunk at position $(x, z)$ and LOD $lod$: Calculate scale $S = 2^{(max\_depth - lod)}$ [S1, unofficial]. Compute adjusted frequency $f_{adj} = f \times S$ [S1, unofficial]. Generate a 2D uniform grid of floats using FBM noise with dimensions $PCS \times PCS$, starting at grid coordinates $(x/S, z/S)$ [S1, unofficial]. Convert floats to heights using range $[0, H_{max}]$ [S1, unofficial].
2. **Culling Decision:** Determine if the chunk should be meshed [S1, unofficial]. Calculate distance from camera to chunk center: $d = \| P_{cam} - Center(pos, lod) \|$ [S1, unofficial]. Compare against threshold: $d \ge lod\_bounds[lod] \times lod\_thresh$ [S1, unofficial]. Let $mesh\_curr$ be true if the condition holds [S1, unofficial]. Let $mesh\_next$ be true if $lod = max\_depth$ OR $d \ge lod\_bounds[lod+1] \times lod\_thresh$ [S1, unofficial]. The chunk is eligible if $mesh\_curr \land (mesh\_curr \lor \neg mesh\_next)$ [S1, unofficial].
3. **Task Dispatch:** Iterate through `to_mesh_queue_` [S1, unofficial]. For each item, check if `MeshCurrTest(pos, lod)` returns false; if so, mark as stale and continue [S1, unofficial]. Check if `nodes.GetGeneration(lod, node_idx)` matches the task's expected `node_generation`; if not, mark as stale and continue [S1, unofficial]. Allocate a chunk and create a `TerrainGenTask` [S1, unofficial]. Detach the task to the thread pool [S1, unofficial].
4. **Task Execution:** Inside the detached task, check if the node's generation counter changed; if so, decrement the in-flight count and return [S1, unofficial]. Re-evaluate `MeshCurrTest(pos, lod)`; if false, decrement in-flight and return [S1, unofficial]. Call `ProcessTerrainTask` [S1, unofficial]. Get the node and update `node.num_solid` with `chunk.grid.mask.SolidCount()` [S1, unofficial]. Clear the `DataFlagsTerrainGenDirty` flag [S1, unofficial]. If `num_solid > 0`, call `ProcessMeshGenTask` and enqueue the mesh task; otherwise, just decrement the in-flight count [S1, unofficial].
5. **Node Allocation:** When a new node is required: Call `nodes.nodes[lod].AllocNode()` to get an index [S1, unofficial]. Get the node pointer and call `node.Reset()` [S1, unofficial]. Increment the generation counter via `nodes.GetGeneration(lod, ret)++` [S1, unofficial]. Call `node.Reset()` again to ensure a clean state [S1, unofficial].

**Formulas:**
- Scale: $S = 2^{(max\_depth - lod)}$ [S1, unofficial].
- Adjusted Frequency: $f_{adj} = f \times S$ [S1, unofficial].
- Culling Distance: $d = \| P_{cam} - Center(pos, lod) \|$ [S1, unofficial].
- Visibility Threshold: $d \ge lod\_bounds[lod] \times lod\_thresh$ [S1, unofficial].
- Eligibility: $mesh\_curr \land (mesh\_curr \lor \neg mesh\_next)$ [S1, unofficial].

**Parameters:**
- `terrain.freq`: Frequency multiplier for terrain noise, default $0.00005$ [S1, unofficial].
- `terrain.maxheight`: Maximum height value for terrain generation, default $10000$ [S1, unofficial].
- `lod_bounds_[lod]`: Distance threshold array for LOD levels [S1, unofficial].
- `lod_thresh`: Global LOD distance multiplier [S1, unofficial].
- `PCS`: Chunk pixel/vertex count per side [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Floating-point comparisons for distance thresholds should account for epsilon when chunks are exactly at the boundary [G].
- Boundaries: Grid coordinates $(x/S, z/S)$ must handle negative chunk positions correctly by using signed division [G].
- Degenerate Input: If $lod > max\_depth$, the scale becomes fractional; the method assumes $lod \le max\_depth$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def should_mesh_chunk(pos, lod, cam_pos, lod_bounds, lod_thresh, max_depth):
    center_x = pos.x + 0.5
    center_z = pos.z + 0.5
    dist = ((cam_pos.x - center_x)**2 + (cam_pos.z - center_z)**2)**0.5
    threshold = lod_bounds[lod] * lod_thresh
    return dist >= threshold

def generate_heightmap(pos, lod, max_depth, freq, max_height, pcs):
    scale = 1 << (max_depth - lod)
    adj_freq = freq * scale
    start_x = pos.x / scale
    start_z = pos.z / scale
    # Generate uniform 2D grid [G]
    grid = [[0.0] * pcs for _ in range(pcs)]
    for i in range(pcs):
        for j in range(pcs):
            grid[i][j] = fbm_noise(start_x + i / pcs, start_z + j / pcs, adj_freq)
    # Convert to heights [G]
    heights = [[max(0.0, min(max_height, v)) for v in row] for row in grid]
    return heights

def dispatch_terrain_tasks(to_mesh_queue, nodes, cam_pos, lod_bounds, lod_thresh, max_depth):
    for item in to_mesh_queue:
        pos, lod, node_generation = item
        if not should_mesh_chunk(pos, lod, cam_pos, lod_bounds, lod_thresh, max_depth):
            item.mark_stale()
            continue
        node_idx = nodes.get_node_idx(pos, lod)
        current_gen = nodes.get_generation(lod, node_idx)
        if current_gen != node_generation:
            item.mark_stale()
            continue
        chunk = allocate_chunk()
        task = TerrainGenTask(pos, lod, chunk, node_generation)
        thread_pool.detach(task)

def execute_terrain_task(task, nodes, mesh_queue):
    node_idx = nodes.get_node_idx(task.pos, task.lod)
    current_gen = nodes.get_generation(task.lod, node_idx)
    if current_gen != task.expected_generation:
        nodes.decrement_in_flight()
        return
    if not should_mesh_chunk(task.pos, task.lod, nodes.cam_pos, nodes.lod_bounds, nodes.lod_thresh, nodes.max_depth):
        nodes.decrement_in_flight()
        return
    ProcessTerrainTask(task.chunk)
    node = nodes.get_node(task.lod, node_idx)
    node.num_solid = task.chunk.grid.mask.solid_count()
    node.clear_flag(DataFlagsTerrainGenDirty)
    if node.num_solid > 0:
        mesh_queue.enqueue(ProcessMeshGenTask(task.pos, task.lod))
    else:
        nodes.decrement_in_flight()

def allocate_new_node(nodes, lod):
    node_idx = nodes.nodes[lod].alloc_node()
    node = nodes.get_node(lod, node_idx)
    node.reset()
    nodes.increment_generation(lod, node_idx)
    node.reset()
    return node_idx

# Helper definitions to satisfy self-contained requirement [G]
class Chunk:
    def __init__(self): self.grid = type('Grid', (), {'mask': type('Mask', (), {'solid_count': lambda: 0})()})()
class TerrainGenTask:
    def __init__(self, pos, lod, chunk, gen): self.pos, self.lod, self.chunk, self.expected_generation = pos, lod, chunk, gen
def fbm_noise(x, y, freq): return (x * freq + y * freq) % 1.0
def allocate_chunk(): return Chunk()
def ProcessTerrainTask(chunk): pass
def ProcessMeshGenTask(pos, lod): pass
DataFlagsTerrainGenDirty = 0x1
class ThreadPool:
    def detach(self, task): pass
```

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the referenced repository [S1, unofficial].

## Sources
[S1] tonadr1022/vulkan_voxels, https://github.com/tonadr1022/vulkan_voxels, fetched 2026-10-27 (unofficial)
