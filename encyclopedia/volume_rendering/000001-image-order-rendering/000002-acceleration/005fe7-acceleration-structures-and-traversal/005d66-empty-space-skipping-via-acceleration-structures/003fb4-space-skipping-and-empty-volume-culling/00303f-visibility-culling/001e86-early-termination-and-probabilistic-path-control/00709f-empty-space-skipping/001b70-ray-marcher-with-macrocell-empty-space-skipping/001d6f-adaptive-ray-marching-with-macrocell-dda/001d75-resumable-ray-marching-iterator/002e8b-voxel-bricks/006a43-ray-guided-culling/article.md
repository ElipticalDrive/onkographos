# Ray-Guided Culling

Also called: Dynamic Working Set Culling, On-the-Fly Brick Culling, Ray-Guided Culling Implementations

## Overview
Ray-guided culling is a volume rendering acceleration technique that constructs the working set of active data blocks (bricks) dynamically during the rendering pass, rather than pre-computing it on the CPU [S1]. It ensures that only bricks actually intersected by rays are downloaded to GPU memory, implicitly culling both occluded bricks and bricks outside the view frustum since no rays are generated outside the frustum [S1]. Unlike traditional culling methods that compute the working set prior to rendering, this approach requires on-demand handling of missing bricks during traversal [S1].

## How it works
**Inputs and Outputs:**
- Input: Ray parameters (origin, direction), hierarchical volume structure (e.g., octree/brickmap), transfer function (optional, for hybrid approaches) [S1].
- Output: Rendered image, updated working set of resident bricks in GPU memory [S1].
- Note: Exact input/output signatures are not specified in the sources.

**Data Structures:**
1. **Brickmap:** Hierarchical structure (e.g., octree) where leaf nodes represent bricks [S1]. Each node may carry a flag indicating memory residency [S1].
2. **Working Set:** Collection of brick IDs currently resident in GPU memory [S1].
3. **Missing Brick Request Buffer:** Stores requests for bricks not in memory. Implementations vary: Multiple Render Targets (MRT) [S1], GPU hash tables per image tile [S1], or lock-free hash tables [S1].

**Steps:**
1. Initialize an empty working set [S1].
2. For each ray, traverse the hierarchical structure [S1].
3. When a ray enters a brick's bounding box, check if the brick is in the working set [S1].
4. If present, march through the brick's voxels [S1].
5. If absent, detect the missing brick (via missing octree node or unmapped page table entry flag) and record a request [S1].
6. Process requests between frames or at synchronization points to fetch and upload bricks to GPU memory, adding them to the working set [S1].
7. Over multiple frames, the working set converges to include all necessary bricks, exploiting spatial and temporal coherence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
working_set = set()  # Brick IDs resident in GPU memory
missing_requests = []  # Brick IDs requested but not yet resident

def render_frame(rays, volume_structure):
    global working_set, missing_requests
    
    # 1. Process pending requests from previous frame
    for brick_id in missing_requests:
        data = fetch_brick_from_storage(brick_id)  # Standard CPU fetch
        upload_to_gpu(brick_id, data)              # Standard GPU copy
        working_set.add(brick_id)
    missing_requests.clear()
    
    # 2. Ray traversal
    for ray in rays:
        current_brick_id = None
        while ray.t < ray.max_t:
            current_brick_id = volume_structure.get_brick_id_at(ray.t)
            if current_brick_id is None:
                break  # Ray exited volume
            
            if current_brick_id not in working_set:
                # Brick missing: record request and skip to next brick
                missing_requests.append(current_brick_id)
                ray.t = current_brick_id.bbox.max_t(ray.origin)
            else:
                # Brick present: march through voxels
                while ray.t < current_brick_id.bbox.max_t(ray.origin):
                    sample = volume_structure.sample(ray)
                    ray.color += sample.alpha * (sample.color - ray.color)
                    ray.t += ray.step_size
                ray.t = current_brick_id.bbox.max_t(ray.origin)
    
    # 3. Report requests for next frame
    # Implementation varies: MRT [S1], GPU hash tables [S1], lock-free hash tables [S1]
    report_missing_bricks(missing_requests)

def report_missing_bricks(requests):
    # Writes requests to MRT, GPU hash table, or lock-free structure
    pass  # Implementation varies by paper [S1]

def fetch_brick_from_storage(brick_id):
    # CPU-side disk/network fetch
    pass

def upload_to_gpu(brick_id, data):
    # GPU memory allocation and copy
    pass
```

**Parameters:**
- **Tile Size:** In tile-based implementations, the viewport is divided into tiles. Not given in the sources.
- **Frames to Convergence:** The number of frames allowed for the working set to stabilize. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Missing Brick Detection:** The ray caster must reliably detect when a brick is not in memory by checking a flag in the brickmap or page table entry [S1].
- **Temporal Coherence:** Rapid camera movement causes cache misses; temporal coherence helps mitigate this [S1].
- **Concurrency:** GPU hash table implementations require handling concurrent writes from multiple threads, often using lock-free structures [S1].

## Subtopics

### CPU-Guided Hybrid Culling
Combines traditional CPU culling (transfer function, iso value, frustum) with ray-guided refinement. Visible nodes from the previous pass are refined, and GPU occlusion queries check visibility against depth [S1].

### MRT-Based Reporting
Uses Multiple Render Targets to report visited bricks over several frames, exploiting spatial and temporal coherence [S1].

### Tile-Based Hash Reporting
Divides the viewport into tiles and uses a GPU hash table per tile to report cache misses, ensuring all missing bricks are eventually reported [S1].

## Operating characteristics
- **Time Complexity:** Depends on the frequency of missing brick requests; steady state is efficient, initial frames have high overhead [S1].
- **Memory Complexity:** Proportional to visible bricks, not total volume size [S1].
- **Performance:** Reduces memory bandwidth by avoiding loading empty or occluded bricks [S1].
- **Strengths:** Implicit frustum and occlusion culling; scalable to datasets larger than GPU memory; adaptive to camera movement [S1].
- **Limitations:** Requires handling missing bricks; potential cache thrashing with rapid camera movement; synchronization overhead for brick fetching [S1].

## Background
Ray-guided culling was introduced as an alternative to traditional pre-computed working sets [S1]. Key implementations include:
- Gobbetti et al. [S1]: Hybrid approach using CPU culling and GPU occlusion queries to check node bounding boxes against the depth of the last visited sample.
- Crassin et al. [S1]: Pioneered MRT to report visited bricks over several frames, exploiting spatial and temporal coherence.
- Crassin et al. [S1]: Improved visitation reporting efficiency using CUDA.
- Hadwiger et al. [S1]: Divided viewport into tiles and used a GPU hash table per tile to report cache misses, ensuring all missing bricks are reported over frames.
- Fogal et al. [S1]: Used a similar tile-based approach with lock-free hash tables.

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
