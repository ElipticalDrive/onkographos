# Out-of-core brick-based volume rendering

Also called: Brick pyramid rendering, Volume virtualization

## Overview
Out-of-core brick-based volume rendering is a technique for interactively rendering multi-gigabyte volumetric datasets within a fixed, modest GPU memory budget by decoupling logical 3D grid coordinates from physical GPU memory [S1, unofficial]. It solves the problem of monolithic data loading, which is impractical for large datasets, by streaming only the visible subset of data (bricks) from a server to the GPU on demand [S1, unofficial]. It sets itself apart from monolithic download approaches by streaming only visible bricks via HTTP range reads, avoiding the need to download the entire dataset before rendering a single pixel [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-processed volumetric dataset stored as a brick pyramid on a server (e.g., HTTP/S3), a camera view (position, direction, field of view), and a fixed-size GPU page cache [S1, unofficial].
*   **Output:** A rendered 2D image frame [G].

**Data Structures:**
1.  **Brick Pyramid:** A multi-resolution hierarchy where the finest level contains the full-resolution data, and coarser levels are downsampled versions [S1, unofficial]. The volume is split into fixed-size chunks called bricks [S1, unofficial].
    *   **Logical Brick Size:** $64^3$ voxels [S1, unofficial].
    *   **Physical Brick Size:** $66^3$ voxels (the extra layer facilitates interpolation during sampling) [S1, unofficial].
    *   **Storage:** Compressed binary blobs (e.g., Sharded binary or OME-Zarr) [S1, unofficial].
2.  **Indirection Texture:** A compact 2D or 3D texture that maps each logical brick coordinate in the pyramid to its current physical location (cache slot index) in the GPU page cache [S1, unofficial].
3.  **GPU Page Cache (Atlas):** A fixed-size pool of memory slots for storing decompressed bricks [S1, unofficial].
    *   **Default Size:** 512 slots [S1, unofficial].
    *   **Scalable Size:** Up to $768^3$ or $1024^3$ slots for larger volumes or high-DPI screens [S1, unofficial].
    *   **VRAM Footprint:** Approximately 300 MB for 512 slots with 16-bit data, remaining fixed regardless of total dataset size [S1, unofficial].

**Algorithm Steps:**

1.  **Pre-processing (Offline):** Split the source dataset into fixed-size $64^3$ chunks [S1, unofficial]. Generate downsampled LOD levels to create the brick pyramid [S1, unofficial]. Compress the bricks and store them server-side [S1, unofficial].
2.  **Runtime Initialization:** Initialize the GPU page cache with empty slots [G]. Initialize the indirection texture to map logical coordinates to cache slots [G].
3.  **View Frustum Culling and Brick Selection:** Identify the logical brick coordinates that intersect the current camera view frustum [G]. Determine the appropriate LOD level for each brick based on distance from the camera (coarse LOD for far bricks, fine LOD for near bricks) [S1, unofficial].
4.  **Data Fetching and Caching:** For each selected brick not currently in the cache: Request the brick from the server using HTTP range-reads (partial content retrieval) [S1, unofficial]. Decompress the brick asynchronously in dedicated worker threads [S1, unofficial]. Upload the decompressed data to an available slot in the GPU page cache [S1, unofficial]. Update the indirection texture: map the logical brick coordinate to the new cache slot index [S1, unofficial]. **Eviction:** If the cache is full, evict the least recently used (LRU) bricks [S1, unofficial]. Update the indirection texture to remove the mapping for evicted bricks [G].
5.  **Ray Marching (Compute Shader):** For each pixel, cast a ray $r(t) = \mathbf{o} + t\mathbf{d}$ [G]. For each sample point $\mathbf{p}$ along the ray: Calculate the logical brick coordinate $\mathbf{b}_{log}$ containing $\mathbf{p}$ [G]. Sample the indirection texture at normalized box coordinates corresponding to $\mathbf{b}_{log}$ to retrieve the cache slot index $s$ [S1, unofficial]. If $s$ is valid (brick is in cache): Calculate the local coordinates $\mathbf{p}_{local}$ within the brick [G]. Perform density lookup in the brick data at $\mathbf{p}_{local}$ [S1, unofficial]. If $s$ is invalid (brick is not in cache): Skip the sample or trigger a synchronous fetch depending on implementation [G]. Accumulate color and opacity based on the density values using standard volume rendering compositing [G].
6.  **Cache Update on Camera Move:** As the camera moves, repeat steps 3-5. The cache automatically updates by streaming new bricks and evicting old ones [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from evidence
BRICK_LOGICAL_SIZE = 64
BRICK_PHYSICAL_SIZE = 66
CACHE_SIZE = 512
MAX_DISTANCE = 1000.0
STEP_SIZE = 0.01

class IndirectionTexture:
    """Maps logical brick coordinates to cache slot indices."""
    def __init__(self):
        self.mapping = {}  # (brick_coord_tuple, lod) -> slot_index

    def sample(self, brick_coord, lod):
        key = tuple(brick_coord)
        return self.mapping.get(key, None)

    def write(self, brick_coord, lod, slot_index):
        key = tuple(brick_coord)
        self.mapping[key] = slot_index

    def remove(self, brick_coord, lod):
        key = tuple(brick_coord)
        if key in self.mapping:
            del self.mapping[key]

class BrickCache:
    """Fixed-size GPU page cache with LRU eviction."""
    def __init__(self, size):
        self.slots = [None] * size
        self.lru_order = []

    def get_or_fetch(self, brick_coord, lod, server_url):
        slot_index = indirection_texture.sample(brick_coord, lod)
        if slot_index is not None and self.slots[slot_index] is not None:
            self.update_lru(slot_index)
            return self.slots[slot_index], slot_index
        
        target_slot = self.find_or_evict_slot()
        compressed_data = http_range_read(server_url, brick_coord, lod)
        decompressed_data = decompress(compressed_data)
        
        self.slots[target_slot] = decompressed_data
        self.update_lru(target_slot)
        indirection_texture.write(brick_coord, lod, target_slot)
        
        return decompressed_data, target_slot

    def find_or_evict_slot(self):
        for i, slot in enumerate(self.slots):
            if slot is None:
                return i
        evicted_slot = self.lru_order.pop(0)
        self.slots[evicted_slot] = None
        return evicted_slot

    def update_lru(self, slot_index):
        if slot_index in self.lru_order:
            self.lru_order.remove(slot_index)
        self.lru_order.append(slot_index)

def determine_lod(point, camera_origin):
    dist_sq = sum((point[i] - camera_origin[i])**2 for i in range(3))
    if dist_sq < 2500: return 0
    elif dist_sq < 10000: return 1
    elif dist_sq < 40000: return 2
    else: return 3

def get_logical_brick_coord(point, lod):
    scale = 2 ** lod
    return [int(math.floor(point[i] / (BRICK_LOGICAL_SIZE * scale))) for i in range(3)]

def get_local_coord_in_brick(point, brick_coord, lod):
    scale = 2 ** lod
    brick_origin = [brick_coord[i] * BRICK_LOGICAL_SIZE * scale for i in range(3)]
    return [(point[i] - brick_origin[i]) / BRICK_PHYSICAL_SIZE for i in range(3)]

def sample_density(brick_data, local_p):
    idx = [int(p * (BRICK_PHYSICAL_SIZE - 1)) for p in local_p]
    return brick_data[idx[0]][idx[1]][idx[2]]

def http_range_read(url, coord, lod):
    return b"compressed_data"

def decompress(data):
    return [[[0.5 for _ in range(BRICK_PHYSICAL_SIZE)] for _ in range(BRICK_PHYSICAL_SIZE)] for _ in range(BRICK_PHYSICAL_SIZE)]

# Global instances
indirection_texture = IndirectionTexture()
brick_cache = BrickCache(CACHE_SIZE)
SERVER_URL = "http://server/volume"

def ray_march_pixel(camera_origin, camera_direction):
    t = 0.0
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    
    while t < MAX_DISTANCE and accumulated_alpha < 1.0:
        p = [camera_origin[i] + t * camera_direction[i] for i in range(3)]
        lod = determine_lod(p, camera_origin)
        brick_coord = get_logical_brick_coord(p, lod)
        brick_data, slot = brick_cache.get_or_fetch(brick_coord, lod, SERVER_URL)
        
        if brick_data is not None:
            local_p = get_local_coord_in_brick(p, brick_coord, lod)
            density = sample_density(brick_data, local_p)
            
            # Standard volume rendering accumulation [G]
            weight = 1.0 - math.exp(-density * STEP_SIZE)
            accumulated_color = [accumulated_color[i] + weight * density * (1.0 - accumulated_alpha) for i in range(3)]
            accumulated_alpha += weight * (1.0 - accumulated_alpha)
            
        t += STEP_SIZE
        
    return accumulated_color
```

**Parameters:**
*   **Brick Size:** $64^3$ logical voxels, $66^3$ physical voxels [S1, unofficial].
*   **Cache Size:** 512 slots (default), scalable to $768^3$ or $1024^3$ [S1, unofficial].
*   **VRAM Budget:** ~300 MB for 512 slots (16-bit data) [S1, unofficial].
*   **Max Dataset Size:** Tested up to $\sim 2048^3$ voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Texture Bandwidth:** Volume ray marching is texture bandwidth intensive [S1, unofficial]. Older or mobile GPUs may drop below 60 FPS at full resolution, requiring render scale reduction (e.g., 0.25 on GTX 1050) [S1, unofficial].
*   **Pre-processing Requirement:** Raw volume files cannot be rendered directly; they must be pre-processed and compressed, adding an offline ingestion step and increasing total storage requirements by ~15–20% [S1, unofficial].
*   **Network Dependency:** User experience is tied to internet connection quality [S1, unofficial]. Lack of smart pre-fetching or offline capabilities can cause stalls if the network is slow [S1, unofficial].
*   **Large Datasets:** Datasets larger than $\sim 2048^3$ voxels require manual adjustment of indirection table dimensions and page cache size, as the architecture has not been tested beyond this limit [S1, unofficial].

## Subtopics

### [I/O-Conscious Volume Rendering](6929-i-o-conscious-volume-rendering.md)
I/O-Conscious Volume Rendering is an out-of-core rendering technique that minimizes end-to-end rendering time by overlapping disk I/O with rendering computation using a data-driven execution model where data blocks are accessed as indivisible units. It sets itself apart from its siblings, such as [Out-of-core brick-based volume rendering](6288-out-of-core-brick-based-volume-rendering.md), by tightly integrating algorithm-specific prefetching with the ray casting traversal to ensure data is available exactly when needed, rather than relying on general-purpose disk prefetching or fixed memory budgets. Unlike program-driven approaches where the renderer controls the I/O, this method uses a dedicated prefetch thread that mirrors the ray caster's traversal logic to hide latency.

### Out-of-core bricking
Out-of-core bricking is a technique to create bricks of volumetric data along with a directed acyclic graph (DAG) of the relative distance of each brick along a single view direction [S2, unofficial]. Bricks are aligned with cropped subvolumes [S2, unofficial]. A heuristic is used to evaluate the coherency of a series of data slices, which are parsed into a set of bricks sized for rendering hardware [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources [S1, unofficial]. Performance depends on network latency, decompression speed, and GPU texture bandwidth [S1, unofficial].
*   **Memory Complexity:** Fixed $O(1)$ VRAM usage determined by cache slot count, independent of the total volumetric dataset size [S1, unofficial].
*   **Measured Performance:**
    *   **Chameleon Dataset (1024×1024×1080, 2160 MB):** First Render on M2: 544 ms, Zenfone: 655 ms. Data Streamed: M2 0.73 MB, Zenfone 0.77 MB. Atlas Occupancy: 2/512 (0.4%) [S1, unofficial].
    *   **Beechnut Dataset (1024×1024×1546, 3092 MB):** First Render on M2: 1079 ms, Zenfone: 2162 ms. Data Streamed: M2 1.10 MB, Zenfone 2.19 MB. Atlas Occupancy: 18/512 (4%) [S1, unofficial].
*   **Strengths:** Fixed VRAM footprint allows rendering of multi-GB datasets on consumer hardware [S1, unofficial]. Avoids monolithic download bottlenecks [S1, unofficial]. Leverages HTTP range reads for efficient partial data retrieval [S1, unofficial].
*   **Limitations:** Requires pre-processing and compression [S1, unofficial]. Dependent on network quality [S1, unofficial]. Lacks smart pre-fetching [S1, unofficial]. Limited tested dataset size ($\sim 2048^3$) [S1, unofficial]. Texture bandwidth intensive on older GPUs [S1, unofficial].
*   **When to Use:** Interactive visualization of large volumetric datasets in web environments (WebGPU) with limited GPU memory [S1, unofficial].
*   **When Not to Use:** Offline rendering without network access [S1, unofficial]. Scenarios requiring immediate full-volume rendering without streaming latency [S1, unofficial]. Datasets smaller than the overhead of the brick pyramid structure [S1, unofficial].

## Background
Out-of-core brick-based volume rendering is implemented in the Kiln project, a WebGPU-native out-of-core rendering system for large virtualized volumetric data [S1, unofficial]. It was developed by Martin Panknin and is integrated into the OME-NGFF ecosystem (v0.2.1+) as a recognized viewer for real-world OME-Zarr datasets [S1, unofficial]. The technique adapts out-of-core principles from scientific visualization and game engines (terrain tiles, virtual textures) to volumetric data in browser environments [S1, unofficial]. The project was accepted to the official OME-NGFF tools registry [S1, unofficial].

## Sources
[S1] Kiln: WebGPU-Native Out-of-Core Volume Rendering for Multi-GB Datasets, https://dev.to/mpanknin/kiln-webgpu-native-out-of-core-volume-rendering-for-multi-gb-datasets-2alb, fetched 2026-10-26 (unofficial)
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
