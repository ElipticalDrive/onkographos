# Request Buffer and Page Fault Handling

Also called: Page Fault Handling, Request Buffer

## Overview
This method handles cache misses on the GPU by emitting requests for missing octree nodes or bricks to a CPU-based Provider for streaming from system memory [S1, unofficial]. It differs from sibling methods by using a fixed-size per-node request buffer to decouple thread-local fault detection from global cache management, ensuring race-free compaction of homogeneous requests while explicitly handling the limitation that conflicting request types on the same node cannot be served simultaneously [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The current state of the node pool, the request buffer, and the localization buffers [S1, unofficial].
*   **Output:** Updated cache contents (loaded bricks or node tiles), updated node pool pointers, and updated localization buffers [S1, unofficial].

**Data Structures**
1.  **Request Buffer:** An array of 32-bit values, with one entry per node in the node pool [S1, unofficial].
    *   **Layout:** Bits [1:0] (2 bits) store a flag identifying the request type (children node tile or brick) [S1, unofficial]. Bits [31:2] (30 bits) store the position of the node tile in which the request is emitted [S1, unofficial].
2.  **Localization Buffers:** Two arrays, each with as many elements as there are node tiles in the page table [S1, unofficial].
    *   **Buffer 1:** Encodes the 3D position of the node in space using 3 floats between 0 and 1 [S1, unofficial].
    *   **Buffer 2:** Encodes the depth of the node in the octree tree [S1, unofficial].
    *   **Note:** These buffers are shared between nodes and bricks because a node is always linked to a brick [S1, unofficial].

**Numbered Steps**
1.  **Emission:** When a ray-casting thread encounters a page fault, it writes a 32-bit request value to the corresponding index in the Request Buffer [S1, unofficial]. The index corresponds to the node in the node pool [S1, unofficial]. The value contains the request type flag and the current node tile position [S1, unofficial].
2.  **Compaction:** The system compacts the Request Buffer into two separate arrays: one containing all brick requests and one containing all children node tile requests [S1, unofficial]. This step eliminates duplicates and prepares lists for the Provider [S1, unofficial].
3.  **Localization:** The Provider uses the Localization Buffers to map the compacted request indices to their physical locations in the octree (3D position and depth) [S1, unofficial].
4.  **Position Calculation:** To determine the specific position of the node within a node tile, the Provider calculates the remainder of the request index divided by 8 [S1, unofficial].
5.  **Serving:** The Provider fetches the required data (bricks or node tiles) from system memory, where `.brick` and `.node` files are preloaded [S1, unofficial].
6.  **Cache Insertion:** The fetched data is written to the $n$ least recently used (LRU) cache positions, where $n$ is the number of requests [S1, unofficial].
7.  **Pool Update:** For a brick request, the associated node in the node pool is updated to point to the new brick's position in the cache [S1, unofficial]. For a children node tile request, the parent node in the node pool is updated to point to the new child node tile [S1, unofficial].
8.  **Localization Update:** The Localization Buffers are updated at each render pass by the ray caster to reflect current node positions [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures
class Node:
    def __init__(self):
        self.brick_position = None
        self.child_tile_position = None
        self.parent = None

node_pool = [Node() for _ in range(num_nodes)]
request_buffer = [0] * num_nodes
localization_buffer_pos = [None] * num_node_tiles
localization_buffer_depth = [None] * num_node_tiles
cache_slots = []

def emit_request(node_index, request_type, node_tile_position):
    # request_type: 0 for children node tile, 1 for brick
    request_value = (node_tile_position << 2) | request_type
    request_buffer[node_index] = request_value

def compact_requests(request_buffer):
    brick_requests = []
    child_requests = []
    for node_idx, req_val in enumerate(request_buffer):
        if req_val != 0:
            req_type = req_val & 0x3
            node_tile_pos = req_val >> 2
            if req_type == 0:
                child_requests.append((node_idx, node_tile_pos))
            else:
                brick_requests.append((node_idx, node_tile_pos))
    return brick_requests, child_requests

def get_node_tile_details(request_index):
    pos_3d = localization_buffer_pos[request_index]
    depth = localization_buffer_depth[request_index]
    position_in_tile = request_index % 8
    return pos_3d, depth, position_in_tile

def fetch_brick_from_system_memory(node_tile_pos):
    # Simulates loading .brick file data for the given tile position
    return b"brick_data"

def fetch_node_tile_from_system_memory(node_tile_pos):
    # Simulates loading .node file data for the given tile position
    return b"node_tile_data"

def get_lru_slot():
    # Standard LRU eviction logic implementation [G]
    return 0

def serve_requests(brick_requests, child_requests):
    for node_idx, node_tile_pos in brick_requests:
        data = fetch_brick_from_system_memory(node_tile_pos)
        slot_idx = get_lru_slot()
        cache_slots[slot_idx] = data
        node_pool[node_idx].brick_position = slot_idx

    for node_idx, node_tile_pos in child_requests:
        data = fetch_node_tile_from_system_memory(node_tile_pos)
        slot_idx = get_lru_slot()
        cache_slots[slot_idx] = data
        parent_node = node_pool[node_idx].parent
        parent_node.child_tile_position = slot_idx
```

**Parameters**
*   **Request Buffer Size:** Equal to the number of nodes in the node pool [S1, unofficial].
*   **Request Type Bits:** 2 bits [S1, unofficial].
*   **Node Tile Position Bits:** 30 bits [S1, unofficial].
*   **Position-in-Tile Modulo:** 8 (implying 8 nodes per node tile) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Conflicting Requests:** The process does not allow two threads to emit two requests of different types (brick vs. children node tile) on the same node simultaneously [S1, unofficial]. If this occurs, one request overwrites the other and is not executed in the current pass [S1, unofficial]. The overwritten request will be emitted again in the next render pass [S1, unofficial]. This is considered unlikely to cause significant stalls because the other type of request is typically served in the previous pass [S1, unofficial].
*   **Race Conditions:** Race conditions are avoided for homogeneous requests (same type, same node) because threads write the same value to the same buffer location [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Compaction is linear with respect to the number of nodes in the node pool [S1, unofficial].
*   **Memory Complexity:** Requires a request buffer of size $N$ (number of nodes) and two localization buffers of size $M$ (number of node tiles) [S1, unofficial].
*   **Strengths:** Avoids race conditions in request emission without complex atomic operations for different request types [S1, unofficial].
*   **Limitations:** Cannot serve conflicting request types for the same node in the same pass, potentially requiring an extra render pass [S1, unofficial].
*   **When to use:** When using an octree-based out-of-core volume rendering system with a GPU ray caster and a CPU-based data provider [S1, unofficial].

## Background
This method was developed as part of a master's thesis at the University of Liège [S1, unofficial]. The approach builds on hierarchical grid traversal and residency octree concepts, specifically addressing the memory virtualization challenges of out-of-core rendering [S1, unofficial].

## Sources
[S1] Visual tools for computed tomography volume representation: large data visualisation and surface extraction, https://matheo.uliege.be/bitstream/2268.2/20388/6/MasterThesisS191269_report.pdf, fetched 2026-12-26 (unofficial)
