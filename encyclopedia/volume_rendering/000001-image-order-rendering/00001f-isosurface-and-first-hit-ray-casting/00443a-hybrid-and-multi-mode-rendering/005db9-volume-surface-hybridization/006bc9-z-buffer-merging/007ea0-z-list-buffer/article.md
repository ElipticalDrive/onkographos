# Z-list-buffer
## Overview
The Z-list-buffer is a data structure used in hybrid volume rendering to store multiple depth samples per pixel, replacing the single-depth value of a standard Z-buffer [S1, unofficial]. It enables the simultaneous display of volumetric and polygonal objects by allowing multiple geometric samples to be recorded along a viewing ray, which is then combined with volume data based on depth information [S1, unofficial]. It differs from standard Z-buffer merging by explicitly maintaining a linked list of all relevant depth intersections rather than just the closest one, facilitating complex occlusion handling in hybrid scenes [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
*   Polygon geometry (vertices, faces) [S1, unofficial].
*   Maximum opacity threshold ($\alpha_{max}$) for early termination [S1, unofficial].
*   Viewing direction (front-to-back or reverse-order) [S1, unofficial].

**Outputs:**
*   A Z-list-buffer containing linked lists of depth, color, and opacity samples for each pixel [S1, unofficial].

### Data Structures
The data structure is organized as follows [S1, unofficial]:

1.  **ZlistNode**: Represents a single intersection sample [S1, unofficial].
    *   `Color`: 32-bit integer [S1, unofficial].
    *   `Opacity`: 8-bit integer [S1, unofficial].
    *   `Z`: Double-precision floating-point number (depth) [S1, unofficial].
    *   `Next`: Pointer to the next `ZlistNode` [S1, unofficial].

2.  **Zlist**: Represents the list of samples for a single pixel [S1, unofficial].
    *   `z_flag`: Double-precision floating-point number. Stores the depth of the last node that contributed to the accumulated opacity reaching $\alpha_{max}$ [S1, unofficial].
    *   `start`: Pointer to the head `ZlistNode` [S1, unofficial].

3.  **ZlistBuffer**: The global buffer [S1, unofficial].
    *   Array of `Zlist` indexed from $0$ to $numpixels - 1$ [S1, unofficial].

### Algorithm Steps
The algorithm integrates polygon rasterization with opacity accumulation to prune unnecessary depth samples [S1, unofficial].

1.  **Initialization**:
    *   For each pixel in the image, initialize its `Zlist` [S1, unofficial].
    *   Set `z_flag` based on viewing direction:
        *   **Front-to-back**: Initialize `z_flag` to the maximum possible floating-point value ($+\infty$) [S1, unofficial].
        *   **Reverse-order**: Initialize `z_flag` to the minimum possible negative floating-point value ($-\infty$) [S1, unofficial].

2.  **Rasterization and Insertion**:
    *   Scan-convert polygons into the Z-list-buffer [S1, unofficial].
    *   For each prospective node with depth $Z_{new}$:
        *   **Front-to-back**: Add the node to the `Zlist` only if $Z_{new} < z\_flag$ [S1, unofficial].
        *   **Reverse-order**: Add the node to the `Zlist` only if $Z_{new} > z\_flag$ [S1, unofficial].
    *   Maintain the list in increasing order of Z-values for front-to-back viewing [S1, unofficial].

3.  **Opacity Accumulation and Pruning**:
    *   After appending or inserting a node, traverse the `Zlist` from the `start` node [S1, unofficial].
    *   Accumulate opacity ($\alpha_{acc}$) along the list [S1, unofficial].
    *   Stop traversal if:
        *   $\alpha_{acc} \ge \alpha_{max}$, OR
        *   The end of the list is reached.

4.  **Post-Traversal Actions**:
    *   **If threshold reached**:
        *   Destroy all nodes in the list that appear after the last node visited during traversal [S1, unofficial].
        *   Update `z_flag` to the $Z$ value of the last node visited [S1, unofficial].
    *   **If threshold not reached**:
        *   Reset `z_flag` to the initial maximum (front-to-back) or minimum (reverse-order) floating-point value [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
MAX_FLOAT = float('inf')
MIN_FLOAT = float('-inf')

class ZlistNode:
    def __init__(self, color, opacity, z):
        self.color = color
        self.opacity = opacity
        self.z = z
        self.next = None

class Zlist:
    def __init__(self):
        self.start = None
        self.z_flag = MAX_FLOAT  # Default for front-to-back

def add_node_to_zlist(zlist, new_node, alpha_max, view_direction='front_to_back'):
    # 1. Check z_flag condition
    if view_direction == 'front_to_back':
        if new_node.z >= zlist.z_flag:
            return
    else: # reverse_order
        if new_node.z <= zlist.z_flag:
            return

    # 2. Insert node (maintaining sorted order by Z)
    prev = None
    curr = zlist.start
    while curr is not None and curr.z < new_node.z:
        prev = curr
        curr = curr.next
    
    new_node.next = curr
    if prev is None:
        zlist.start = new_node
    else:
        prev.next = new_node

    # 3. Traverse and accumulate opacity
    alpha_acc = 0.0
    last_valid_node = None
    curr = zlist.start
    
    while curr is not None:
        alpha_acc += curr.opacity
        last_valid_node = curr
        
        if alpha_acc >= alpha_max:
            break
        curr = curr.next

    # 4. Prune and update z_flag
    if alpha_acc >= alpha_max:
        if last_valid_node is not None:
            last_valid_node.next = None
            zlist.z_flag = last_valid_node.z
    else:
        if view_direction == 'front_to_back':
            zlist.z_flag = MAX_FLOAT
        else:
            zlist.z_flag = MIN_FLOAT

def initialize_zlist_buffer(zlist_buffer, view_direction):
    for zlist in zlist_buffer:
        zlist.start = None
        if view_direction == 'front_to_back':
            zlist.z_flag = MAX_FLOAT
        else:
            zlist.z_flag = MIN_FLOAT
```

### Edge Cases and Pitfalls
*   **Clipping**: If polygons are rendered per slab (interleaved with volume rendering), they must be clipped in 3D against each slab, adding computational overhead [S1, unofficial].
*   **Memory**: The size of each zlist is at most the number of geometric points falling upon the respective pixel [S1, unofficial].
*   **Rendering Order**: Polygons are typically rendered before volume data, but interleaving reduces memory requirements at the cost of 3D clipping [S1, unofficial].

## Operating characteristics
*   **Memory**: The structure requires storing a linked list per pixel, with each node holding color, opacity, and depth [S1, unofficial]. Memory usage scales with the number of geometric points per pixel [S1, unofficial].
*   **Time**: Rasterization follows standard scanline polygon scan-conversion algorithms using Edge Tables (ET) and Active Edge Tables (AET) [S1, unofficial]. The opacity traversal and pruning add overhead per pixel per intersection [S1, unofficial].
*   **Strengths**: Allows accurate hybrid rendering where volume and geometry interact correctly in depth [S1, unofficial].
*   **Limitations**: High memory usage compared to single-depth buffers; requires careful management of linked list nodes [S1, unofficial].

## Background
The Z-list-buffer was introduced in the context of hybrid shear-warp rendering to handle the general case where the number of polygon samples along a viewing ray is unknown [S1, unofficial]. It builds on standard scanline polygon scan-conversion algorithms using Edge Tables (ET) and Active Edge Tables (AET) [S1, unofficial]. The technique was proposed to overcome the limitations of standard Z-buffers in hybrid volume-surface rendering, where a single depth value is insufficient to represent the complex occlusion relationships between volumetric slices and polygonal geometry [S1, unofficial].

## Sources
[S1] Hybrid shear-warp rendering, http://jupidi.um.edu.my/index.php/MJCS/article/view/5781, fetched 2026-12-26 (unofficial)
