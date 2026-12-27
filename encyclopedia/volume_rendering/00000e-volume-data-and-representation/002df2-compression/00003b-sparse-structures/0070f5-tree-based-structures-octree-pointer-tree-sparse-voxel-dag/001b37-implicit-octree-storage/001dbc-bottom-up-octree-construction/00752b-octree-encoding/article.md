# Octree Encoding

Also called: Hierarchical spatial encoding, Macro voxel fusion

## Overview
Octree encoding is a spatial domain compression technique that organizes quantized volume data hierarchically using recursive spatial subdivision to fuse immediate neighboring voxels with identical values into macro voxels [S2, unofficial]. It solves the problem of storing and processing 3D grids of arbitrary size by representing empty areas in larger cells and object surfaces in smaller cells, allowing rays to reach object surfaces by traversing fewer cells compared to uniform spatial enumeration [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar array (volume data), typically quantized to reduce dynamic range [S2, unofficial].
*   **Output:** A hierarchical tree structure where nodes represent disjoint cuboids of geometrically decreasing size [S1].

**Data Structures:**
The structure is stored in two one-dimensional arrays: `NODE_STATUS` and `POINTER` [S1].
*   `NODE_STATUS`: Indicates the state of the node.
    *   `HOMO`: Homogeneous node (leaf). The value completely describes the region [S1].
    *   `HETERO-BRANCH`: Non-terminal node. Points to eight children.
    *   `HETERO-LEAF`: Non-homogeneous terminating node. Points to `OBJECT` array.
*   `POINTER`:
    *   For `HETERO-BRANCH`: Contains a pointer to another entry in `POINTER` (index of the first child) [S1].
    *   For `HETERO-LEAF`: Contains a pointer to an entry in the `OBJECT` array (which stores the actual data values for the heterogeneous region) [S1].
    *   For `HOMO`: Contents are irrelevant [S1].

**Algorithm Steps:**
1.  **Quantization:** Quantize the input volume data to attain voxel-level compression [S2, unofficial].
2.  **Organization:** Organize each time step of the quantized data into an octree structure [S2, unofficial].
3.  **Fusion (Bottom-Up):** Perform recursive fusing of immediate neighboring voxels with identical values to form macro voxels [S2, unofficial].
    *   This process is performed in a bottom-up manner [S2, unofficial].
    *   Continue until no more voxels or macro voxels can be merged [S2, unofficial].
    *   *Note:* A top-down method exists but is approximately two times slower [S2, unofficial].
4.  **Storage:** Store the resulting tree using the `NODE_STATUS` and `POINTER` arrays [S1].
    *   Optionally, store characterizing values (min, max, mean) in internal nodes to optimize rendering [S2, unofficial].
    *   For linear octrees, use as few as 1 bit per node to indicate if it is a leaf or not [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
HOMO = 0
HETERO_BRANCH = 1
HETERO_LEAF = 2

class Node:
    def __init__(self, status, value=None, children=None):
        self.status = status
        self.value = value
        self.children = children if children is not None else []

def group_into_octets(nodes):
    """Groups a flat list of nodes into chunks of 8."""
    return [nodes[i:i+8] for i in range(0, len(nodes), 8)]

def octree_encode(volume_data):
    """
    Encodes a 3D volume into an octree using bottom-up fusion.
    volume_data: 3D array of quantized values.
    Returns: node_status list, pointer list, object_data list.
    """
    node_status = []
    pointer = []
    object_data = []

    # Step 1: Create leaf nodes for all voxels
    # Each voxel becomes a HOMO node initially.
    current_level_nodes = [Node(status=HOMO, value=v) for v in volume_data.flatten()]

    # Step 2: Bottom-up fusion
    # Process levels from finest to coarsest
    while len(current_level_nodes) > 1:
        next_level_nodes = []
        octets = group_into_octets(current_level_nodes)

        for octet in octets:
            # Check if all 8 children are HOMO and have the same value
            if all(n.status == HOMO and n.value == octet[0].value for n in octet):
                # Fuse into a single HOMO macro voxel
                parent = Node(status=HOMO, value=octet[0].value)
                next_level_nodes.append(parent)
            else:
                # Create HETERO-BRANCH node
                branch = Node(status=HETERO_BRANCH)
                # Pointer logic: index in POINTER array points to first child
                branch.pointer = len(pointer)
                pointer.append(branch.pointer)
                next_level_nodes.append(branch)

        current_level_nodes = next_level_nodes

    # Finalize arrays
    # The sources describe a specific linear layout.
    # NODE_STATUS[i] corresponds to POINTER[i]
    # If HOMO, POINTER[i] is ignored.
    # If HETERO_BRANCH, POINTER[i] is index of first child in POINTER.
    # If HETERO_LEAF, POINTER[i] is index in OBJECT.
    for node in current_level_nodes:
        node_status.append(node.status)
        if node.status == HOMO:
            pointer.append(0) # Irrelevant
        elif node.status == HETERO_BRANCH:
            pointer.append(node.pointer)
        elif node.status == HETERO_LEAF:
            pointer.append(len(object_data))
            object_data.append(node.value)

    return node_status, pointer, object_data
```

**Parameters:**
*   **Node Status Codes:** `HOMO`, `HETERO-BRANCH`, `HETERO-LEAF` [S1].
*   **Bit Allocation:** As few as 1 bit per node for linear octrees to indicate leaf status [S2, unofficial].
*   **Optimum Levels:** There exists an optimum number of levels for octree encoding for which calculation time reaches its minimum [S1].

**Edge Cases and Pitfalls:**
*   **Vertical Traversing Cost:** Vertical traversing is expensive and frequent [S1].
*   **Error Tolerance:** For 8-bit data, fusing voxels based on error tolerance produces images generally not acceptable for visualization [S2, unofficial].
*   **Lack of Coherency:** The octree structure is very sensitive to lack of coherency [S1].

## Subtopics

### [Recursive Octree Network (RocNet)](8404-recursive-octree-network-rocnet.md)
RocNet is a deep recursive autoencoder network designed for the compression of 3D voxel data into a compact latent space. It solves the problem of storing and processing 3D grids of arbitrary size by recursively merging octants from leaves to root, representing the entire octree as a small 1D feature vector. Unlike O-CNN and OctNet which perform convolution across octant boundaries, RocNet restricts convolution to within octants, and unlike OGN which focuses on up-sampling from coarse grids, RocNet creates a grid-independent latent space for arbitrary-sized inputs.

## Operating characteristics
*   **Time Complexity:** Encoding time is significant [S1]. Octree encoding of the DNA model took 207 seconds, compared to 17 seconds for SEADS [S1]. Bottom-up construction is approximately two times faster than top-down [S2, unofficial].
*   **Memory Complexity:** Space overhead is bounded by $v/b$ where $v$ is total voxels and $b$ is bytes per internal node [S2, unofficial].
*   **Performance:** With respect to speed of calculation, the overhead time precludes any advantage of octree over spatial enumeration in scenes with low coherency [S1]. However, for scenes with high coherency and large empty areas, octree encoding allows rays to reach object surfaces by traversing fewer cells [S1].
*   **Strengths:** Reduces I/O costs, enables selective rendering, and achieves high compression for data with large coherent structures [S2, unofficial].
*   **Limitations:** Sensitive to lack of coherency; vertical traversing overhead can negate benefits; error-tolerance fusion degrades image quality for 8-bit data [S1][S2, unofficial].

## Background
Octree encoding was introduced as a method for accelerated ray-tracing and volume visualization [S1]. It was analyzed in the context of the Arts (Accelerated Ray-Tracing System) project, where it was compared against spatial enumeration (cell decomposition) [S1]. The technique was further applied to time-varying volume data visualization, where it was combined with difference encoding for temporal compression [S2, unofficial].

## Sources
[S1] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
[S2] NASA Technical Reports Server (NTRS) 19980217078: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/NASA_NTRS_Archive_19980217078, fetched 2026-10-26 (unofficial)
