# Spatial Coherence Ray Grouping

Also called: Package Ray Grouping, Pattern Attribution of Node Sets

## Overview
Spatial Coherence Ray Grouping is a GPU-steered data loading technique that reduces CPU-GPU communication overhead by grouping neighboring rays into packages to exploit spatial coherence in voxel traversal [S1, unofficial]. Unlike methods requiring separate visibility passes, this approach unifies frustum containment, visibility, and LOD selection within the rendering kernel, offloading workload from the CPU [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of rays projected onto the image plane, organized into packages (e.g., 2x2 blocks) [S1, unofficial].
- Output: Rendered color per ray, plus supplementary node traversal information (indices) per package [S1, unofficial].

**Data Structures:**
- **Ray Package:** A group of $N$ rays organized in the image plane (typically $N=4$ for a 2x2 block) [S1, unofficial].
- **Node Index Buffer:** A fixed-size array storing traversal history for the package; for a 2x2 package, this buffer holds 48 node indices [S1, unofficial].
- **Ray State:** Each ray maintains a pointer or index into the node buffer to store its specific traversal sequence [G].

**Steps:**
1. **Group Rays:** Divide the image plane into packages of size $P \times P$ (e.g., $2 \times 2$) [S1, unofficial].
2. **Traverse and Collect:** For each ray in the package, perform volume traversal and store only the first $K$ node indices (e.g., $K=12$) [S1, unofficial].
3. **Pattern Attribution:** Assign distinct segments of the package's node index buffer to each ray based on its position within the package [S1, unofficial]. For a 2x2 package:
   - Upper-left ray stores the first 12 nodes [S1, unofficial].
   - Upper-right ray stores the second 12 nodes [S1, unofficial].
   - Lower-left ray stores the third 12 nodes [S1, unofficial].
   - Lower-right ray stores the fourth 12 nodes [S1, unofficial].
4. **Output:** Write the color and the full package node index buffer to the framebuffer, potentially using Multiple Render Targets if color and data are separated [S1, unofficial].

**Formulas:**
- Total node indices per package: $I_{total} = N_{rays} \times K_{nodes}$ [S1, unofficial].
- For $2 \times 2$ package: $I_{total} = 4 \times 12 = 48$ [S1, unofficial].

**Parameters:**
- Package size: Typically $2 \times 2$ [S1, unofficial].
- Nodes stored per ray: Typically 12 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Transparency:** Rays may traverse many nodes, but the buffer size is limited to the framebuffer output capacity, so only the first $K$ nodes are stored and deeper visibility information may be lost [S1, unofficial].
- **Buffer Overflow:** If $K$ is too small, critical visibility data may be truncated [S1, unofficial]. If $K$ is too large, memory bandwidth for the node buffer increases [G].
- **Precision:** Node indices must be packed efficiently to fit within framebuffer limits [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_ray_package(rays, package_size=2, nodes_per_ray=12, grid_size=10, voxel_size=1.0):
    # Output buffer for node indices, size = package_size * package_size * nodes_per_ray
    node_buffer = [0] * (package_size * package_size * nodes_per_ray)
    framebuffer_color = [0.0, 0.0, 0.0] * len(rays)
    
    for i, ray in enumerate(rays):
        # Calculate offset for this ray in the node buffer based on pattern attribution
        offset = i * nodes_per_ray
        visited_nodes = []
        
        # Standard volume traversal: step through grid cells until ray exits or limit reached [G]
        t = 0.0
        while t < 100.0 and len(visited_nodes) < nodes_per_ray:
            # Compute current cell coordinates
            cx = int((ray.origin[0] + t * ray.direction[0]) / voxel_size)
            cy = int((ray.origin[1] + t * ray.direction[1]) / voxel_size)
            cz = int((ray.origin[2] + t * ray.direction[2]) / voxel_size)
            # Check bounds
            if 0 <= cx < grid_size and 0 <= cy < grid_size and 0 <= cz < grid_size:
                node_id = cx * grid_size * grid_size + cy * grid_size + cz
                visited_nodes.append(node_id)
                # Front-to-back compositing [G]
                alpha = 0.5
                color = [0.2, 0.4, 0.6]
                framebuffer_color[i] = [c * (1 - alpha) + ac * alpha for c, ac in zip(framebuffer_color[i], color)]
            # Advance t by voxel size along the longest axis
            t += voxel_size / max(abs(ray.direction[0]), abs(ray.direction[1]), abs(ray.direction[2]))
            
        # Store collected indices into the package buffer
        for j in range(nodes_per_ray):
            node_buffer[offset + j] = visited_nodes[j] if j < len(visited_nodes) else -1
            
    return node_buffer, framebuffer_color
```

## Subtopics

### [Ray Aggregation (Packet Traversal)](12800-ray-aggregation-packet-traversal.md)
Ray aggregation (packet traversal) is a traversal strategy that exploits spatial coherence by grouping neighboring rays into packets to be processed as a single unit, reducing redundant traversal and intersection tests. It distinguishes itself from beam tracing by maintaining explicit ray representations throughout the process, and from single-ray traversal by batching rays to leverage register-level SIMD execution. Trade-offs are detailed in Operating characteristics.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Fixed per package. For a 2x2 package, 48 node indices are required per package [S1, unofficial].
- **Performance:** Reduces CPU-GPU data transfer volume by aggregating node information [S1, unofficial].
- **Strengths:** Unifies visibility and rendering; reduces CPU workload; exploits spatial coherence [S1, unofficial].
- **Limitations:** Limited buffer size restricts the number of nodes tracked per ray; transparency can cause many nodes to be traversed but not stored [S1, unofficial].
- **When to Use:** When spatial coherence is high and CPU-GPU bandwidth is a bottleneck [S1, unofficial].
- **When Not to Use:** When transparency causes excessive node traversal exceeding buffer capacity, or when full node history is required [S1, unofficial].

## Background
Introduced in the context of ray-guided streaming for efficient voxel rendering [S1, unofficial]. The method was motivated by the insight that neighboring rays visit similar nodes because a brick in a node projects onto several pixels [S1, unofficial]. It combines rendering and visibility update phases to reduce data sent to the CPU [S1, unofficial].

## Sources
[S1] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
