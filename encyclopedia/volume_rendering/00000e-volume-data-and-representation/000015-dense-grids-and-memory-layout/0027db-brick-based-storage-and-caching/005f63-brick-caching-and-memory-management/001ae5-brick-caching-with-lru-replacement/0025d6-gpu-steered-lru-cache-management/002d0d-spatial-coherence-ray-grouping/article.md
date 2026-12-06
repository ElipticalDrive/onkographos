# Spatial Coherence Ray Grouping

Also called: Package Ray Grouping, Pattern Attribution of Node Sets

## Overview
Spatial Coherence Ray Grouping is a GPU-steered data loading technique that reduces CPU-GPU communication overhead by grouping neighboring rays into packages to exploit spatial coherence in voxel traversal [S1, unofficial]. It sets itself apart from standard single-ray traversal by batching rays to leverage register-level SIMD execution and from beam tracing by maintaining explicit ray representations throughout the process . Unlike parent methods that may require separate visibility passes, this approach unifies frustum containment, visibility, and LOD selection within the rendering kernel, offloading workload from the CPU [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of rays projected onto the image plane, organized into packages (e.g., 2x2 blocks).
- Output: Rendered color per ray, plus supplementary node traversal information (indices) per package.

**Data Structures:**
- **Ray Package:** A group of $N$ rays (typically $N=4$ for a 2x2 block).
- **Node Index Buffer:** A fixed-size array storing traversal history. For a 2x2 package, this buffer holds $4 \times 12 = 48$ node indices [S1, unofficial].
- **Ray State:** Each ray maintains a pointer or index into the node buffer to store its specific traversal sequence.

**Steps:**
1. **Group Rays:** Divide the image plane into packages of size $P \times P$ (e.g., $2 \times 2$) [S1, unofficial].
2. **Traverse and Collect:** For each ray in the package, perform volume traversal. Instead of storing all visited nodes, store only the first $K$ node indices (e.g., $K=12$) [S1, unofficial].
3. **Pattern Attribution:** Assign distinct segments of the package's node index buffer to each ray based on its position within the package. For a 2x2 package:
   - Upper-left ray stores indices $0$ to $11$.
   - Upper-right ray stores indices $12$ to $23$.
   - Lower-left ray stores indices $24$ to $35$.
   - Lower-right ray stores indices $36$ to $47$ [S1, unofficial].
4. **Output:** Write the color and the full package node index buffer to the framebuffer (potentially using Multiple Render Targets if color and data are separated) [S1, unofficial].

**Formulas:**
- Total node indices per package: $I_{total} = N_{rays} \times K_{nodes}$
- For $2 \times 2$ package: $I_{total} = 4 \times 12 = 48$ [S1, unofficial].

**Parameters:**
- Package size: Typically $2 \times 2$ [S1, unofficial].
- Nodes stored per ray: Typically 12 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Transparency:** Rays may traverse many nodes, but the buffer size is limited. Only the first $K$ nodes are stored, potentially losing visibility information for deeper nodes [S1, unofficial].
- **Buffer Overflow:** If $K$ is too small, critical visibility data may be truncated. If $K$ is too large, memory bandwidth for the node buffer increases.
- **Precision:** Node indices must be packed efficiently to fit within framebuffer limits.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_ray_package(rays, package_size=2, nodes_per_ray=12):
    # rays: list of Ray objects in a 2x2 block
    # Output buffer for node indices, size = package_size * package_size * nodes_per_ray
    node_buffer = [0] * (package_size * package_size * nodes_per_ray)
    
    for i, ray in enumerate(rays):
        # Calculate offset for this ray in the node buffer
        # For 2x2: i=0 (UL), i=1 (UR), i=2 (LL), i=3 (LR)
        offset = i * nodes_per_ray
        
        # Traverse volume and collect first 'nodes_per_ray' node indices
        visited_nodes = ray.traverse_volume()
        
        # Store only the first K nodes
        for j in range(nodes_per_ray):
            if j < len(visited_nodes):
                node_buffer[offset + j] = visited_nodes[j]
            else:
                node_buffer[offset + j] = -1 # Sentinel for empty
        
        # Render color for this ray
        color = ray.render()
        write_color(ray.pixel_coord, color)
        
    return node_buffer
```

## Subtopics

### [Ray Aggregation (Packet Traversal)](12800-ray-aggregation-packet-traversal.md)
Ray aggregation (packet traversal) is a traversal strategy that exploits spatial coherence by grouping neighboring rays into packets to be processed as a single unit, reducing redundant traversal and intersection tests. It distinguishes itself from beam tracing by maintaining explicit ray representations throughout the process, and from single-ray traversal by batching rays to leverage register-level SIMD execution. Trade-offs are detailed in Operating characteristics.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of rays, but with reduced overhead per ray due to batching.
- **Memory Complexity:** Fixed per package. For a 2x2 package, 48 node indices are required per package [S1, unofficial].
- **Performance:** Reduces CPU-GPU data transfer volume by aggregating node information [S1, unofficial].
- **Strengths:** Unifies visibility and rendering; reduces CPU workload; exploits spatial coherence [S1, unofficial].
- **Limitations:** Limited buffer size restricts the number of nodes tracked per ray; transparency can cause many nodes to be traversed but not stored [S1, unofficial].
- **When to Use:** High-resolution volume rendering where CPU-GPU bandwidth is a bottleneck and spatial coherence is high.
- **When Not to Use:** Scenes with low spatial coherence or where deep visibility information is critical for every ray.

## Background
Originated in the context of ray-guided streaming for efficient voxel rendering [S1, unofficial]. The method was motivated by the insight that neighboring rays visit similar nodes because a brick in a node projects onto several pixels [S1, unofficial]. It combines rendering and visibility update phases to reduce data sent to the CPU [S1, unofficial].

## Sources
[S1] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
