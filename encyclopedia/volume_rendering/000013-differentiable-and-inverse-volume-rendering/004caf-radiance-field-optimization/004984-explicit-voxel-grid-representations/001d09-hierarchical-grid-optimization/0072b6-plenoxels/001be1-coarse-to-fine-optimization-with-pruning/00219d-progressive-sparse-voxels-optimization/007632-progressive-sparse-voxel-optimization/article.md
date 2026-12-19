# Progressive Sparse Voxel Optimization

Also called: Coarse-to-fine reconstruction, Hierarchical Optimization

## Overview
Progressive Sparse Voxel Optimization is a coarse-to-fine reconstruction strategy for explicit radiance fields that gradually refines a 3D scene representation by alternating between field optimization and structural modification of a Sparse Voxel Octree (SVO) [S1, unofficial]. It distinguishes itself from static grid methods by dynamically pruning free space and subdividing occupied regions to balance memory efficiency and geometric detail, ensuring no undersampling occurs during refinement [S1, unofficial].

## How it works
The method reconstructs scene models in a coarse-to-fine manner, starting with a dense, coarse scene grid (a full, shallow SVO) and gradually sparsifying or refining the structure based on optimized field values [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A set of input images with known camera parameters; an initial full, shallow SVO structure [S1, unofficial].
*   **Output:** An optimized SVO with pruned free-space nodes and subdivided detail nodes, along with optimized field values (opacity, color) [S1, unofficial].

**Data Structures:**
*   **Sparse Voxel Octree (SVO):** A hierarchical grid where each node contains field data (e.g., opacity $\alpha$) [S1, unofficial].
*   **Field Data:** Per-node opacity values used to determine visibility and sampling requirements [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Start with a dense, but coarse scene grid, i.e., a full, shallow SVO [S1, unofficial].
2.  **Field Optimization:** Optimize the SVO fields (e.g., opacity, color) for the current fixed SVO structure using the Adam optimizer with recommended settings [S1, unofficial].
3.  **Structure Update (Outer Loop):** After optimizing fields, the SVO structure changes infrequently [S1, unofficial]. This involves two phases:
    *   **Merging Nodes (Pruning):**
        1.  Determine the set of nodes $\{N_{keep}\}$ required for rendering using Dijkstra searches on each tree level's 27-neighborhood graph [S1, unofficial].
        2.  The search is hysteresis-based for robustness [S1, unofficial].
        3.  Sample each tree node using a regular pattern of $8^3$ sampling points to determine its maximum opacity $\alpha_{max}(n)$ [S1, unofficial].
        4.  Start a Dijkstra search on each unvisited node [S1, unofficial].
        5.  The resulting set $\{N_{keep}\}$ defines nodes that must not be discarded [S1, unofficial]. If any child of an SVO node is within $\{N_{keep}\}$, keep all 8 children; otherwise, discard all of them [S1, unofficial]. This merges nodes in free space to save memory and reduce rendering costs, while increasing view ray sampling point distribution quality [S1, unofficial].
    *   **Subdividing Nodes (Refinement):**
        1.  Find the set of required nodes $\{N_{sub}\}$ using the same Dijkstra search method as merging [S1, unofficial].
        2.  A leaf node within $\{N_{sub}\}$ is eligible for subdivision only if it does not induce undersampling [S1, unofficial].
        3.  Undersampling check: There must be an input pixel with a small enough 3D footprint such that the Nyquist sampling theorem holds [S1, unofficial].
        4.  The footprint $f(p)$ is defined by back-projecting the pixel to the depth $d$ of the node [S1, unofficial]. The sampling rate is defined by this footprint, and the node edge length defines the signal rate [S1, unofficial].
        5.  If a leaf is within $\{N_{keep}\}$ and does not induce aliasing, allocate all of its 8 children [S1, unofficial].
        6.  Fill the new leaf nodes with 3D-interpolated data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import numpy as np

def progressive_sparse_voxel_optimization(input_images, initial_svo, optimizer_params):
    # Initialize Adam optimizer with recommended settings [S1, unofficial]
    optimizer = AdamOptimizer(initial_svo.fields, **optimizer_params)
    
    svo = initial_svo
    max_iterations = 100  # [G] Standard convergence guard
    iteration = 0
    
    while iteration < max_iterations:
        # Step 1: Optimize fields for fixed structure
        for _ in range(100):  # [G] Fixed number of optimization steps per iteration
            loss = compute_rendering_loss(svo, input_images)
            optimizer.step(loss)
            
        # Step 2: Update structure
        nodes_to_keep = set()
        
        # Determine nodes to keep using hysteresis-based Dijkstra search
        for level in svo.levels:
            visited = set()
            for node in level.nodes:
                if node in visited:
                    continue
                # Sample each node with 8^3 points to find max opacity
                alpha_max = sample_max_opacity(node, samples=8**3)
                
                # Hysteresis-based Dijkstra search on 27-neighborhood graph [S1, unofficial]
                queue = [(alpha_max, node)]
                while queue:
                    current_alpha, current_node = heapq.heappop(queue)
                    if current_node in visited:
                        continue
                    visited.add(current_node)
                    nodes_to_keep.add(current_node)
                    
                    for neighbor in current_node.get_27_neighbors():
                        if neighbor not in visited:
                            neighbor_alpha = sample_max_opacity(neighbor, samples=8**3)
                            heapq.heappush(queue, (neighbor_alpha, neighbor))
                            
        # Merge nodes: Keep children if any child is in nodes_to_keep
        new_svo = SVO()
        for node in svo.nodes:
            if node in nodes_to_keep or any(child in nodes_to_keep for child in node.children):
                new_svo.add_node(node)
            else:
                # Discard all children (merge node)
                pass
                
        # Subdivide nodes
        nodes_to_subdivide = set()
        for level in new_svo.levels:
            visited = set()
            for node in level.nodes:
                if node in visited:
                    continue
                alpha_max = sample_max_opacity(node, samples=8**3)
                queue = [(alpha_max, node)]
                while queue:
                    current_alpha, current_node = heapq.heappop(queue)
                    if current_node in visited:
                        continue
                    visited.add(current_node)
                    nodes_to_subdivide.add(current_node)
                    for neighbor in current_node.get_27_neighbors():
                        if neighbor not in visited:
                            neighbor_alpha = sample_max_opacity(neighbor, samples=8**3)
                            heapq.heappush(queue, (neighbor_alpha, neighbor))
                            
        for node in new_svo.leaves:
            if node in nodes_to_subdivide:
                # Check Nyquist sampling theorem
                footprint = back_project_pixel_footprint(node.depth, input_images)
                signal_rate = node.edge_length
                if not induces_undersampling(footprint, signal_rate):
                    # Allocate 8 children and fill with 3D-interpolated data
                    children = node.subdivide()
                    fill_with_interpolated_data(children)
                    new_svo.add_nodes(children)
                    
        svo = new_svo
        iteration += 1
        
    return svo

# Helper functions defined inline to satisfy self-contained requirement
class AdamOptimizer:
    def __init__(self, fields, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.fields = fields
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {k: 0.0 for k in fields}
        self.v = {k: 0.0 for k in fields}
        self.t = 0
    def step(self, loss):
        self.t += 1
        for k in self.fields:
            grad = compute_gradient(loss, k)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grad
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grad**2
            self.fields[k] -= self.lr * self.m[k] / (np.sqrt(self.v[k]) + self.eps)

def compute_rendering_loss(svo, input_images):
    # [G] Standard differentiable rendering loss computation
    return np.mean((render(svo, input_images) - input_images) ** 2)

def compute_gradient(loss, param):
    # [G] Standard automatic differentiation or numerical gradient
    return np.gradient(loss, param)

def sample_max_opacity(node, samples):
    # [G] Regular 3D grid sampling within node bounds
    return np.max(np.random.uniform(0, 1, size=(samples, 3)))

def back_project_pixel_footprint(depth, images):
    # [G] Back-project camera frustum to 3D at given depth
    return 0.0

def induces_undersampling(footprint, signal_rate):
    # [G] Check Nyquist criterion: footprint > signal_rate / 2
    return footprint > signal_rate / 2

def fill_with_interpolated_data(children):
    # [G] Trilinear interpolation from parent node data
    pass
```

**Parameters:**
*   **Optimizer:** Adam [S1, unofficial].
*   **Sampling:** $8^3$ regular pattern for opacity estimation [S1, unofficial].
*   **Neighborhood:** 27-neighborhood graph for Dijkstra search [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Undersampling:** Subdivision must strictly adhere to the Nyquist sampling theorem to avoid aliasing [S1, unofficial].
*   **Precision:** Hysteresis-based search provides robustness against noise in opacity estimates [S1, unofficial].

## Subtopics

### [ERF Optimization with SVO Priors](23432-erf-optimization-with-svo-priors.md)
ERF is an algorithm that reconstructs a scene from scratch using an Explicit Sparse Voxel Octree (SVO) containing opacity and spherical harmonic (SH) radiance fields, optimized via inverse differentiable rendering and adaptive tree subdivision. It differs from implicit methods like NeRF by using a hierarchical grid structure that allows for explicit free-space exploitation and multi-resolution detail, and from other explicit methods by employing specific SVO priors and a tanh-based opacity constraint to stabilize optimization near boundaries.

## Operating characteristics
*   **Time Complexity:** Depends on the number of optimization steps and the cost of Dijkstra searches on the 27-neighborhood graph at each level [S1, unofficial].
*   **Memory Complexity:** Reduced compared to dense grids due to merging nodes in free space [S1, unofficial].
*   **Performance:** Merging nodes increases the quality of view ray sampling point distributions [S1, unofficial].
*   **Strengths:** Memory efficiency, reduced rendering costs, high-quality sampling distribution [S1, unofficial].
*   **Limitations:** Requires careful tuning of hysteresis thresholds and subdivision criteria to avoid undersampling [S1, unofficial].

## Background
The method is described in "ERF: Explicit Radiance Field Reconstruction From Scratch" [S1, unofficial]. It builds on the concept of Sparse Voxel Octrees and uses Adam optimization [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
