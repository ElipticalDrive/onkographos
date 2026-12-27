# Out-of-Core View-Dependent Refinement

Also called: Adaptive octree refinement, Run-time refinement

## Overview
Out-of-core view-dependent refinement is a run-time component of an out-of-core renderer that pages in only the active nodes of a level-of-detail hierarchy using memory mapping, allowing asynchronous refinement and rendering [S1]. It solves the problem of rendering large datasets that exceed available memory by dynamically constructing a view-dependent working set (the "front") from a static on-disk octree, hiding I/O latency through asynchronous, breadth-first traversal [S1]. Unlike explicit paging systems, it relies on the operating system's memory-mapped file access to fetch data on demand, which is particularly effective when refinement and rendering tasks are decoupled [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A static external octree $H$ stored on disk, a viewpoint $e$, a view frustum, a screen resolution $\lambda$ (pixels per radian), and an error threshold $\tau$ [S1].
*   **Output:** A dynamic in-core octree $H'$ (the "front") containing only visible and necessary nodes, and a list of triangles to be rendered [S1].

**Data Structures:**
The in-core octree node structure contains the following fields [S1]:
*   **Vertex Data:**
    *   `K`: $3 \times 3$ curvature matrix.
    *   `n̂`: $3$-vector vertex normal.
    *   `p`: $3$-vector vertex position.
    *   `ε`: Scalar quadric error (volumetric error mapped to length).
    *   `r`: Scalar bounding sphere radius.
*   **Triangle Data:**
    *   `n_T`: Count of triangles assigned to this node.
    *   `T`: List of triangles (vertex indices).
    *   `n_R`: Count of references from child nodes.
    *   `R`: List of references to this node (from children).
*   **Octree Data:**
    *   `leaf`: Boolean, is this node a leaf in the static on-disk octree $H$?
    *   `front`: Boolean, is this node a leaf in the dynamic in-core octree $H'$?
    *   `l`: Index, octree level.
    *   `s`: Pointer to the static external node on disk.
    *   `C`: Array of 8 pointers to children.
    *   `prev`: Pointer to the previous node in the refinement queue $Q$.
    *   `next`: Pointer to the next node in the refinement queue $Q$.

**Refinement Queue:**
A linear circular queue $Q$ orders active nodes roughly in a breadth-first manner [S1]. This ordering allows preemption for paging large data blocks and ensures detail is paged in evenly over the visible surface [S1]. A pointer tracks the "tail" of the queue to resume refinement where it left off [S1].

**Screen Space Error Metric:**
The screen space error $\rho$ determines if a node requires refinement [S1]. It is defined as:
$$ \rho = \lambda \eta \frac{\epsilon}{d} = \lambda \epsilon \frac{\sqrt{\mathbf{v}^T \mathbf{K} \mathbf{v}}}{\sqrt{\mathbf{v}^T \mathbf{v}}} $$
Where:
*   $\lambda$: Screen resolution in pixels per radian [S1].
*   $\epsilon$: Quadric error (volumetric error converted to length) [S1].
*   $d = \|\mathbf{v}\|$: Distance from the viewpoint $e$ to the node position $p$ [S1].
*   $\mathbf{v} = e - p$: Vector from node to viewpoint [S1].
*   $\mathbf{K}$: Curvature matrix [S1].
*   $\eta$: Directionality factor for silhouette preservation [S1].

For efficiency, the active condition $\rho > \tau$ is rearranged to avoid square roots and division [S1]:
$$ \text{active} \iff \epsilon^2 (\mathbf{v}^T \mathbf{K} \mathbf{v}) > \kappa^2 (\mathbf{v}^T \mathbf{v})^2 $$
Where $\kappa = \tau / \lambda$ is the angular error threshold in radians [S1].

**Algorithm Steps:**
1.  **Initialization:** Create a single node for the root of the dynamic octree $H'$ [S1]. Initialize the refinement queue $Q$ with this root [S1].
2.  **Traversal Loop:** While $Q$ is not empty and refinement budget/time permits:
    a.  Dequeue the next node $p$ from $Q$ [S1].
    b.  **Frustum Culling:** Test $p$'s bounding sphere against the six planes of the view frustum [S1].
        *   If not visible, call `node-collapse(p)` and continue to the next node [S1].
    c.  **Error Evaluation:** If visible, compute the screen space error metric $\rho$ (or the rearranged active condition) [S1].
    d.  **Refinement Decision:**
        *   If $\rho > \tau$ (active) AND `front(p)` is true (node is a leaf in $H'$), call `node-expand(p)` [S1].
        *   If $\rho \le \tau$ (inactive) AND `front(p)` is false (node is not a leaf in $H'$), call `node-collapse(p)` [S1].
3.  **Rendering Preparation:** After refinement, traverse the nodes in $H'$ [S1]. Collect triangles from nodes and append vertex positions/normals from proxy nodes to form the final render list [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def out_of_core_refinement(root_node, viewpoint, frustum_planes, lambda_val, tau_val):
    """
    Performs out-of-core view-dependent refinement.
    root_node: The root node of the dynamic octree H'.
    viewpoint: The camera position e.
    frustum_planes: List of 6 plane equations for the view frustum.
    lambda_val: Screen resolution in pixels per radian.
    tau_val: User-specified screen space error threshold.
    """
    kappa = tau_val / lambda_val
    queue = CircularQueue()
    queue.enqueue(root_node)
    tail = root_node
    
    while not queue.is_empty():
        node = queue.dequeue()
        
        # 1. Frustum Culling
        if not is_visible(node.bounding_sphere, frustum_planes):
            node_collapse(node, queue)
            continue
            
        # 2. Error Evaluation
        v = vector_sub(viewpoint, node.position)
        d_sq = dot(v, v)
        lhs = (node.quadric_error ** 2) * (transpose(v) @ node.curvature_matrix @ v)
        rhs = (kappa ** 2) * (d_sq ** 2)
        is_active = lhs > rhs
        
        # 3. Refinement Decision
        if is_active and node.front:
            node_expand(node, queue)
        elif not is_active and not node.front:
            node_collapse(node, queue)
            
        tail = node

def node_expand(p, queue):
    """Expands node p by creating its children. Valid only if p is a leaf in H'."""
    p.front = False
    for child in p.children:
        initialize_vertex_data(child)
        if not child.leaf:
            queue.enqueue(child)
    for triangle in p.triangles:
        for vertex in triangle.vertices:
            proxy = identify_proxy_node(vertex.octcode)
            proxy.add_reference(triangle)
    for ref in p.references:
        child = get_child_for_reference(ref)
        child.add_reference(ref)
        update_proxy_pointer(ref, child)

def node_collapse(p, queue):
    """Collapses node p by removing its descendants."""
    for child in p.children:
        node_collapse(child, queue)
    for child in p.children:
        for ref in child.references:
            p.add_reference(ref)
            update_proxy_pointer(ref, p)
        if not child.leaf:
            queue.remove(child)
            remove_from_dynamic_octree(child)
    for triangle in p.triangles:
        for vertex in triangle.vertices:
            proxy = identify_proxy_node(vertex.octcode)
            proxy.remove_reference(triangle)
    p.front = True

# Helper definitions
class CircularQueue:
    def __init__(self): self.data = []; self.head = 0; self.tail = 0
    def enqueue(self, item): self.data.append(item); self.tail += 1
    def dequeue(self): item = self.data[self.head]; self.head += 1; return item
    def remove(self, item): self.data.remove(item)
    def is_empty(self): return self.head >= len(self.data)

def is_visible(sphere, planes):
    for plane in planes:
        if dot(plane.normal, sphere.center) + sphere.radius * plane.dist < -1e-6:
            return False
    return True

def vector_sub(a, b): return [a[i] - b[i] for i in range(3)]
def dot(a, b): return sum(a[i]*b[i] for i in range(3))
def transpose(v): return v
def initialize_vertex_data(child): pass # [G] Standard initialization from static source or computation
def identify_proxy_node(octcode): pass # [G] Lookup proxy node from vertex octcode
def get_child_for_reference(ref): pass # [G] Identify child octant corresponding to reference
def update_proxy_pointer(ref, target): pass # [G] Update proxy pointer for reference
def remove_from_dynamic_octree(node): pass # [G] Remove node from H'
```

**Parameters:**
*   $\tau$: User-specified error threshold for screen space error $\rho$ [S1].
*   $\lambda$: Screen resolution in pixels per radians [S1].
*   $\kappa$: Angular error threshold in radians, defined as $\tau/\lambda$ [S1].

**Edge Cases and Pitfalls:**
*   **Nesting Condition Violation:** The direction and length of vector $\mathbf{v}$ vary from node to node, potentially violating the property that the parent's projected error is larger than its children's, despite additive quadric errors and increasing curvature [S1].
*   **Preemption:** The breadth-first queue allows preemption. If refinement is interrupted, the system must track the "tail" of the queue to resume correctly [S1].
*   **Memory Mapping Limits:** Explicit paging schemes may offer better scalability and cache replacement policies, but memory mapping leverages OS fetching which is attractive for decoupled/asynchronous tasks [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The breadth-first traversal ensures uniform detail distribution across the visible surface [S1].
*   **Memory Complexity:** Only active nodes (the "front") are kept in memory [S1]. The size of the working set is determined by the error threshold $\tau$ and the view frustum [S1].
*   **Performance:** Performance is heavily dependent on I/O latency [S1]. Memory mapping allows the OS to handle paging, which can be efficient but lacks explicit control over cache replacement [S1].
*   **Strengths:** Asynchronous refinement and rendering; decoupled tasks; incremental updates; handles very large datasets that do not fit in RAM [S1].
*   **Limitations:** Potential for frame rate spikes if I/O is slow; memory mapping may be limited by OS addressing space (e.g., 32-bit limits); less control over memory usage compared to explicit paging [S1].
*   **When to use:** Large-scale out-of-core visualization where the dataset exceeds available memory and asynchronous processing is acceptable [S1].
*   **When not to use:** Applications requiring strict frame rate control with predictable memory usage (consider explicit paging or priority queues) [S1].

## Background
This method is part of the out-of-core construction and visualization of multiresolution surfaces, described by Lindstrom and Pascucci [S1]. It builds on earlier work in out-of-core rendering of large terrain by Hoppe [1998] and Lindstrom and Pascucci [2001] [S1]. The approach uses memory mapping to associate the on-disk hierarchy with a logically contiguous address space, letting the OS fetch data on first access [S1].

## Sources
[S1] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28
