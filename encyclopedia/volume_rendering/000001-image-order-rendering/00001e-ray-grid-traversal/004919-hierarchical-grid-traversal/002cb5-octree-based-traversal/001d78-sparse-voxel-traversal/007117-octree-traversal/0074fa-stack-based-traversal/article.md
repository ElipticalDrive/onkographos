# Stack-based traversal

Also called: Depth First Traversal (Stack-based), Stack-based Octree Traversal, TreeTraverser

## Overview
Stack-based traversal navigates hierarchical spatial structures, such as Sparse Voxel Octrees, by replacing recursive function calls with an explicit stack to manage traversal state [S1, unofficial]. It solves the problem of stack overflow in deep trees and satisfies hardware constraints that forbid recursion [S1, unofficial]. Unlike recursive implementations, it explicitly controls visitation order by pushing children onto the stack, though it does not guarantee traversal in any particular order along the ray [S1, unofficial].

## How it works
Inputs: ray origin $\vec{o}$, ray direction $\vec{d}$, octree root node index [S1, unofficial].
Outputs: accumulated emission intensity $I_p$ [S1, unofficial].
Data structures: The stack stores pairs `(node_index, child_index)`, where `child_index` tracks the next octant (0–7) to examine for the node at the top of the stack [S1, unofficial]. Each node contains 8 children arranged in a $2 \times 2 \times 2$ subdivision [S1, unofficial].

Numbered steps:
1. Initialize the stack with `(root_node, 0)` and set $I_p = 0$ [S1, unofficial].
2. While the stack is not empty, peek the top pair `(n, i)` [S1, unofficial].
3. Compute the child's spatial bounds using the parent's offset $\vec{x}$ and side length $l$, then intersect the ray with the child [S1, unofficial].
4. If the ray misses the child, advance to the next child and repeat [S1, unofficial].
5. If the ray hits the child:
   - If the child is a leaf, calculate the intersection distance, add it to $I_p$, pop the stack, and advance to the next child of the new top node (if the stack is not empty) [S1, unofficial].
   - If the child is internal, traverse down by pushing the child onto the stack along with its first child, and repeat [S1, unofficial].
6. Optimization: Only push to the stack when there is another child left to process in the current node when traversing down [S1, unofficial]. This avoids popping the stack multiple times in a row [S1, unofficial]. By popping a node, immediately traverse up the tree to the first node-and-child pair that still needs to be processed [S1, unofficial].
7. When the stack becomes empty, the traversal ends [S1, unofficial].

Formulas: Child geometry and index computation follow [S1, unofficial]:
$$ l \leftarrow \frac{1}{2}l $$
$$ \vec{mask} \leftarrow \vec{v} \geq \vec{x} + l $$
$$ i \leftarrow \vec{mask} \cdot x + \vec{mask} \cdot y + 2 + \vec{mask} \cdot z $$
$$ \vec{x} \leftarrow \vec{x} + \vec{mask} \cdot l $$
$$ n \leftarrow \text{CHILD}(T[n], i) $$
where $\vec{v}$ is the ray position at the node boundary, $\vec{x}$ is the node offset, $l$ is the side length, and $T$ is the node array [S1, unofficial].

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stack_based_traversal(ray_o, ray_d, root_node, T, is_leaf, x, l):
    stack = [(root_node, 0)]  # (node_index, child_index)
    I_p = 0.0
    while stack:
        n, i = stack[-1]
        l_child = l / 2.0
        # Compute child position from parent offset x and side length l
        child_pos = [x[k] + (i >> (2 * (2 - k))) % 2 * l_child for k in range(3)]
        # Slab intersection test
        t1 = (child_pos[0] - ray_o[0]) / ray_d[0]
        t2 = (child_pos[0] + l_child - ray_o[0]) / ray_d[0]
        t_min_x = min(t1, t2); t_max_x = max(t1, t2)
        t1 = (child_pos[1] - ray_o[1]) / ray_d[1]
        t2 = (child_pos[1] + l_child - ray_o[1]) / ray_d[1]
        t_min_y = min(t1, t2); t_max_y = max(t1, t2)
        t1 = (child_pos[2] - ray_o[2]) / ray_d[2]
        t2 = (child_pos[2] + l_child - ray_o[2]) / ray_d[2]
        t_min_z = min(t1, t2); t_max_z = max(t1, t2)
        t_min = max(t_min_x, t_min_y, t_min_z)
        t_max = min(t_max_x, t_max_y, t_max_z)
        if t_max < 0 or t_min > t_max:  # Ray misses child
            i += 1
            if i < 8:
                stack[-1] = (n, i)
            else:
                stack.pop()
        else:  # Ray hits child
            if is_leaf(n, i):  # Checks if node n is a leaf [G]
                I_p += t_min
                stack.pop()
                if stack:
                    stack[-1] = (stack[-1][0], stack[-1][1] + 1)
            else:
                # Optimization: advance parent's child index before pushing child
                stack[-1] = (n, i + 1)
                stack.append((i, 0))
                x = child_pos
                l = l_child
    return I_p
```

Edge cases and pitfalls: The method does not traverse the tree in any particular order along the ray [S1, unofficial]. Zero direction components in the ray must be handled by clamping to $\epsilon$ or using infinity for $t$ calculations [G]. Precision errors near node boundaries may cause missed intersections or double-counting; using a small epsilon for slab tests is recommended [G].

## Subtopics

### [Hierarchical Traversal](896-hierarchical-traversal.md)
Uses a stack to step through a grid hierarchy, prioritizing closer nodes to skip empty regions. It sets itself apart by managing descent and ascent through tree levels to accelerate rendering [G]. Choose it when multi-resolution spatial hierarchies are available and empty space skipping is critical.

### [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md)
Explicitly manages a stack to control visitation order based on eye position, differing from state-machine approaches. It sets itself apart by navigating the hierarchical node structure explicitly to skip empty space for real-time GPU performance. Choose it for large, sparse 3D models requiring GPU acceleration.

### [CPU Sparse Voxel Octree Traversal](2455-cpu-sparse-voxel-octree-traversal.md)
Uses an explicit stack on CPU to avoid recursion overhead and leverage cache-friendly memory access. It sets itself apart by explicitly managing traversal state on the CPU stack to handle valid internal nodes, leaf nodes, and empty space. Choose it for CPU-based SVO renderers requiring efficient leaf node sampling.

## Operating characteristics

## Background
Stack-based traversal is a standard technique in ray tracing and volume rendering, originating from the need to handle deep recursion limits in hardware or constrained environments [S1, unofficial]. It is widely used in CPU-based SVO renderers and GPU implementations where explicit stack management is required for dynamic branching [S1, unofficial].

## Sources
[S1] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
