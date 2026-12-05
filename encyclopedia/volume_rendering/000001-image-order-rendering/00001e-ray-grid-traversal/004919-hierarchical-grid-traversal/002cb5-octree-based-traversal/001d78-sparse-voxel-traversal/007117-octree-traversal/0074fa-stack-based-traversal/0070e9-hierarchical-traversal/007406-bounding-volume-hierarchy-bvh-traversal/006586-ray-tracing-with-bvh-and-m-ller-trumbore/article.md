# Ray Tracing with BVH and Möller–Trumbore

Also called: Pure ray tracing, Wald BVH Traversal (Occlusion/Shadow), occluded

## Overview
A rendering method using a PackedBVH over triangles, traversed with ray-box slab tests for pruning, and Möller–Trumbore tests for triangle intersections [S1, unofficial]. It determines if a ray is occluded by any triangle (shadow ray), returning true on the first hit [S2, unofficial]. Unlike sphere tracing, it requires no distance function and is exact for sharp CSG operations by walking primitive crossings along the ray [S1, unofficial]. Affine maps transform the ray instead of the point during CSG interval combination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Ray $r$ (origin $\mathbf{o}$, direction $\mathbf{d}$, max distance $t_{far}$), PackedBVH (Wald-ordered, leaves contain `TriangleSoA`) [S2, unofficial].
*   Output: Boolean indicating occlusion (true if hit) [S2, unofficial].

**Data Structures:**
*   `PackedBVH`: Array of nodes. Each node has a bounding box (`box`) and children [S2, unofficial]. The ray's entry distance serves as the node key during traversal [S1, unofficial].
*   `TriangleSoA`: Structure of Arrays for triangles at leaf nodes. Fields: vertex positions $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$, normals $\mathbf{n}_0, \mathbf{n}_1, \mathbf{n}_2$ [S1, unofficial].
*   `Stack`: Array of node pointers for traversal [S2, unofficial].

**Steps:**
1.  Initialize traversal state: compute reciprocal direction $\mathbf{rdir} = 1/\mathbf{d}$ [S2, unofficial]. Initialize stack with root: `stack[0] = root`, `stacksz = 1` [S2, unofficial].
2.  Loop while stack is not empty: pop node from stack: `node = stack[--stacksz]` [S2, unofficial].
3.  Perform slab intersection test against the current node's bounding box using $\mathbf{rdir}$ and $t_{far}$ [S2, unofficial]. If no intersection (`!res.isec`), break loop [S2, unofficial].
4.  If node is a non-leaf: push far child to stack: `stack[stacksz++] = far_child` [S2, unofficial]. Process near child: `node = near_child` (continue loop) [S2, unofficial].
5.  If node is a sub-BVH leaf: traverse the sub-BVH [S2, unofficial].
6.  If node is a triangle leaf: iterate triangles and call Möller–Trumbore test in occluded-only mode [S1, unofficial]. If any hit returns true, return true immediately [S2, unofficial].

**Möller–Trumbore Formula:**
For triangle vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ and ray $\mathbf{o}, \mathbf{d}$:
$$ \mathbf{E}_1 = \mathbf{v}_1 - \mathbf{v}_0 $$
$$ \mathbf{E}_2 = \mathbf{v}_2 - \mathbf{v}_0 $$
$$ \mathbf{P} = \mathbf{d} \times \mathbf{E}_2 $$
$$ \text{det} = \mathbf{E}_1 \cdot \mathbf{P} $$
If $|\text{det}| < \epsilon$, triangle is parallel to ray [G].
$$ \mathbf{T} = \mathbf{o} - \mathbf{v}_0 $$
$$ u = \mathbf{T} \cdot \mathbf{P} $$
If $u < 0$ or $u > \text{det}$, no hit [G].
$$ \mathbf{Q} = \mathbf{T} \times \mathbf{E}_1 $$
$$ v = \mathbf{d} \cdot \mathbf{Q} $$
If $v < 0$ or $u + v > \text{det}$, no hit [G].
$$ t = \mathbf{E}_2 \cdot \mathbf{Q} $$
If $t > \epsilon$ and $t < t_{far}$, hit at $t$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_trace_bvh_occlusion(ray, bvh_root):
    # ray: {org: Vec3, dir: Vec3, tfar: float}
    # bvh_root: Node object with box, children, is_leaf, triangles, subbvh_root
    
    rdir = 1.0 / ray.dir
    stack = [bvh_root]
    stacksz = 1
    
    while stacksz > 0:
        node = stack.pop()
        stacksz -= 1
        
        # Slab intersection test against node bounding box
        res = slab(node.box, ray.org, rdir, ray.tfar)
        if not res.isec:
            break
            
        if node.is_leaf:
            if node.type == "TRILEAF":
                for tri in node.triangles:
                    if ray_triangle_moller_trumbore(tri, ray.org, ray.dir, ray.tfar):
                        return True
            elif node.type == "SUBBVH":
                node = node.subbvh_root
                continue
        else:
            # Non-leaf: push far child, process near child
            t_near, t_far = get_child_intervals(node, ray.org, rdir)
            if t_near < t_far:
                stack.append(node.far_child)
                node = node.near_child
            else:
                stack.append(node.near_child)
                node = node.far_child
            continue
                    
    return False

def ray_triangle_moller_trumbore(tri, org, dir, tfar):
    v0, v1, v2 = tri.v0, tri.v1, tri.v2
    E1 = v1 - v0
    E2 = v2 - v0
    P = cross(dir, E2)
    det = dot(E1, P)
    
    if abs(det) < 1e-8:
        return False
        
    T = org - v0
    u = dot(T, P)
    if u < 0.0 or u > det:
        return False
        
    Q = cross(T, E1)
    v = dot(dir, Q)
    if v < 0.0 or u + v > det:
        return False
        
    t = dot(E2, Q)
    if t > 1e-8 and t < tfar:
        return True
        
    return False

def slab(box, org, rdir, tfar):
    tmin = (box.min - org) * rdir
    tmax = (box.max - org) * rdir
    t_enter = max(tmin.x, tmin.y, tmin.z)
    t_exit = min(tmax.x, tmax.y, tmax.z)
    return type('Res', (), {'isec': t_enter <= t_exit and t_exit > 0.0})()

def get_child_intervals(node, org, rdir):
    # Computes entry distances for left and right children
    t_near_child = max((node.left_box.min - org) * rdir)
    t_far_child = max((node.right_box.min - org) * rdir)
    return t_near_child, t_far_child
```

**Parameters:**
*   $t_{far}$: Max ray distance. Typical: scene bounds [S1, unofficial].
*   $\epsilon$: Epsilon for parallel check. Typical: $10^{-8}$ [G].

**Edge Cases:**
*   Ray parallel to triangle: `det` near zero [G].
*   Ray origin inside triangle: handled by $t > \epsilon$ check [G].
*   Degenerate triangles: `det` near zero [G].

## Operating characteristics
*   Performance: ~1.1 billion primary rays/s and ~1.3 billion rays/s with shadows/AO on RTX 3080 Ti [S1, unofficial].
*   Strengths: Exact for sharp CSG, no distance function needed, efficient pruning [S1, unofficial].
*   Limitations: Requires BVH construction [S1, unofficial]. Hybrid method is only about 2× faster than sphere tracing [S1, unofficial].
*   When to use: Sharp geometry, CSG operations, shadow rays [S1, unofficial].
*   When not to use: Smooth blends, Offset, Annular, Blur, Mollify, Elongate, Repeat, and NotADistance shapes, which fall back to sphere tracing [S1, unofficial].

## Background
Originated in the context of sphere-traced rendering of shapes and tapes, specifically for "Pure ray tracing" mode in EBGeometry [S1, unofficial]. It leverages existing packed BVHs for mesh SDFs, avoiding new acceleration structure construction [S1, unofficial]. Used in interactive viewers for sharp CSG scenes like the "Tunnel" and "Rod" examples [S1, unofficial].

## Sources
[S1] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
[S2] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
