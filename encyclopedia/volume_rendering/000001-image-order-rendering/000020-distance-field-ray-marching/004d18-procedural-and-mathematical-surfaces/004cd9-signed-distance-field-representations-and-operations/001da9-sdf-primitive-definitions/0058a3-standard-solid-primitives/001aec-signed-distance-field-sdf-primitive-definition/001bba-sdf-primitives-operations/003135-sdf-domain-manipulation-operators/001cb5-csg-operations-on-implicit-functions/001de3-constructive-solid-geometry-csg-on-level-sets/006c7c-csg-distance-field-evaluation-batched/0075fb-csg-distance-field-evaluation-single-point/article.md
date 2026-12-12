# CSG Distance Field Evaluation (Single Point)
## Overview
A recursive algorithm to compute the signed distance from a single point to a Constructive Solid Geometry (CSG) tree, supporting Union, Intersection, Difference, Replace, Translation, Rotation, Plane, Cylinder, Sphere, and Box primitives [S1, unofficial]. It operates on a single coordinate vector and returns a scalar distance, serving as the fundamental evaluation kernel for ray marching or point-in-solid tests [S1, unofficial].
## How it works
### Inputs and outputs
- **Input**: `pos` (3D point), `node` (CSG node structure), `box` (axis-aligned bounding box used for culling) [S1, unofficial].
- **Output**: `float` signed distance. Returns `FLT_MAX` if the point is outside the node's bounding box or if the node is empty [S1, unofficial].

### Data structures
The algorithm assumes a node structure `n` with a type field and child pointers or primitive data:
- `n->type`: Enum indicating the operation (`C_UNION`, `C_INTERSECTION`, `C_DIFFERENCE`, `C_REPLACE`, `C_TRANSLATION`, `C_ROTATION`, `C_PLANE`, `C_CYLINDERXZ`, `C_CYLINDERXY`, `C_CYLINDERYZ`, `C_SPHERE`, `C_BOX`, `C_EMPTY`) [S1, unofficial].
- `n->left`, `n->right`: Pointers to child nodes for binary operations [S1, unofficial].
- `n->n`: Pointer to child node for unary operations (Translation, Rotation, Replace) [S1, unofficial].
- Primitive data fields: `p->p` for plane equation, `c->cCOORD` and `c->r` for cylinder center and radius, `s->r` for sphere radius, `box.extent` for box half-extents [S1, unofficial].

### Steps
1. **Culling**: Compute the intersection of the query `box` with the node's bounding box `n->box`. Let `isec` be the intersection box. If `any(isec.pmin > isec.pmax)`, return `FLT_MAX` [S1, unofficial].
2. **Dispatch**: Based on `n->type`, perform the following:
   - **Union (`C_UNION`)**: Return `min(dist(n->left, pos, box), dist(n->right, pos, box))` [S1, unofficial].
   - **Intersection (`C_INTERSECTION`)**: Return `max(dist(n->left, pos, box), dist(n->right, pos, box))` [S1, unofficial].
   - **Difference (`C_DIFFERENCE`)**: Return `max(dist(n->left, pos, box), -dist(n->right, pos, box))` [S1, unofficial].
   - **Replace (`C_REPLACE`)**: Return `dist(n->left, pos, box)` [S1, unofficial].
   - **Translation (`C_TRANSLATION`)**: Let `t` be the translation vector `n->p`. Return `dist(n->n, pos - n->p, aabb(box.pmin - n->p, box.pmax - n->p))` [S1, unofficial].
   - **Rotation (`C_ROTATION`)**: Let `n->q` be the rotation quaternion. Compute `pos_rot = xfmpoint(conj(n->q), pos)`. Return `dist(n->n, pos_rot, aabb::all())` [S1, unofficial].
   - **Plane (`C_PLANE`)**: Let `n->p` be the plane equation `ax + by + cz + w = 0`. Return `dot(pos, n->p.xyz()) + n->p.w` [S1, unofficial].
   - **Cylinder (`C_CYLINDERXZ`, `C_CYLINDERXY`, `C_CYLINDERYZ`)**: Let `n->cCOORD` be the axis-aligned center point and `n->r` be the radius. The function `pos.COORD()` selects the two coordinates perpendicular to the cylinder axis. Return `length(pos.COORD() - n->cCOORD) - n->r` [S1, unofficial].
   - **Sphere (`C_SPHERE`)**: Let `n->r` be the radius. Return `length(pos) - n->r` [S1, unofficial].
   - **Box (`C_BOX`)**: Let `box.extent` be the half-extents. Compute `d = abs(pos) - box.extent`. Return `min(max(d.x, max(d.y, d.z)), 0.0) + length(max(d, vec3f(0.0)))` [S1, unofficial].
   - **Empty (`C_EMPTY`)**: Return `FLT_MAX` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dist(pos, node, box):
    """
    Compute signed distance from pos to the CSG tree rooted at node.
    box: AABB tuple (pmin, pmax) used for culling. None or (inf, -inf) for infinite bounds.
    """
    # Step 1: Culling
    if box is not None:
        isec_pmin = tuple(max(a, b) for a, b in zip(box[0], node.box.pmin))
        isec_pmax = tuple(min(a, b) for a, b in zip(box[1], node.box.pmax))
        if any(p > q for p, q in zip(isec_pmin, isec_pmax)):
            return float('inf')
        current_box = (isec_pmin, isec_pmax)
    else:
        current_box = None

    n = node
    t = n.type

    if t == 'C_UNION':
        return min(dist(pos, n.left, current_box), dist(pos, n.right, current_box))
    elif t == 'C_INTERSECTION':
        return max(dist(pos, n.left, current_box), dist(pos, n.right, current_box))
    elif t == 'C_DIFFERENCE':
        return max(dist(pos, n.left, current_box), -dist(pos, n.right, current_box))
    elif t == 'C_REPLACE':
        return dist(pos, n.left, current_box)
    elif t == 'C_TRANSLATION':
        new_pos = tuple(p - v for p, v in zip(pos, n.p))
        new_box_min = tuple(b - v for b, v in zip(current_box[0], n.p))
        new_box_max = tuple(b - v for b, v in zip(current_box[1], n.p))
        new_box = (new_box_min, new_box_max)
        return dist(new_pos, n.n, new_box)
    elif t == 'C_ROTATION':
        pos_rot = xfmpoint(conj(n.q), pos)
        return dist(pos_rot, n.n, None)
    elif t == 'C_PLANE':
        return sum(p * c for p, c in zip(pos, n.p[:3])) + n.p[3]
    elif t in ('C_CYLINDERXZ', 'C_CYLINDERXY', 'C_CYLINDERYZ'):
        # Select coordinates perpendicular to axis based on type
        if t == 'C_CYLINDERXZ':
            perp = (pos[1], pos[2])
            center_2d = (n.cCOORD[1], n.cCOORD[2])
        elif t == 'C_CYLINDERXY':
            perp = (pos[0], pos[1])
            center_2d = (n.cCOORD[0], n.cCOORD[1])
        else: # C_CYLINDERYZ
            perp = (pos[0], pos[2])
            center_2d = (n.cCOORD[0], n.cCOORD[2])
        diff = tuple(p - c for p, c in zip(perp, center_2d))
        return math.sqrt(sum(d*d for d in diff)) - n.r
    elif t == 'C_SPHERE':
        return math.sqrt(sum(p*p for p in pos)) - n.r
    elif t == 'C_BOX':
        d = tuple(abs(p) - e for p, e in zip(pos, n.extent))
        max_d = max(d[0], max(d[1], d[2]))
        q = (max_d, 0.0, 0.0)
        pos_d = tuple(max(d_val, 0.0) for d_val in d)
        return min(max_d, 0.0) + math.sqrt(sum(v*v for v in pos_d))
    elif t == 'C_EMPTY':
        return float('inf')
    else:
        return float('inf')

def xfmpoint(q, p):
    """Apply quaternion rotation q to point p. q is assumed normalized. [G]"""
    qx, qy, qz, qw = q
    px, py, pz = p
    t = 2.0 * math.sqrt(1.0 - qw*qw) # Assumes unit quaternion, fallback to 2.0 if needed
    t = 2.0
    ix = t * (qy * pz - qz * py)
    iy = t * (qz * px - qx * pz)
    iz = t * (qx * py - qy * px)
    wx = qw * ix + qy * iz - qz * iy
    wy = qw * iy + qz * ix - qx * iz
    wz = qw * iz + qx * iy - qy * ix
    return (px + wx, py + wy, pz + wz)

def conj(q):
    """Conjugate of quaternion q. [G]"""
    return (q[0], -q[1], -q[2], q[3])
```

### Parameters and Edge Cases
- **Precision**: Floating-point precision issues may arise near the surface of primitives [S1, unofficial].
- **Boundaries**: The culling step is critical for performance; if the bounding box intersection is invalid (empty), the recursion stops immediately [S1, unofficial].
- **Degenerate Input**: Empty nodes return `FLT_MAX` [S1, unofficial].

## Operating characteristics
- **Time Complexity**: O(N) in the worst case, where N is the number of nodes in the CSG tree, as it may traverse the entire tree [S1, unofficial]. Pruning via bounding box culling reduces average case complexity [S1, unofficial].
- **Memory Complexity**: O(D) where D is the depth of the CSG tree, due to recursion stack [S1, unofficial].
- **Strengths**: Simple, recursive structure; supports complex CSG operations; efficient culling [S1, unofficial].
- **Limitations**: Single-point evaluation; no batch optimization; recursion depth limits for very deep trees [S1, unofficial].
- **When to use**: When evaluating distance for a single point is sufficient, or as a kernel for batched evaluation [S1, unofficial].

## Background
The algorithm is described in the `mini.q` repository by bsegovia [S1, unofficial]. It is a standard implementation of CSG operations on Signed Distance Fields, commonly used in ray marching and implicit surface rendering [S1, unofficial].

## Sources
[S1] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
