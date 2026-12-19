# Ray Packet BVH Traversal

Also called: occluded, closest (packet), shadow ray packet traversal, primary ray packet traversal, Ray Packet Traversal (Closest Hit)

## Overview
Ray Packet BVH Traversal traverses a Wald-ordered Bounding Volume Hierarchy (BVH) for a packet of rays to find the closest intersection for each active ray in the packet, or to determine which rays are occluded by triangles [S1, unofficial]. It extends single-ray traversal by processing multiple rays simultaneously using a shared traversal stack and per-ray active masks [S1, unofficial]. It builds on [Bounding Volume Hierarchy (BVH) Traversal](18487-bounding-volume-hierarchy-bvh-traversal.md) by handling a range of ray indices (`first` to `first + packet_size`) during node visitation and leaf intersection tests [S1, unofficial].

## How it works
**Inputs:**
- `bvhtree`: A Wald-ordered BVH structure [S1, unofficial].
- `p`: Ray packet data containing origin, direction, flags, and ray count `p.raynum` [S1, unofficial].
- `hit`: Output structure for intersection results [S1, unofficial].
- `flags`: Bitwise combination of `INTERVALARITH`, `SHAREDORG`, and others determining traversal optimization paths [S1, unofficial].

**Outputs:**
- `hit`: Intersection data for the closest hit for each ray in the packet [S1, unofficial].
- `occnum`: Count of occluded rays (used in shadow ray variants) [S1, unofficial].

**Data Structures:**
- `stack`: Array of 64 pairs `(node, first)`, where `node` is a BVH node pointer and `first` is the starting ray index in the packet [S1, unofficial].
- `active`: Array of size `MAXRAYNUM` indicating which rays in the current packet are still active [S1, unofficial].
- `signs`: Array of 3 integers (0 or 1) indicating the sign of each ray direction component: `signs[i] = 1` if `dir[i] >= 0`, else `0` [S1, unofficial].

**Parameters:**
- `MAXRAYNUM`: Maximum number of rays in a packet (typically 4, 8, or 16) [S1, unofficial].
- `INTERVALARITH`: Flag enabling interval arithmetic optimizations [S1, unofficial].
- `SHAREDORG`: Flag indicating all rays in the packet share the same origin [S1, unofficial].
- `NONLEAF`, `TRILEAF`: Node type flags [S1, unofficial].

**Steps:**
1. **Initialize Traversal State:** Compute `signs` from ray directions. Initialize `stack` with the root node and `first=0`. Set `stacksz=1` and `occnum=0` [S1, unofficial].
2. **Traversal Loop:** While `stacksz > 0`, pop `(node, first)` from the stack [S1, unofficial].
3. **Interval Arithmetic Check:** If `INTERVALARITH` is set, check slab intersection. If `SHAREDORG`, call `slaboneco`/`culliaco`; otherwise call `slabone`/`cullia` [S1, unofficial]. If an intersection is found, jump to the process node step [S1, unofficial]. If culled, break the loop. Increment `first` if no intersection is found [S1, unofficial].
4. **First Slab Intersection Check:** If `SHAREDORG`, call `slabfirstco`; otherwise call `slabfirst` [S1, unofficial]. If no ray intersects the node, break the loop [S1, unofficial].
5. **Process Node:** Get the node flag [S1, unofficial]. If `NONLEAF`, calculate `offset`, push the far child to the stack with the same `first`, and move to the near child [S1, unofficial]. If `TRILEAF`, get the triangle pointer and count, initialize `active[first]=1`, filter active rays with `slabfilterco` or `slabfilter`, loop over triangles calling `closest<flags>`, update `occnum`, and return immediately if `occnum == p.raynum` [S1, unofficial]. If neither, get the child intersector root and jump to the process node step [S1, unofficial].
6. **Dispatch:** Initialize extra data with `initextra(extra, p, hit)` [S1, unofficial]. Switch on `flags` to call `closest<X>(bvhtree, p, extra, hit)` for `X` in `{0, 4, 8, 12}` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_packet_bvh_traversal(bvhtree, p, hit, flags):
    # Constants
    INTERVALARITH = 0x1
    SHAREDORG = 0x2
    NONLEAF = 0x1
    TRILEAF = 0x2
    MAXRAYNUM = 64

    # Initialize state
    signs = [1 if p.dir[i] >= 0 else 0 for i in range(3)]
    stack = [(bvhtree.root, 0)]
    stacksz = 1
    occnum = 0

    while stacksz > 0:
        node, first = stack.pop()
        stacksz -= 1
        process_node = False

        # Interval arithmetic check
        if flags & INTERVALARITH:
            if flags & SHAREDORG:
                if slaboneco(node, p): process_node = True
                elif culliaco(node, p): break
            else:
                if slabone(node, p): process_node = True
                elif cullia(node, p): break
            if not process_node:
                first += 1

        # First slab intersection
        if not process_node:
            if flags & SHAREDORG:
                if not slabfirstco(node, p): break
            else:
                if not slabfirst(node, p): break

        # processnode label
        flag = node.getflag()
        if flag == NONLEAF:
            offset = node.getoffset()
            farindex = signs[node.getaxis()]
            nearindex = farindex ^ 1
            stack.append((node + offset + farindex, first))
            stacksz += 1
            node = node + offset + nearindex
            continue
        elif flag == TRILEAF:
            tris = node.getptr(waldtriangle)
            n = tris.num
            active = [0] * MAXRAYNUM
            active[first] = 1
            if flags & SHAREDORG:
                slabfilterco(active, first, node, p)
            else:
                slabfilter(active, first, node, p)
            for i in range(n):
                # Template dispatch closest<flags>(tris[i], p, active, first, hit) [G]
                result = closest_variant(flags, tris[i], p, active, first, hit)
                occnum += result
                if occnum == p.raynum:
                    return
            break
        else:
            node = node.getptr(intersector).root
            process_node = True
            continue

    # Dispatch
    extra = initextra(p, hit)
    if flags in (0, 4, 8, 12):
        closest_variant(flags, bvhtree, p, extra, hit)
    else:
        assert False, "Unreachable code path"

# Helper functions (standard slab intersection tests per ray)
# slabone, slaboneco, cullia, culliaco, slabfirst, slabfirstco, slabfilter, closest_variant, initextra
# Perform standard ray-AABB or ray-triangle intersection tests [G]
```

**Edge Cases and Pitfalls:**
- Unreachable code path if `flags` do not match 0, 4, 8, or 12, handled by an assert [S1, unofficial].
- Precision issues in slab intersection tests may cause rays to be incorrectly culled, mitigated by interval arithmetic flags [S1, unofficial].
- Stack overflow if BVH depth exceeds 64 levels [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot \log M)$ on average, where $N$ is the number of rays in the packet and $M$ is the number of nodes in the BVH [S1, unofficial].
- **Memory Complexity:** $O(D)$ for stack depth $D$, where $D$ is the BVH depth, with a fixed stack size of 64 elements [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Scales well with packet size up to SIMD width (e.g., 4, 8, 16 rays) [S1, unofficial].
- **Strengths:** Reduced traversal overhead per ray due to packet processing and efficient culling using slab tests on the entire packet [S1, unofficial].
- **Limitations:** Divergence in ray paths within a packet can lead to wasted work, and the fixed stack size limits traversal depth [S1, unofficial].
- **When to Use:** When rendering with many rays (e.g., primary rays, shadow rays) and hardware supports SIMD-like parallelism [S1, unofficial].
- **When Not to Use:** For very small packets (single ray) or highly divergent ray paths where overhead of packet management outweighs benefits [S1, unofficial].

## Background
Origin: Implementation details from the mini.q engine [S1, unofficial]. History and development: Part of the mini.q ray tracer's BVH traversal system, optimized for Wald-ordered BVHs [S1, unofficial]. Usage: Integrated into the mini.q rendering pipeline for BVH-accelerated ray tracing [S1, unofficial].

## Sources
[S1] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
