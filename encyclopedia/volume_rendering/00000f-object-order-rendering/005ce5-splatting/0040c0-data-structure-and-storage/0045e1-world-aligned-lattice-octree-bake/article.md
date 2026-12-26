# World-aligned lattice octree bake
Also called: HLOD S1a bake

## Overview
This method constructs a hierarchical level-of-detail (HLOD) octree for Gaussian splats aligned to world axes, grouping splats into leaves with bounded counts and ordering them by importance to enable efficient streaming and culling [S1, unofficial]. It differs from sibling methods by explicitly baking a world-aligned lattice structure with strict node size limits and importance-ordered payloads, rather than relying on runtime generation or isotropic seed placement [S1, unofficial]. It builds on [Data Structure and Storage](10326-data-structure-and-storage.md) [S1, unofficial].

## How it works
**Inputs:** A set of Gaussian splats (position, covariance, color, spherical harmonics) and a world bounding volume [S1, unofficial].
**Outputs:** An HLOD octree structure, updated world bounds, and associated chunk data [S1, unofficial].

**Data Structures:**
*   **Node Record:** 128-byte node/instance records [S1, unofficial].
*   **Leaf Payload:** Stores importance-ordered splat data [S1, unofficial].
*   **Interior Payload:** Stores breadth-first traversal order information [S1, unofficial].
*   **World Header (v2):** 80-byte extension containing HLOD flag, world AABB, and version info [S1, unofficial].
*   **Coordinate Storage:** All stored coordinates within nodes are converted to node-relative positions [S1, unofficial].

**Steps:**
1.  **Initialization:** Start with an origin-centred root node for origin-plane crossings [S1, unofficial].
2.  **Leaf Creation:** Group splats into leaves. Each leaf node must contain a strict maximum of 16,384 splats [S1, unofficial].
3.  **Ordering:** Leaf nodes store splats ordered by importance [S1, unofficial]. Interior nodes store payload in breadth-first order [S1, unofficial].
4.  **Position Storage:** All stored coordinates within nodes are converted to node-relative positions [S1, unofficial].
5.  **Optimization:** Apply single-child bit identity optimization where applicable [S1, unofficial].
6.  **Merge:** Use DC-encoding-aware merge cells during tree construction to optimize structure [S1, unofficial].
7.  **Exit Condition:** Implement an explicit all-pass-through exit that preserves payload and spherical harmonics (SH) unchanged if no further optimization is possible or required [S1, unofficial].
8.  **Bounds Calculation:** Compute the world's bounding volume as the union of the world's current bounds and the root node's bounds [S1, unofficial].
9.  **Rounding:** Round the computed bounds outward to `real_t` precision to prevent false culls [S1, unofficial].
10. **Publication:** Publish the world's bounds, chunks, tree, and revision. This must occur under the existing data lock [S1, unofficial].
11. **Notification:** Emit change notifications after successful publication [S1, unofficial].

**Parameters:**
*   **Max Splats per Node:** 16,384 [S1, unofficial].
*   **Header Size:** 80 bytes (v2 extension) [S1, unofficial].
*   **Node/Instance Record Size:** 128 bytes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **False Resident Culls:** A rotated anisotropic splat's root may reach significant world coordinates (e.g., $x = \pm 6$ m) while its local AABB is small (e.g., $x = \pm 0.03$ m) [S1, unofficial]. Using only the splat's local AABB causes false resident culls [S1, unofficial]. The world bounds must be united with the root node's bounds and padded [S1, unofficial].
*   **State Consistency:** If baking fails, the existing state must be preserved without modification [S1, unofficial].
*   **Chunk Clearing:** Dropping the chunk clear when a non-empty tree exists fails checks [S1, unofficial]. Static chunks must be cleared if a tree is present [S1, unofficial].
*   **Concurrency:** Snapshot saving captures payload, SH, 2D metadata, and revision under a single read lock [S1, unofficial]. Stale pre-capture edits are rejected [S1, unofficial].
*   **Source Replacement:** When an active file-backed source is replaced, its old tree and leaf chunk addresses must be invalidated [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bake_hlod(splats, world_bounds, data_lock, world_state):
    # 1. Initialize origin-centred root node for origin-plane crossings
    root = {"origin": (0.0, 0.0, 0.0), "bounds": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "children": [], "payload": []}

    # 2. Group splats into leaves with strict maximum of 16,384 splats per node
    leaves = []
    current_leaf = {"splats": [], "importance": 0.0}
    for splat in splats:
        if len(current_leaf["splats"]) >= 16384:
            leaves.append(current_leaf)
            current_leaf = {"splats": [], "importance": 0.0}
        current_leaf["splats"].append(splat)
    if current_leaf["splats"]:
        leaves.append(current_leaf)

    # 3. Order leaves by importance; interior nodes store breadth-first order
    leaves.sort(key=lambda l: l["importance"], reverse=True)

    # 4. Build tree structure; sources do not specify the exact balancing algorithm [G]
    def build_tree_from_leaves(root_node, leaf_list):
        root_node["children"] = leaf_list
        return root_node

    tree = build_tree_from_leaves(root, leaves)

    # 5. Convert all stored coordinates to node-relative positions
    for node in tree["children"]:
        if "position" in node:
            node["position"] = (
                node["position"][0] - root["origin"][0],
                node["position"][1] - root["origin"][1],
                node["position"][2] - root["origin"][2]
            )

    # 6. Apply single-child bit identity optimization; sources do not specify exact bit-packing [G]
    def apply_single_child_bit_identity(node_tree):
        pass # Implementation details not provided in sources [G]

    apply_single_child_bit_identity(tree)

    # 7. Use DC-encoding-aware merge cells during construction; sources do not specify exact merge logic [G]
    def apply_dc_encoding_merge(node_tree):
        pass # Implementation details not provided in sources [G]

    apply_dc_encoding_merge(tree)

    # 8. Explicit all-pass-through exit preserves payload and SH unchanged
    # (No modification to payload/SH occurs during exit conditions)

    # 9. Compute bounds as world's bounds united with root node's bounds
    def union_bounds(b1, b2):
        return (min(b1[0], b2[0]), min(b1[1], b2[1]), min(b1[2], b2[2]),
                max(b1[3], b2[3]), max(b1[4], b2[4]), max(b1[5], b2[5]))

    new_bounds = union_bounds(world_bounds, root["bounds"])

    # 10. Round computed bounds outward to real_t precision
    def round_outward(val, precision):
        return math.floor(val - precision) if val < 0 else math.ceil(val + precision)
    new_bounds = tuple(round_outward(v, 1e-6) for v in new_bounds)

    # 11. Validate bounds: finite, positive size, encloses root
    def encloses(outer, inner):
        return (outer[0] <= inner[0] and outer[3] >= inner[3] and
                outer[1] <= inner[1] and outer[4] >= inner[4] and
                outer[2] <= inner[2] and outer[5] >= inner[5])

    if not all(math.isfinite(v) for v in new_bounds) or (new_bounds[3] - new_bounds[0] <= 0) or not encloses(new_bounds, root["bounds"]):
        return False # Failed bake preserves existing state

    # 12. Publish under existing data lock
    def get_revision():
        return world_state.get("revision", 0) # Returns current revision [G]

    def clear_static_chunks():
        world_state["chunks"] = [] # Clears chunk memory to prevent stale indexing [G]

    with data_lock:
        current_revision = get_revision()
        if tree["children"]:
            clear_static_chunks()
        world_state["tree"] = tree
        world_state["chunks"] = tree["children"]
        world_state["bounds"] = new_bounds
        world_state["revision"] = current_revision + 1

    # 13. Emit change notifications
    def emit_changed():
        pass # Notifies world consumers [G]

    emit_changed()
    return True
```

## Subtopics

### HLOD baking with bounded enclosure
Computes and publishes the world's bounding volume during HLOD baking, ensuring it encloses the root node and all splats to prevent false resident culls at large offsets [S1, unofficial]. It differs from standard baking by explicitly uniting and rounding bounds outward to `real_t` precision [S1, unofficial]. Use this variant when precise culling at large offsets is required [S1, unofficial]. It links to [World-aligned lattice octree bake (method)](10326-world-aligned-lattice-octree-bake.md) [S1, unofficial].

### Snapshot saving with read lock
Captures world state atomically under a single read lock to prevent stale edits during save and ensures revision consistency [S1, unofficial]. It differs from standard saving by rejecting stale pre-capture edits and invalidating old tree/chunk addresses upon source replacement [S1, unofficial]. Use this variant when saving requires atomic state capture to prevent stale edits [S1, unofficial]. It links to [World-aligned lattice octree bake (method)](10326-world-aligned-lattice-octree-bake.md) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Enables efficient streaming and culling via HLOD structure; prevents false culls with bounded enclosure; maintains consistency with atomic snapshots [S1, unofficial].
*   **Limitations:** Strict node size limit (16,384 splats); requires careful bounds calculation to avoid culling errors; complex concurrency handling [S1, unofficial].
*   **When to use:** When streaming large Gaussian splat scenes is required and culling efficiency is critical [S1, unofficial].
*   **When not to use:** For small scenes where streaming overhead outweighs benefits; when strict real-time consistency is not required and simpler structures suffice [S1, unofficial].

## Background
Developed within the `godotGS` repository as part of the HLOD S1a bake feature [S1, unofficial]. The method is part of the `.gsplatworld` v2 format specification [S1, unofficial].

## Sources
[S1] gaussian_splatting: HLOD S1a: .gsplatworld v2 node table and the world-aligned octree bake (Refs #1131), https://github.com/klausi3D/godotGS/pull/1149, fetched 2026-10-27 (unofficial)
