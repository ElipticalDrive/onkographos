# Ray-Layer Buffer Generation via Depth Peeling

Also called: VOI layer generation, peeling VOI definitions

## Overview
This method generates the ray-layer buffer for Multi-layer Volume Ray Casting by depth-peeling Volume of Interest (VOI) definitions and grouping the resulting fragments into ordered layers based on material ID and priority [S1]. It solves the problem of correctly determining the visibility and enclosure of nested, potentially self-intersecting VOIs on the GPU, where standard stencil buffers fail to preserve the critical priority and ID information required for per-layer transfer function application [S1]. Unlike standard GPU-based Constructive Solid Geometry (CSG) which uses hardware stencil buffers to count front/back fragments, this method performs similar logic inside a GPU fragment program to maintain full control over layer complexity and material assignment [S1].

## How it works
**Inputs:**
- A set of VOI definitions, each associated with a unique Material ID (mtId) and a priority value [S1].
- Clipping meshes [S1].
- Multi-Planar Reformation (MPR) meshes [S1].
- A depth-peeling renderer that outputs fragments with depth, facing (front/back), and mesh ID [S1].

**Outputs:**
- A ray-layer buffer: an array of entries per ray (pixel), where each entry contains a depth, a material ID, and metadata required for ray casting [S1].

**Data Structures:**
- `insideFlag` array: An array indexed by Material ID [S1]. It stores the net count of front-facing minus back-facing fragments for each VOI [S1].
- `rayLayerBuffer`: The output structure storing the sequence of layers for each ray [S1].

**Algorithm Steps:**
1. **Peeling:** Render the scene using a depth-peeling algorithm to produce fragments with depth, facing, and mesh ID [S1].
2. **Inside Flag Update:** For every fragment generated (even if discarded by the peeling depth test), update the `insideFlag` array for its associated Material ID to track the net difference between front-facing and back-facing fragments [S1].
3. **Determine Current Material:** Scan the `insideFlag` array to find the Material ID of the enclosing VOI with the highest priority, denoted as `currentId` [S1]. A VOI is considered enclosing if its `insideFlag` is non-zero, indicating the ray is inside the volume defined by that VOI [S1]. Priority determines which VOI takes precedence if multiple VOIs enclose the same point [S1].
4. **Layer Buffer Writing:** Compare `currentId` with the material ID of the previous layer in the `rayLayerBuffer` for the current ray [S1]. If `currentId` differs from the previous layer's ID, write a new entry to the buffer with `currentId` and the current fragment's depth [S1]. A back-facing fragment indicates the exit of a contributing VOI, so `currentId` will differ from the ID of the VOI being exited [S1].
5. **Clipping Mesh Handling:** If the fragment belongs to a clipping mesh: if front-facing, clear all previous layers in the `rayLayerBuffer` for this ray [S1]. If back-facing, mark layer generation as finished for this ray [S1].
6. **MPR Mesh Handling:** If the fragment belongs to an MPR mesh: write the MPR layer directly to the buffer [S1]. If the MPR is currently inside a non-empty layer, append an entry with the same depth as the MPR but using the previous material ID to continue the intersected layer [S1].
7. **Optimization (Empty Space Merging):** After generating layers, scan for empty segments between adjacent `mtIdVolume` layers [S1]. If the depth distance between two adjacent volume layers is shorter than a given threshold, merge them into a single layer to reduce buffer complexity [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_ray_layer_buffer(material_ids, priorities, fragments, merge_threshold):
    # Initialization
    insideFlags = {mtId: 0 for mtId in material_ids}
    rayLayerBuffer = []
    previousLayerId = -1  # Represents background/empty space
    layer_generation_finished = False
    background_id = -1

    # Process fragments in depth order (provided by peeling)
    for fragment in fragments:
        if layer_generation_finished:
            break

        mtId = fragment.mesh_id

        # 1. Update inside flags for the fragment's material ID
        # Counts front/back difference even if fragment is discarded
        if fragment.is_front_facing:
            insideFlags[mtId] += 1
        else:
            insideFlags[mtId] -= 1

        # 2. Determine current enclosing material ID
        # Find mtId with non-zero insideFlag and highest priority
        currentId = background_id
        best_priority = -float('inf')
        for id in material_ids:
            if insideFlags[id] != 0:  # Enclosing
                if priorities[id] > best_priority:
                    best_priority = priorities[id]
                    currentId = id

        # 3. Handle Clipping Meshes
        if fragment.is_clipping_mesh:
            if fragment.is_front_facing:
                # Clear previous layers
                rayLayerBuffer.clear()
                previousLayerId = background_id
            else:
                # Mark generation as finished
                layer_generation_finished = True
            continue

        # 4. Handle MPR Meshes
        if fragment.is_mpr_mesh:
            # Write MPR layer directly
            rayLayerBuffer.append({'depth': fragment.depth, 'material_id': fragment.mpr_material_id})
            
            # If inside a non-empty layer, append continuation entry
            if previousLayerId != background_id:
                rayLayerBuffer.append({'depth': fragment.depth, 'material_id': previousLayerId})
            
            previousLayerId = fragment.mpr_material_id
            continue

        # 5. Handle VOI Fragments
        # If currentId differs from previous layer, write new layer
        if currentId != previousLayerId:
            rayLayerBuffer.append({'depth': fragment.depth, 'material_id': currentId})
            previousLayerId = currentId

    # 6. Post-processing optimization: Merge short empty segments between volume layers
    merged_buffer = []
    for i, entry in enumerate(rayLayerBuffer):
        if entry['material_id'] == background_id:
            # Check if it's an empty segment between two volume layers
            if i > 0 and i < len(rayLayerBuffer) - 1:
                prev_entry = merged_buffer[-1] if merged_buffer else None
                next_entry = rayLayerBuffer[i+1]
                if prev_entry and prev_entry['material_id'] != background_id and next_entry['material_id'] != background_id:
                    gap = next_entry['depth'] - prev_entry['depth']
                    if gap < merge_threshold:
                        # Skip empty entry, effectively merging the adjacent volume layers
                        continue
        merged_buffer.append(entry)

    return merged_buffer
```

**Edge Cases and Pitfalls:**
- **Identical Depth Fragments:** Standard peeling may output only one fragment when two fragments have identical depths, leading to incorrect `insideFlags` [S1]. This occurs when surface common points project exactly to pixel centers or when back-facing surfaces touch front-facing surfaces of the same VOI (common at bounding box corners) [S1].
- **Hardware Depth Test Limitations:** Modifying depth in a fragment program may disable hardware depth testing on some GPUs [S1].

## Subtopics

### Identical Depth Fragment Handling
A method to resolve ambiguity when two fragments at the same pixel have identical depths, which causes standard peeling to output only one and produce incorrect `insideFlags` [S1]. It encodes depth, facing, and mesh ID into a new number (similar to ray-layer buffer entry encoding) and sets it as the modified depth in the peeling fragment program [S1]. If hardware does not support depth testing with modified depth, the encoded value is written to a color channel and compared using MIN or MAX operations of the frame buffer [S1]. This issue is rare but common at corners/edges of non-empty-space bounding boxes where back-facing surfaces touch front-facing surfaces of the same VOI [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method requires multiple rendering passes for depth peeling [S1].
- **Memory Complexity:** Requires storage for `insideFlags` (size proportional to number of material IDs) and the ray-layer buffer (size proportional to number of layers per ray) [S1].
- **Strengths:** Correctly handles nested, self-intersecting VOIs and preserves material priority information which hardware stencil buffers cannot [S1]. Supports clipping and MPR meshes explicitly [S1].
- **Limitations:** Requires multiple rendering passes for depth peeling. Identical depth handling adds complexity and potential hardware compatibility issues [S1].
- **When to use:** When rendering complex scenes with nested, overlapping volumes where material priority and correct enclosure detection are critical, and standard CSG stencil methods are insufficient [S1].

## Background
The method originates from the work on Multi-layer Volume Ray Casting on GPU, specifically the layer generation phase [S1]. It was developed to address the limitations of standard GPU-based CSG stencil buffers in the context of volume rendering, where each VOI has a priority and ID critical for layer placement [S1]. The approach builds on depth peeling techniques and adapts them for volume data structures [S1].

## Sources
[S1] Multi-layer Volume Ray Casting on GPU, https://doi.org/10.2312/vg/vg10/005-012, fetched 2026-10-26
