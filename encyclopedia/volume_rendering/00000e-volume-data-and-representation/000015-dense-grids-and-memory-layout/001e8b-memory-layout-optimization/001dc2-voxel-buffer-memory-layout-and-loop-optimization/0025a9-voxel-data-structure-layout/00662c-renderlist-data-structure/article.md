# RenderList Data Structure

Also called: RTVR RenderList Data Structure

## Overview
The RenderList is a secondary data structure storing only preprocessed, relevant voxels as a list or array to enable efficient rendering and space leaping without relying on regular grid neighborhood assumptions [S1, unofficial]. It solves the inefficiency of rendering volumes with intermixed clusters of relevant and irrelevant voxels, where traditional space-leaping schemes fail due to low granularity of empty and full regions [S1, unofficial]. Unlike sibling methods that optimize dense grid memory layout, this approach reduces data volume by excluding voxels with low gradient magnitudes or values below a threshold, achieving significant data reduction and high rendering performance [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A dense volume dataset and a relevance criterion (e.g., thresholding or gradient magnitude) [S1, S2, unofficial].
*   **Output:** A `RenderList` containing only voxels classified as relevant, sorted and grouped for efficient rendering [S1, unofficial].

**Data Structures:**
The structure consists of an array of `RenderListEntry` objects [S1, unofficial].
1. **RenderList:** An array of `RenderListEntry` objects [S1, unofficial].
2. **RenderListEntry:** A group of voxels sharing an identical 'key' attribute value [S1, unofficial].
    * **Fields:**
        * `Key`: The value of the sorting attribute, stored once for the entire group [S1, unofficial].
        * `Voxels`: A list of individual voxel attributes [S1, unofficial].
3. **Voxel Attribute (32-bit structure):**
    * `x`: 8 bits for coordinate resolution [S2, unofficial].
    * `y`: 8 bits for coordinate resolution [S2, unofficial].
    * `Attributes`: 16 bits total, typically split into a 12-bit field and a 4-bit field [S2, unofficial].

**Numbered Steps:**
1. **Extraction:** Iterate through the volume and extract voxels that meet the relevance criteria, such as having a value above a threshold or a gradient magnitude above a threshold [S1, S2, unofficial].
2. **Attribute Storage:** For each relevant voxel, store its position (`x`, `y`) and data attributes (data value, gradient information) in a temporary list [S1, unofficial].
3. **Sorting:** Sort the extracted voxels by a specific 'key' attribute to optimize for the rendering mode [S1, unofficial].
    * *Example:* For Maximum Intensity Projection (MIP), sort by decreasing data value [S1, unofficial].
    * *Example:* For DVR, sort by front-to-back or back-to-front order [S1, unofficial].
4. **Grouping:** Group voxels with identical key attribute values into `RenderListEntry` blocks [S1, unofficial].
    * Store the `Key` value once per group [S1, unofficial].
    * Store individual voxel attributes (position, data value, gradient) within the group [S1, unofficial].
5. **List Construction:** Sort all `RenderListEntry` objects by their `Key` value to form the final `RenderList` [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
* **Coordinate Resolution:** 8 bits per axis (x and y), allowing 256 discrete positions per axis within the slice [S2, unofficial].
* **Attribute Bit Depth:** 16 bits total, typically split into a 12-bit field and a 4-bit field [S2, unofficial].
* **Relevance Threshold:** Not given in the sources.

**Edge Cases and Pitfalls:**
* **Loss of Neighborhood Information:** Because voxels are stored individually in a list rather than a grid, spatial neighbors are not implicitly available [S1, unofficial]. Interpolation is non-trivial and voxels must be treated individually, often requiring splatting or look-up tables for projection [S1, unofficial].
* **Coordinate Handling:** The 32-bit structure stores only x and y coordinates (8 bits each) alongside 16 bits of data attributes [S2, unofficial]. The z-coordinate (slice index) is not explicitly stored in the voxel structure, implying that RenderLists are typically generated per-slice or require external context for 3D positioning [S2, unofficial].
* **Transfer Function Implementation:** The 16-bit attribute field is used for data attributes, and transfer functions are implemented using look-up tables (LUTs) based on these attributes (e.g., gradient vectors) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_render_list(volume_slice, relevance_criterion, sort_key_func):
    """
    Builds a RenderList for a single slice from a dense volume.
    
    Args:
        volume_slice: 2D list of voxel data for one slice.
        relevance_criterion: Function returning True if voxel is relevant.
        sort_key_func: Function returning the key value for sorting.
        
    Returns:
        render_list: List of RenderListEntry objects.
    """
    relevant_voxels = []
    
    # Step 1 & 2: Extract and store attributes
    for y in range(len(volume_slice)):
        for x in range(len(volume_slice[y])):
            voxel = volume_slice[y][x]
            if relevance_criterion(voxel):
                # Conceptual 32-bit structure fields
                attrs = {
                    'x': x,
                    'y': y,
                    'data_value': voxel[0],
                    'gradient': voxel[1]
                }
                key = sort_key_func(voxel)
                relevant_voxels.append((key, attrs))
    
    # Step 3: Sort by key
    relevant_voxels.sort(key=lambda item: item[0])
    
    # Step 4 & 5: Group and construct RenderList
    render_list = []
    if not relevant_voxels:
        return render_list
        
    current_key = relevant_voxels[0][0]
    current_group = []
    
    for key, attrs in relevant_voxels:
        if key != current_key:
            # Finalize previous group
            entry = RenderListEntry(key, current_group)
            render_list.append(entry)
            # Start new group
            current_key = key
            current_group = []
        current_group.append(attrs)
        
    # Finalize last group
    if current_group:
        entry = RenderListEntry(current_key, current_group)
        render_list.append(entry)
        
    return render_list

class RenderListEntry:
    def __init__(self, key, voxels):
        self.key = key
        self.voxels = voxels # List of voxel attribute dicts
```

## Operating characteristics
* **Time Complexity:** Preprocessing is $O(N)$ where $N$ is the total number of voxels, due to extraction and sorting [G]. Rendering is $O(M)$ where $M$ is the number of relevant voxels [G].
* **Memory Complexity:** $O(M)$, where $M$ is the number of relevant voxels [G]. Storage is less than or comparable to the original volume if a significant portion is irrelevant [S1, unofficial].
* **Measured Performance:** High rendering performance due to data reduction and optimized sorting [S2, unofficial].
* **Scaling:** Scales well with data reduction; efficiency depends on the sparsity of relevant voxels [G].
* **Strengths:** Efficient for intermixed clusters of relevant/irrelevant voxels where space leaping is inefficient [S1, unofficial]. Enables fast rendering via sorted lists and grouped entries [S1, unofficial]. Suitable for network transmission [S1, unofficial].
* **Limitations:** Loss of neighborhood information makes interpolation difficult [S1, unofficial]. Limited coordinate and attribute precision (8-bit x/y, 16-bit attributes) [S2, unofficial]. Requires preprocessing overhead [S1, unofficial].
* **When to Use:** When rendering volumes with sparse or intermixed relevant regions, and when rendering speed is critical [G].
* **When Not to Use:** When dense neighborhood interpolation is required, or when the volume is mostly relevant (overhead of list management may outweigh benefits) [G].

## Background
The RenderList data structure was introduced as part of the Real-Time Volume Rendering (RTVR) system to optimize internal data structures for efficient rendering [S2, unofficial]. It was proposed as a novel approach to space leaping, addressing the limitations of traditional schemes that assume large granularities of empty and full regions [S1, unofficial]. The structure is a key component of the RTVR pipeline, which uses optimized internal data structures for efficient rendering [S2, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S2] Feature-based Volume Rendering of Simulation Data, https://old.cescg.org/CESCG-2003/MMlejnek/index.html, fetched 2026-10-27 (unofficial)
