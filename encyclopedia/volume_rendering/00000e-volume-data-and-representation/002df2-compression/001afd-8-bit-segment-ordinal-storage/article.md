# 8-bit segment ordinal storage
Also called: 8-bit shadow volume storage, SegmentedVolumeData

## Overview
8-bit segment ordinal storage maps each voxel in a volume to a single integer identifier (0–255) using a compact 8-bit texture, enabling distinct rendering styles per segment [S2, unofficial]. It differs from explicit coordinate lists by offering random access and lower memory overhead for dense segmentations (≥33% coverage), while differing from sparse structures by storing data in a dense grid format [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume grid of dimensions $W \times H \times D$ [G].
*   **Input:** A 3D texture `segmentedVoxels` containing segment identifiers [S2, unofficial].
*   **Input:** An array of rendering styles `renderStyle` [S2, unofficial].
*   **Output:** A dense 3D array of 8-bit unsigned integers where each voxel $(x,y,z)$ holds an 8-bit segment ID [S1, unofficial].
*   **Output:** A rendering pipeline that applies the style indexed by the segment ID to the underlying volume data [S2, unofficial].

**Data Structures:**
1.  **Segment Ordinal Volume:** A dense 3D array (or 3D texture) of 8-bit unsigned integers [S1, unofficial].
    *   **Layout:** One byte per voxel [S1, unofficial].
    *   **Size:** $W \times H \times D$ bytes [S1, unofficial].
    *   **Content:** The value at index $(x,y,z)$ is the segment ID $S_{x,y,z} \in [0, 255]$ [S1, unofficial].
2.  **Rendering Style Array:** An array of `X3DVolumeRenderStyleNode` objects indexed by segment ID [S2, unofficial].
    *   **Indexing:** The segment ID $S_{x,y,z}$ serves as the direct index into this array [S2, unofficial].

**Steps:**
1.  **Segmentation:** Assign each voxel in the volume to a single segment [S1, unofficial].
2.  **Encoding:** Store the segment ID for each voxel in the 8-bit `segmentedVoxels` texture [S1, unofficial].
    *   If the texture has 4 components, the Alpha channel stores the segment ID [S2, unofficial].
    *   If the texture has 2 components, the sources do not specify the exact channel mapping beyond requiring the identifier to be stored in the texture [S2, unofficial].
3.  **Rendering Lookup:** For each voxel $(x,y,z)$ during ray marching or casting:
    *   Read the segment ID $S_{x,y,z}$ from the `segmentedVoxels` texture [S2, unofficial].
    *   Check if `segmentEnabled` is true [S2, unofficial].
    *   If true, retrieve the rendering style $Style_{S_{x,y,z}}$ from the `renderStyle` array using $S_{x,y,z}$ as the index [S2, unofficial].
    *   If `renderStyle` is empty, apply a default `OpacityMapVolumeStyle` [S2, unofficial].
    *   Apply $Style_{S_{x,y,z}}$ to the volumetric data at $(x,y,z)$ [S2, unofficial].

**Parameters:**
*   **Max Segments:** 256 (due to 8-bit depth) [S1, unofficial].
*   **segmentEnabled:** Boolean flag to toggle segment-based styling [S2, unofficial].
*   **renderStyle:** Array of `X3DVolumeRenderStyleNode` objects that defaults to `OpacityMapVolumeStyle` if unspecified [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Fractional Segmentation:** This method cannot represent voxels belonging to multiple segments simultaneously, as fractional segmentation would require more memory and increase access complexity [S1, unofficial].
*   **Texture Component Ambiguity:** If a 3-component texture is supplied, the Red and Green components are repurposed for auxiliary 2D data, which may conflict with standard RGB color expectations [S2, unofficial].
*   **Boundary Conditions:** The method assumes the 3D texture dimensions match the volume dimensions, requiring implementation-specific clamping or interpolation for mismatches [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_segmented_voxel(x, y, z, volume_data, segmented_voxels_texture, render_style_array, segment_enabled):
    # Sample the 3D texture at (x,y,z)
    rgba = segmented_voxels_texture.sample(x, y, z)
    # The alpha component defines the segment identifier [S2, unofficial]
    segment_id = min(255, int(rgba.a * 255))

    if not segment_enabled:
        style = get_default_style()
    else:
        if not render_style_array:
            style = get_default_style()
        else:
            # Clamp index to array bounds [G]
            index = min(segment_id, len(render_style_array) - 1)
            style = render_style_array[index]

    # Apply the retrieved style to the underlying volume data [G]
    rendered_value = apply_style(style, volume_data[x, y, z])
    return rendered_value

def get_default_style():
    # Returns an OpacityMapVolumeStyle node with default values [S2, unofficial]
    return {"opacity_map": [0.0, 1.0], "color_map": "default"}

def apply_style(style, value):
    # Standard volume rendering step: map scalar value to color/opacity using style parameters [G]
    return style["color_map"].map(value) * style["opacity_map"].map(value)
```

## Subtopics

### Sparse structures
Stores only non-empty voxels using hierarchical structures like octrees [G]. Sets apart by skipping empty space, unlike the dense grid of this method. Choose when coverage is below 33% to minimize memory. [Sparse structures](5-sparse-structures.md)

### Deferred Filtering Architecture for Compressed Volumes
A GPU rendering architecture that defers decompression and filtering until ray traversal [G]. Sets apart by handling compressed data on-the-fly, unlike this method's direct texture lookup. Choose when rendering highly compressed volumes on modern GPUs [G]. [Deferred Filtering Architecture for Compressed Volumes](857-deferred-filtering-architecture-for-compressed-volumes.md)

### S3Dc GPU Decompression and Rendering
A specialized GPU compression scheme for volume data [G]. Sets apart by using block-based compression and hardware acceleration, unlike this method's uncompressed ordinal map. Choose when maximum throughput is needed for large compressed datasets [G].(1190-s3dc-gpu-decompression-and-rendering.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel for segment ID lookup and style application [G].
*   **Memory Complexity:** $O(W \times H \times D)$ bytes for the segment ordinal volume [S1, unofficial].
*   **Performance:** Fast random access allows efficient ray marching without decompression overhead [S1, unofficial][G].
*   **Strengths:** Simple implementation, random access, low memory for dense segments, supports per-segment rendering styles [S1, unofficial][S2, unofficial].
*   **Limitations:** Limited to 256 segments, cannot represent fractional/multi-label voxels, and is less efficient than sparse structures for very sparse data [S1, unofficial].
*   **When to use:** When the volume has distinct, non-overlapping segments and rendering styles need to vary per segment [S2, unofficial].
*   **When not to use:** When fractional segmentation is required, when the number of segments exceeds 255, or when memory is extremely constrained and coverage is low (<33%) [S1, unofficial].

## Background
The method originates from research in volume visualization, specifically in the context of non-photorealistic illustration and medical image rendering [S1, unofficial]. It was formalized in the X3D standard for volume rendering, where it is known as `SegmentedVolumeData` [S2, unofficial]. The concept of using a "shadow volume" to record segment ordinals was proposed as an efficient alternative to explicit coordinate lists for segmentations with high voxel coverage [S1, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA469447: Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration, https://archive.org/details/DTIC_ADA469447, fetched 2026-10-26 (unofficial)
