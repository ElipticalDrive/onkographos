# Space-Leaping 2 (SL2)

Also called: BF-SL2, Coh-SL2, Space-leaping SL2 (SL2), temporal ray sampling intervals

## Overview
Space-Leaping 2 (SL2) is a view-dependent preprocessing strategy for time-varying volume rendering that computes the sampling interval for each pixel of the T-Buffer as the position of the first and last samples along the ray that have a relevant value at some frame in the sequence [S1]. It distinguishes itself from its sibling [Space Leaping](5863-space-leaping.md) by skipping not only empty voxels but also non-selected ones [S1]. While it incurs a higher preprocessing cost than SL1 variants, it provides more efficient space-leaping for successive frames [S1].

## How it works
**Inputs:**
- A time-varying volume dataset encoded as Temporal Run-Lengths (TRL) [S1].
- A sequence of frames $F_1, \dots, F_N$ [S1].
- A camera viewpoint [S1].

**Outputs:**
- A set of sampling intervals $[t_{start}, t_{end}]$ for each pixel in the T-Buffer, defining the range of samples along the ray that contain relevant data [S1].

**Data Structures:**
- **T-Buffer:** Stores the temporal run-lengths for each pixel [S1].
- **Sampling Interval Map:** For each pixel, stores the minimum and maximum sample indices along the ray that are relevant in any frame of the sequence [S1].

**Steps:**
1. **Ray Traversal:** For each pixel in the image, traverse the ray through the volume data by iterating over all sample codes along the ray [S1].
2. **Identify Relevant Samples:** Scan the sample codes across all frames to identify the first sample index $i_{min}$ and the last sample index $i_{max}$ that have a relevant value in at least one frame [S1].
   - A sample is "relevant" if it is non-empty and belongs to a selected modality [S1].
3. **Skip Voxels:** During the traversal, skip voxels that are empty or non-selected [S1].
4. **Compute Interval:** Set the sampling interval for the pixel to $[i_{min}, i_{max}]$ [S1].
5. **Multimodal Handling:** If the dataset is multimodal, compute the sampling intervals separately for each modality [S1]. During integration, consult only the TRLs of the modalities corresponding to the current interval [S1].
6. **Apply to Rendering:** Use the computed intervals to limit the ray integration range for all frames in the sequence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sl2_intervals(volume_data, image_width, image_height, ray_step, num_frames):
    """
    Computes sampling intervals for SL2.
    volume_data: 3D array or structure containing sample codes for all frames.
    image_width, image_height: Dimensions of the output image.
    ray_step: Step size along the ray for sampling.
    num_frames: Total number of frames in the sequence.
    Returns: Dictionary mapping (x, y) to (start_idx, end_idx).
    """
    intervals = {}
    ray_length = volume_data.ray_length  # Number of samples per ray

    for y in range(image_height):
        for x in range(image_width):
            # Generate ray for pixel (x, y) [G]
            ray_origin = camera.get_origin(x, y)
            ray_direction = camera.get_direction(x, y)

            min_idx = None
            max_idx = None

            # Traverse all sample codes along the ray
            for idx in range(ray_length):
                sample_pos = ray_origin + idx * ray_step * ray_direction
                sample_code = volume_data.get_code(sample_pos)

                # Check if sample is relevant in any frame
                is_relevant = False
                for f in range(num_frames):
                    # Relevance defined by non-empty and selected modality status [S1]
                    if sample_code[f] is not empty and sample_code[f] is selected:
                        is_relevant = True
                        break

                if is_relevant:
                    if min_idx is None or idx < min_idx:
                        min_idx = idx
                    if max_idx is None or idx > max_idx:
                        max_idx = idx

            if min_idx is not None:
                intervals[(x, y)] = (min_idx, max_idx)
            else:
                intervals[(x, y)] = None

    return intervals
```

**Parameters:**
- **Preprocessing Cost:** Between one-third and one-half the cost of rendering one frame in the sequential method [S1].
- **Image Size:** Affects preprocessing cost, but has no visible influence on the overall rendering cost [S1].

**Edge Cases and Pitfalls:**
- **Viewpoint Change:** Requires recomputation of all intervals, resulting in higher preprocessing cost [S1].
- **Multimodal Data:** Intervals must be computed separately for each modality to ensure correct integration [S1].

## Subtopics

### BF-SL2
A sequential variant of SL2 using the BF rendering strategy. It outperforms BF-SL1 by providing more efficient space-leaping for successive frames [S1].

### Coh-SL2
A coherent variant of SL2. It outperforms Coh-SL1 by leveraging frame-to-frame coherence in addition to the temporal ray sampling intervals [S1].

### Coh-SL3
A frame-to-frame coherent rendering strategy that uses adaptive space-leaping [S1]. The first frame incurs a higher cost than other strategies, but benefits from adaptive space-leaping [S1]. In large datasets using the out-of-core strategy, blocks are pruned before loading due to ray and temporal coherency [S1]. The average cost of the remaining frames is lower than in other methods [S1]. Starting from the second frame, the space-leaping interval is at most as large as in SL2 [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Requires storage for the T-Buffer and the interval map [S1].
- **Performance:** In datasets with significant empty space, SL2 produces considerable time savings even for a low number of frames [S1]. BF-SL2 outperforms BF-SL1, and Coh-SL2 outperforms Coh-SL1 [S1].
- **Strengths:** More efficient space-leaping than SL1 variants; skips non-selected voxels [S1].
- **Limitations:** Higher preprocessing cost; requires recomputation for viewpoint changes [S1].
- **When to Use:** Time-varying volumes with significant empty or non-selected regions [S1].
- **When Not to Use:** Dynamic viewpoints requiring frequent interval recomputation [S1].

## Background
SL2 was introduced in the context of ray-casting time-varying volume data sets with frame-to-frame coherence [S1]. It builds on the Temporal Run-Length (TRL) encoding, which compresses the voxel model while keeping spatial order and allowing fast prediction of changes along time [S1]. The method is part of a family of three space-leaping strategies designed to exploit temporal coherence in volume animation rendering [S1].

## Sources
[S1] Ray-casting time-varying volume data sets with frame-to-frame coherence, https://doi.org/10.1117/12.649814, fetched 2026-10-26
