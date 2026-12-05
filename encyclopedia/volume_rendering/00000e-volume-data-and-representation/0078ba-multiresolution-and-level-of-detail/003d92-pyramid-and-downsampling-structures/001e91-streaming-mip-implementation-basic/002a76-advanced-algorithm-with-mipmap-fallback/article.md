# Advanced Algorithm with Mipmap Fallback

Also called: Advanced Algorithm with Approximation, Approximate Rendering with Mipmap Fallback, Second Display Mode

## Overview
This method is a display mode for streamed voxel rendering that maintains frame rate stability during camera motion by substituting missing data with coarser mipmap levels [S1][S2, unofficial]. It provides an immediate, albeit approximate, visual result to avoid the latency of iterative interrupt/resume updates, achieving full accuracy within a few frames once the camera settles [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Current camera state, ray trajectory, existing mipmap levels in GPU memory, upload budget [S1][S2, unofficial].
- Output: Rendered image frame [S1][S2, unofficial].

**Data Structures:**
- Node Timestamps: Each node and brick in the $N^3$-tree maintains a timestamp that is reset upon usage and manages an LRU pool for subdivision or fusion [S2, unofficial].

**Steps:**
1. Check if data at the needed resolution is present [S2, unofficial].
2. If missing, try a higher mipmap level (coarser resolution) [S1][S2, unofficial].
3. If no higher level is present or the available data is too coarse, resort to the iterative interrupt/resume method [S1][S2, unofficial].
4. Communicate node usage information to the CPU for the entire ray trajectory, not just the first hit, to update timestamps and manage the LRU pool [S2, unofficial].
5. Fix a budget for data upload to deliver a relatively stable frame rate [S1][S2, unofficial].

**Parameters:**
- Upload Budget: A fixed limit on data transfer per frame to stabilize frame rates [S1][S2, unofficial].
- Coarseness Threshold: The maximum allowable mipmap level before falling back to iterative updates. Not given in the sources [G].

**Edge Cases:**
- Strong Motion: Missing data is most likely during strong motion; mipmap fallback is effective here as human perception of detail is reduced [S1][S2, unofficial].
- Camera Settling: Once motion stops, accurate rendering is achieved within a few frames as missing data is fetched [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(camera, rays, mipmap_levels, upload_budget):
    frame_buffer = []
    used_nodes = []
    for ray in rays:
        # Determine required mipmap level based on screen-space coverage or distance
        # Not given in the sources.
        required_level = compute_required_level(ray, camera)
        
        # Check if data at the needed resolution is present
        if mipmap_levels[required_level].contains(ray):
            color = trace_ray(ray, mipmap_levels[required_level])
            used_nodes.append(ray.hit_node)
        else:
            # If missing, try a higher mipmap level (coarser resolution)
            fallback_level = None
            for l in range(required_level + 1, len(mipmap_levels)):
                if mipmap_levels[l].contains(ray):
                    fallback_level = l
                    break
            
            # If no higher level is present or the available data is too coarse,
            # resort to the iterative interrupt/resume method
            if fallback_level is not None and fallback_level <= COARSENESS_THRESHOLD:
                color = trace_ray(ray, mipmap_levels[fallback_level])
                used_nodes.append(ray.hit_node)
            else:
                trigger_data_update(ray, upload_budget)
                if fallback_level is not None:
                    color = trace_ray(ray, mipmap_levels[fallback_level])
                else:
                    color = trace_ray(ray, None)
                used_nodes.append(ray.hit_node)
        frame_buffer.append(color)
    
    # Communicate node usage information to the CPU for the entire ray trajectory
    # Not given in the sources.
    update_node_timestamps(used_nodes)
    return frame_buffer

def compute_required_level(ray, camera):
    # Not given in the sources.
    return 0

def trace_ray(ray, level_data):
    # Standard volume rendering step
    return ray.cast(level_data)

def trigger_data_update(ray, budget):
    # Not given in the sources.
    pass

def update_node_timestamps(nodes):
    # Not given in the sources.
    pass
```

## Subtopics

### [Streaming MIP Construction](1815-streaming-mip-construction.md)
Focuses on building the mipmap pyramid efficiently. Choose when data preparation is the bottleneck.

### [Block Inspection (Streamed)](6010-block-inspection-streamed.md)
Inspects blocks on-demand. Choose when random access patterns dominate.

### [Conical MImP](7656-conical-mimp.md)
Uses conical filters for smoother transitions. Choose when visual quality at boundaries is critical.

### [Sparse Volume Texture Mip Mapping](7955-sparse-volume-texture-mip-mapping.md)
Optimizes storage for sparse data. Choose when memory bandwidth is limited.

### [Spread-space MIP chain with luminance weighting](9093-spread-space-mip-chain-with-luminance-weighting.md)
Uses luminance for weighting. Choose when perceptual quality is prioritized over geometric accuracy.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Performance:** Delivers stable frame rates during motion by avoiding long waits for data [S1][S2, unofficial]. Accuracy is approximate during motion but converges to full resolution quickly after camera settles [S1][S2, unofficial].
- **Strengths:** Reduces latency, improves perceived smoothness during motion [G].
- **Limitations:** Visual artifacts may occur during rapid motion due to mipmap blurring. Iterative fallback can still cause stutters if data is severely missing [G].
- **When to Use:** Real-time applications with dynamic camera motion where frame rate stability is more important than perfect geometric accuracy during movement [G].
- **When Not to Use:** Static scenes or applications requiring strict geometric precision at all times [G].

## Background
Originated in the GigaVoxels project and further detailed in Ray-Guided Streaming research [S1][S2, unofficial]. The method was introduced to address the performance penalties of strict data completeness in streamed voxel rendering [S1][S2, unofficial]. It leverages the perceptual fact that humans are less sensitive to detail during motion [S1][S2, unofficial].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S2] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
