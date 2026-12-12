# Hardware-Assisted Volume Streaming
Also called: HAVS (Hardware-Assisted Volume Streaming), HAVS2, HAVS6
## Overview
Hardware-Assisted Volume Streaming (HAVS) is an irregular volume rendering technique that streams volume data to perform rendering, solving the problem of GPU memory limitations when handling large datasets that exceed available capacity [S1, unofficial]. It distinguishes itself from sibling methods like HAPT by performing more accurate visibility sorting compared to centroid-based sort methods, while avoiding the performance loss associated with repeatedly uploading and downloading large volume chunks to GPU memory [S1, unofficial].
## How it works
Inputs: Streaming volume data (e.g., tetrahedral meshes); Camera parameters [G].
Outputs: Rendered image [G].

Data Structures:
- Streaming Buffer: Holds a chunk of volume primitives (e.g., tetrahedra) currently being processed [G].
- Sorting Structure: Utilizes hardware-assisted sorting mechanisms to order fragments for correct blending [G].

Steps:
1. Request a chunk of volume data from the source (streaming model) [G].
2. Project volume primitives (e.g., tetrahedra) to screen space [G].
3. Perform visibility sorting on the projected primitives/fragments. HAVS achieves higher accuracy than HAPT's centroid sort methods [S1, unofficial].
4. Render the sorted primitives to the frame buffer [G].
5. Repeat for subsequent chunks until the frame is complete [G].

Parameters:
- Chunk Size: Not given in the sources. [G]
- Sorting Depth/Width: Not given in the sources. [G]

Edge Cases and Pitfalls:
- Memory Limitations: Algorithms requiring the whole volume on GPU memory (like PTINT or HARC) suffer performance loss due to uploading/downloading chunks; HAVS avoids this by streaming [S1, unofficial].
- Sorting Accuracy: Less accurate sorting (as in HAPT) may lead to visual artifacts; HAVS mitigates this with more accurate sorting [S1, unofficial].

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_havs(camera, volume_stream):
    # Initialize frame buffer with zeros
    frame_buffer = [0.0] * (camera.width * camera.height * 4)
    
    # Stream volume data in chunks
    for chunk in volume_stream:
        # Project primitives to screen space
        projected_primitives = []
        for prim in chunk:
            screen_verts = []
            for v in prim.vertices:
                clip = camera.modelview @ v
                if clip.w > 0:
                    screen_verts.append((clip.x / clip.w, clip.y / clip.w, clip.z / clip.w))
            projected_primitives.append({"vertices": screen_verts, "depth": sum(v[2] for v in screen_verts) / len(screen_verts)})
        
        # Perform hardware-assisted visibility sorting
        # Note: Specific sorting algorithm details are not provided in sources.
        # It is described as more accurate than HAPT's centroid sort [S1, unofficial].
        sorted_primitives = sorted(projected_primitives, key=lambda p: p["depth"], reverse=True)
        
        # Render sorted primitives
        for prim in sorted_primitives:
            # Rasterize triangle, compute color, and blend into frame buffer [G]
            # Note: Fragment color computation and blending steps are not detailed in sources [S1, unofficial].
            pass
                
    return frame_buffer
```
## Subtopics

### [Hardware Assisted Visibility Sorting (HAVS)](2918-hardware-assisted-visibility-sorting-havs.md)
Hardware Assisted Visibility Sorting (HAVS) is a hybrid volume rendering algorithm for unstructured grids that combines object-space sorting on the CPU with image-space fragment sorting on the GPU using a k-buffer. It solves the problem of rendering large, non-convex unstructured meshes where explicit fragment ordering is required, unlike regular grids which can rely on generation order. HAVS is distinguished from its siblings by its reliance on a fixed-depth sorting network (k-buffer) to handle visibility, offering a robust compromise between implementation complexity, image quality, and performance, though it may produce artifacts if fragments are highly out of order.

## Operating characteristics
Time Complexity: Not given in the sources. [G]
Memory Complexity: Low GPU memory footprint compared to methods storing the entire volume (e.g., PTINT, HARC) [S1, unofficial].
Measured Performance:
- Torso dataset (HAVS2): 3.7 FPS, 4.01 M Tet/s [S1, unofficial].
- Fighter dataset (HAVS2): 2.9 FPS, 4.12 M Tet/s [S1, unofficial].
Strengths: Accurate visibility sorting; low GPU memory usage; flexible pipeline [S1, unofficial].
Limitations: Not given in the sources. [G]
When to use: Large irregular volumes that exceed GPU memory; when accurate visibility sorting is required [S1, unofficial].
When not to use: Not given in the sources. [G]
## Background
Origin: HAVS is an irregular volume renderer that streams volume data [S1, unofficial]. It is one of the most popular irregular volume renderers [S1, unofficial].
History: Variants include HAVS2 and HAVS6 [S1, unofficial].
Usage: Used for rendering large, irregular volume datasets (e.g., torso and fighter datasets) [S1, unofficial].
## Sources
[S1] (PDF) Hardware-Assisted Projected Tetrahedra - Academia.edu, https://www.academia.edu/16536671/Hardware_Assisted_Projected_Tetrahedra, fetched 2026-10-28 (unofficial)
