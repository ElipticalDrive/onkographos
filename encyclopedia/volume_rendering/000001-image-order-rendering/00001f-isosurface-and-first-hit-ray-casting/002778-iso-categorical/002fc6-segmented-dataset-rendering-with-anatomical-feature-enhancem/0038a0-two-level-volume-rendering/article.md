# Two-level volume rendering

Also called: 2lVR, RTVR, Two-Level Volume Rendering with RTVR, object-aware volume rendering

## Overview
Two-level volume rendering (2lVR) is a technique that segments viewing rays into object-specific segments based on a 3D segmentation mask, computes object representatives using object-specific compositing methods (e.g., MIP, DVR), and combines them into a final pixel value using a global compositing method [S2, unofficial][S4][S6, unofficial]. It sets itself apart from standard volume rendering by allowing each labeled object in a segmented volume to be rendered with a different render mode and transfer function, enabling "MIP of MIP" or mixed-mode visualization where depth and occlusion are preserved between distinct objects [S2, unofficial][S4]. It builds on [Segmented Dataset Rendering with Anatomical Feature Enhancement](6118-segmented-dataset-rendering-with-anatomical-feature-enhancem.md) by providing the algorithmic mechanism to apply these distinct rendering modes per object [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset where each voxel has a basic density/value and an explicit object identity number (segmentation mask) [S6, unofficial].
*   **Output:** A 2D image where each pixel contains the color and opacity resulting from the global compositing of local object representatives [S2, S6, unofficial].

**Data Structures:**
1.  **Voxel Data:** Contains a basic density value and an explicit identity number referring to the volume object [S6, unofficial]. The identity number acts as a lookup table for shading/compositing properties [S6, unofficial].
2.  **RenderList (Optional, for software/RTVR implementations):** An array of 32-bit structures containing only voxels of a specific object within one slice [S5, unofficial]. Each structure includes:
    *   8 bits for x coordinate.
    *   8 bits for y coordinate.
    *   16 bits for data attributes (typically split into a 12-bit field and a 4-bit field) [S5, unofficial].
    *   *Note:* This structure restricts data attributes to 16 bits due to the coordinate packing [S5, unofficial].
3.  **Buffers:**
    *   **Object Buffer:** Stores intermediate pixel values and a unique object ID for the currently front-most object being rendered in the local pass [S2, unofficial].
    *   **Global Buffer:** Stores the accumulated result of the inter-object (global) compositing pass [S2, unofficial].

**Parameters:**
*   **Local Rendering Mode:** Assigned per object. Can be Direct Volume Rendering (DVR), Maximum Intensity Projection (MIP), Surface Rendering, or Non-Photorealistic Rendering (NPR) [S3, unofficial][S4].
*   **Global Compositing Method:** Usually DVR compositing [S2, unofficial]. MIP is used only if all objects are rendered using MIP locally ("MIP of MIP") [S2, unofficial].
*   **Clipping:** Can be performed on a per-object basis [S3, unofficial]. Clipped parts can be rendered with separate parameters (e.g., low opacity or contours) for context [S3, unofficial].

**Algorithm Steps:**
The method proceeds in two main passes: Local Rendering and Global Rendering [S2, unofficial][S6, unofficial].

1.  **Segmentation and Object Identification:**
    *   Assign an explicit object identity number to every voxel during segmentation [S6, unofficial].
    *   Voxels are assigned to volume objects [S6, unofficial]. Voxels not belonging to objects of interest (e.g., low gradient magnitudes or values below threshold) may be omitted from further rendering steps to reduce data size [S5, unofficial].

2.  **Local Rendering Pass (Intra-object):**
    *   For each pixel, the viewing ray is partitioned into sub-rays by the intersecting objects [S4].
    *   Initialize the Object Buffer and Global Buffer [S2, unofficial].
    *   Iterate through voxels (or RenderLists) projected onto the image plane [S2, S5, unofficial].
    *   For each projected voxel:
        *   Compare the voxel's object ID with the ID stored in the Object Buffer pixel [S2, unofficial].
        *   **If IDs match:** The voxel belongs to the current object segment [S2, unofficial]. Update the Object Buffer value using the operation corresponding to the object's local rendering mode (e.g., maximum selection for MIP, or blending for DVR) [S2, unofficial].
        *   **If IDs differ:** The ray has entered a new object [S2, unofficial].
            *   Perform an inter-object compositing step: Combine the content of the Object Buffer pixel with the corresponding Global Buffer pixel using the global compositing strategy (MIP or DVR) [S2, unofficial].
            *   Initialize the Object Buffer pixel for the new object according to the current voxel and the new object's local rendering mode [S2, unofficial].
    *   *Note:* In ray-casting implementations, sample points associated with the same volume object and located in a direct neighborhood of the ray section are blended together during this pass [S6, unofficial]. Object membership identity numbers for ray samples are interpolated using Nearest Neighbor interpolation based on surrounding voxel identity numbers [S6, unofficial].

3.  **Global Rendering Pass (Inter-object):**
    *   After all voxels are projected, perform an additional scan to merge any remaining segment values left in the local Object Buffer into the Global Buffer [S2, unofficial].
    *   The Global Buffer now contains the final pixel values, combining the representatives of all intersected objects [S2, unofficial][S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard configuration lookups [G]
def get_local_mode(obj_id): return "DVR"
def get_global_mode(): return "DVR"

# Initialization
object_buffer = [[(0.0, 0)] for _ in range(width * height)]
global_buffer = [0.0] * (width * height)

# Local Rendering Pass
for voxel in segmented_volume:
    x, y = voxel.x, voxel.y
    idx = y * width + x
    current_obj_id = voxel.object_id
    current_val = voxel.value

    buf_id, buf_val = object_buffer[idx]

    if buf_id == current_obj_id:
        # Same object segment: Update local buffer using local rendering mode
        local_mode = get_local_mode(current_obj_id)
        if local_mode == "MIP":
            object_buffer[idx] = (max(buf_val, current_val), buf_id)
        elif local_mode == "DVR":
            # Blend current_val with buf_val using DVR compositing [G]
            object_buffer[idx] = (buf_val + current_val, buf_id)
    else:
        # New object segment: Merge previous object's result into global buffer
        global_mode = get_global_mode()
        if global_mode == "MIP":
            global_buffer[idx] = max(global_buffer[idx], buf_val)
        elif global_mode == "DVR":
            # Composite previous object's representative into global buffer [G]
            global_buffer[idx] = global_buffer[idx] + buf_val

        # Initialize object buffer for the new object
        object_buffer[idx] = (current_val, current_obj_id)

# Final Merge: Handle the last active segment in the object buffer
for idx in range(width * height):
    last_obj_val, last_obj_id = object_buffer[idx]
    global_mode = get_global_mode()
    if global_mode == "MIP":
        global_buffer[idx] = max(global_buffer[idx], last_obj_val)
    elif global_mode == "DVR":
        global_buffer[idx] = global_buffer[idx] + last_obj_val

return global_buffer
```

**Edge Cases and Pitfalls:**
*   **Data Attribute Restriction:** In RenderList-based implementations, the 32-bit structure limits data attributes to 16 bits (split into 12-bit and 4-bit fields) because x and y coordinates consume 16 bits [S5, unofficial].
*   **Performance:** Software-based applications suffer significant efficiency decreases due to increased computation and time consumption; a GPU-based approach is necessary for interactive frame rates [S6, unofficial].
*   **MIP of MIP:** While "MIP of MIP" allows distinguishing between objects, standard MIP generates equal transparency regardless of object thickness, which can be a limitation for certain tissues [S2, unofficial].

## Subtopics

### [Feature-based Volume Rendering](19542-feature-based-volume-rendering.md)
A hybrid approach that reduces occlusion by applying volume rendering to data segmented via an interactive, implicit feature-based approach. It sets itself apart by using a smooth Degree of Interest (DOI) function to map user-defined interest in n-dimensional attribute space to a continuous $[0,1]$ range, allowing for the compositing of multiple distinct feature objects in a two-level rendering style. Choose this when visualizing complex flow structures where user-defined interest varies across attribute space.

## Operating characteristics
*   **Time Complexity:** Depends on the number of objects and the complexity of the local rendering modes [S6, unofficial]. The additional scan to merge remaining segments adds a linear pass over the image plane [S2, unofficial].
*   **Memory Complexity:** Requires storage for the segmentation mask (object IDs) and two buffers (Object and Global) [S2, unofficial]. RenderList implementations reduce memory usage by storing only voxels of interest [S5, unofficial].
*   **Measured Performance:** For typical 256^3 medical datasets, RTVR (a 2lVR implementation) can render up to 35 frames per second on a single CPU [S3, unofficial]. Performance is comparable to or higher than texture-mapping-based methods for typical scenarios [S3, unofficial].
*   **Strengths:** Allows distinct rendering modes per object (e.g., MIP for bones, DVR for vessels), preserving depth information between objects [S2, unofficial]. Supports per-object clipping and context rendering (e.g., low opacity for clipped parts) [S3, unofficial]. Flexible for fusing data from multiple volumes [S3, unofficial].
*   **Limitations:** Requires segmentation data [S2, unofficial]. Software implementations are slow without GPU acceleration [S6, unofficial]. Data attribute resolution is limited in certain optimized data structures (16 bits) [S5, unofficial].
*   **When to use:** When different structures in a volume require different visualization techniques (e.g., surface rendering for bones, DVR for soft tissue) and it is critical to distinguish between them without losing occlusion cues [S2, unofficial][S4].
*   **When not to use:** When segmentation is unavailable or unreliable, as the method fundamentally relies on explicit object identity numbers per voxel [S6, unofficial].

## Background
Two-level volume rendering was introduced by Hagen et al. [HMBG00] as an extension of standard 3D visualization to allow object-aware volume rendering [S3, S6, unofficial]. It was further developed and implemented in the RTVR (Real-Time Volume Rendering) library, a Java-based tool for interactive rendering of rectilinear volumes [S3, S5, unofficial]. The technique has been applied in various contexts, including medical visualization (e.g., head and abdomen scans) and scientific visualization of flow data [S3, S6, unofficial]. It is often used in conjunction with Importance-Driven Volume Rendering (IDVR) to prioritize specific volume objects [S6, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S3] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
[S4] Importance-Driven Feature Enhancement in Volume Visualization, https://doi.org/10.1109/tvcg.2005.62, fetched 2026-11-05
[S5] Feature-based Volume Rendering of Simulation Data, https://old.cescg.org/CESCG-2003/MMlejnek/index.html, fetched 2026-10-27 (unofficial)
[S6] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
