# Hardware Assisted Visibility Sorting (HAVS)


## Overview
Hardware Assisted Visibility Sorting (HAVS) is a hybrid volume rendering algorithm for unstructured grids that combines object-space sorting on the CPU with image-space fragment sorting on the GPU using a k-buffer [S3, unofficial][S8]. It solves the problem of rendering large, non-convex unstructured meshes where explicit fragment ordering is required, unlike regular grids which can rely on generation order [S8]. HAVS is distinguished from its siblings by its reliance on a fixed-depth sorting network (k-buffer) to handle visibility, which provides a robust compromise between implementation complexity, image quality, and performance [S4, S5, unofficial]. However, if fragments are highly out of order, the k-buffer may miss the true nearest fragments, yielding remarkable rendering artifacts [S1, S2].

## How it works
HAVS operates in two phases: object-space partial sorting on the CPU and image-space exact sorting/compositing on the GPU [S3, unofficial][S8].

### Inputs and Outputs
*   **Input:** Unstructured mesh (e.g., tetrahedral cells), scalar field data, transfer function, camera parameters.
*   **Output:** Rendered image (color and opacity) in the framebuffer.

### Data Structures
*   **k-buffer:** A buffer of fixed size $k$ stored per pixel. It holds $k$ fragments, each containing a scalar value $v$ and a distance $d$ (fragment to eye) [S2].
*   **Pre-integrated Table:** A 3D texture (typically $128^3$ 8-bit RGBA) mapping front scalar, back scalar, and distance to color and opacity [S3, unofficial][S8].
*   **Framebuffer:** A floating-point 2D texture storing accumulated color and opacity [S3, unofficial][S8].
*   **Vertex Data:** Vertices are marked as internal or boundary to handle mesh boundaries correctly [S3, S4, unofficial].

### Steps
1.  **Object-Space Phase (CPU):** Sort the faces of the tetrahedral cells based on face centroids using LSD radix sort and counting sort [S2][S3, unofficial]. Mark vertices as internal or boundary to handle mesh boundaries [S3, S4, unofficial].
2.  **Image-Space Phase (GPU):** Rasterize the sorted faces on the GPU [S3, S4, unofficial]. The fragment stream is incrementally sorted using a fixed-depth sorting network (the k-buffer) [S3, unofficial][S8].
3.  **Visibility Sorting & Compositing:** For each pixel, combine the incoming fragment with the $k$ fragments in the k-buffer. Find the nearest and second nearest fragments by distance. Use their scalar values and distance difference to lookup color and opacity from the 3D pre-integrated table. Composite the result front-to-back into the framebuffer [S2][S3, unofficial].
4.  **Buffer Update:** Discard the nearest fragment. Write the remaining $k$ fragments back to the k-buffer [S2][S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def havs_fragment_shader(current_fragment, k_buffer, pre_integrated_table, framebuffer):
    """
    Implements the fixed-depth sorting network and compositing for HAVS.
    current_fragment: (scalar, distance_to_eye)
    k_buffer: list of k tuples (scalar, distance_to_eye)
    pre_integrated_table: 3D texture lookup function
    framebuffer: 2D texture read/write object
    Returns: updated k_buffer (size k)
    """
    # Combine current fragment with k-buffer entries (k+1 candidates)
    candidates = [current_fragment] + k_buffer
    
    # Initialize min and second_min with first two candidates
    if candidates[0].distance < candidates[1].distance:
        min_frag, second_min_frag = candidates[0], candidates[1]
    else:
        min_frag, second_min_frag = candidates[1], candidates[0]
        
    # Fixed-depth network: iterate through remaining candidates to find min and second min
    for i in range(2, len(candidates)):
        frag = candidates[i]
        if frag.distance < min_frag.distance:
            second_min_frag = min_frag
            min_frag = frag
        elif frag.distance < second_min_frag.distance:
            second_min_frag = frag
            
    # 3D texture lookup for pre-integrated transfer function
    front_scalar = min_frag.scalar
    back_scalar = second_min_frag.scalar
    segment_length = second_min_frag.distance - min_frag.distance
    
    color, opacity = pre_integrated_table.lookup(front_scalar, back_scalar, segment_length)
    
    # Nullify if scalar value is invalid (< 0)
    if front_scalar < 0:
        color, opacity = 0.0, 0.0
        
    # Read framebuffer color and opacity
    fb_color, fb_opacity = framebuffer.read()
    
    # Early termination check
    if fb_opacity >= 0.99:
        return k_buffer
        
    # Front-to-back compositing
    alpha_term = 1.0 - fb_opacity
    new_color = color * alpha_term + fb_color
    new_opacity = opacity * alpha_term + fb_opacity
    framebuffer.write(new_color, new_opacity)
    
    # Update k-buffer: remove nearest fragment, keep remaining k
    remaining = [f for f in candidates if f is not min_frag]
    return remaining[:len(k_buffer)]
```

### Parameters and Formulas
*   **k-buffer size ($k$):** The number of fragments stored per pixel. Small values (e.g., 2 or 6) are used for efficiency [S3, unofficial][S8].
*   **Integer Conversion for Sorting:** To sort floating-point coordinates using integer-based radix/counting sorts, the formula is:
    $$f_{int} = f \times (-(f \gg 31) \mid 0x80000000)$$
    where $f$ is the floating-point coordinate, $\gg$ is bitwise right shift, and $\mid$ is bitwise OR [S2].
*   **Comparison Cost (Unsorted k-buffer):** For a screen of $m \times n$ pixels, with $s_j$ fragments at pixel $j$, and buffer size $k$, the total comparisons $N_1$ are:
    $$N_1 = \sum_{j=1}^{m \times n} \left( \sum_{l=2}^k (2l-3) + (k + k - 1) \times (s_j - k) \right)$$
    The average comparisons per pixel $e_1$ is:
    $$e_1 = \frac{N_1}{m \times n}$$
    [S2]

### Edge Cases and Pitfalls
*   **Sorting Errors:** If fragments are highly out of order, the k-buffer may miss the true nearest fragments, leading to incorrect compositing and visible artifacts [S1, S2].
*   **Hardware Support:** Requires advanced read/write framebuffer access (e.g., ATI/NVIDIA extensions), which was historically considered unstable but functional [S4, S5, unofficial].
*   **Perspective Interpolation:** Texture coordinates for framebuffer lookup must be computed from window position in the fragment shader to avoid perspective interpolation errors [S3, unofficial].
*   **Invalid Scalars:** Fragments with scalar values $< 0$ should nullify the transfer function lookup result [S3, unofficial].

## Subtopics

### [HAVS with Dynamic LOD](4110-havs-with-dynamic-lod.md)
An algorithm for dynamic Level of Detail (LOD) that builds on [Hardware Assisted Visibility Sorting (HAVS)](2918-hardware-assisted-visibility-sorting-havs.md), separating boundary and internal faces, sorting internal faces by importance, and dynamically adjusting the number of faces drawn based on frame rate. Unlike [Optimized HAVS (Sorted k-buffer)](4735-optimized-havs-sorted-k-buffer.md), which focuses on sorting optimization, this method focuses on adaptive primitive reduction to balance interactivity and visual fidelity.

### [Optimized HAVS (Sorted k-buffer)](4735-optimized-havs-sorted-k-buffer.md)
Optimized HAVS (Sorted k-buffer) is an optimization of the Hardware Assisted Visibility Sorting (HAVS) algorithm that maintains the k-buffer in ascending order of fragment distance to reduce the computational cost of fragment-level visibility sorting. While standard HAVS requires $2k-1$ comparisons to identify the two nearest fragments for compositing, this method reduces that requirement to $k$ comparisons per fragment after the buffer is full. It is primarily used for simulating accurate radiographs involving attenuation and attenuation-emission cases, leveraging modern graphics hardware capabilities.

### [Radiography of Emissive Objects via HAVS](10257-radiography-of-emissive-objects-via-havs.md)
This method extends Hardware Assisted Visibility Sorting (HAVS) to perform radiography of emissive objects by solving the full radiative transport equation for multiple energy groups. It differs from standard HAVS by computing the transport equation directly in the fragment shader rather than using a pre-computed lookup table, which avoids errors caused by the large dynamic range of extinction coefficients and source terms. It builds on [Hardware Assisted Visibility Sorting (HAVS)](2918-hardware-assisted-visibility-sorting-havs.md) by adding per-energy-group opacity and source term handling.

## Operating characteristics
*   **Time Complexity:** Object-space sorting is $O(n+k)$ using radix/counting sort, where $n$ is the number of primitives and $k$ is the buffer size [S2]. Image-space sorting uses a fixed-depth sorting network with constant complexity per fragment relative to $k$ [S3, unofficial].
*   **Memory Complexity:** Memory overhead is low because the algorithm requires no topological information [S3, unofficial][S8]. Memory usage is dominated by the per-pixel k-buffer and the $128^3$ pre-integrated table [S3, unofficial][S8].
*   **Performance:** On an ATI Radeon 9800 with a $512^2$ viewport and $k=2$, HAVS achieved 9.71 FPS (2331K tets/sec) for the F117 dataset (240,122 cells) [S3, unofficial]. With $k=6$, performance dropped to 4.42 FPS (1062K tets/sec) for the same dataset [S3, unofficial]. Total rendering time (CPU+GPU) for F117 was 148ms [S3, unofficial].
*   **Strengths:** The algorithm handles arbitrary non-convex meshes with low memory overhead and requires no preprocessing [S3, unofficial][S8]. It is simpler and more robust than PT/VO or ray casting methods [S4, S5, unofficial]. It supports dynamic LOD and interactive transfer function changes [S3, unofficial].
*   **Limitations:** The method relies on advanced read/write framebuffer access, may produce artifacts from sorting errors, and performance is sensitive to $k$-buffer size [S1, S2][S4, unofficial].

## Background
Developed by Callahan et al. [S3, S4, unofficial], HAVS addresses limitations of previous unstructured volume rendering techniques that required complex preprocessing or suffered from poor GPU performance [S4, S5, unofficial]. It shifts fragment sorting to the GPU while using the CPU for approximate object-space sorting [S3, unofficial][S8]. It is considered one of the most important unstructured grid volume rendering algorithm frameworks based on GPU [S2].

## Sources
[S1] Sorting-free pre-integrated projected tetrahedra, https://doi.org/10.1145/1838544.1838546, fetched 2026-11-01
[S2] Optimization and Implementation of Unstructured Grid Volume Rendering Algorithm, https://doi.org/10.2991/iccasm.2012.373, fetched 2026-10-26
[S3] THE K-BUFFER AND ITS APPLICATIONS TO VOLUME RENDERING, https://ctsilva.github.io/thesis/steve-callahan-ms-thesis.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S5] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S6] PDF Parallel Unstructured Volume Rendering in ParaView, https://www.kennethmoreland.com/documents/ParallelVolRen.pdf, fetched 2026-10-27
[S7] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)
[S8] PDF Hardware-Assisted Visibility Sorting for Unstructured Volume Rendering, https://www.sci.utah.edu/~stevec/papers/havs.pdf, fetched 2026-10-29
