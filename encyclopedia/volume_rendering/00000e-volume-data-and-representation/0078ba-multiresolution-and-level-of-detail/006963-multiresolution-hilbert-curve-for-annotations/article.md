# Multiresolution Hilbert Curve for Annotations

Also called: Hilbert Curve Annotations, Hilbert Pipe Annotations, Multiresolution Hilbert curve annotations, Pipe annotations

## Overview
This method visualizes genomic annotations (e.g., gene start/end, exons) as 3D pipes following a Hilbert curve path through a volume [S1, unofficial][S2, unofficial]. It solves the problem of display clutter and interaction slowdown caused by drawing many high-resolution annotation pipes [S1, unofficial][S2, unofficial]. Unlike single-resolution approaches, it uses a multiresolution Hilbert curve hierarchy to manage detail: high-resolution curves for detailed views and low-resolution curves with larger diameters for broader context [S1, unofficial][S2, unofficial]. This allows distinct visibility of annotations that would otherwise merge in 1D or high-resolution 3D representations [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
*   Genome sequence length $L$ (e.g., 262,144 or 2,097,151 basepairs) [S1, unofficial][S2, unofficial].
*   List of annotations, each defined by start index $s_i$ and end index $e_i$ in the 1D sequence [S2, unofficial].
*   Resolution level selection criterion: Not given in the sources [G].

**Outputs:**
*   A set of 3D pipe geometries representing the annotations [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Hilbert Curve Levels:** A hierarchy of Hilbert curves at different resolutions, where each level specifies the number of segments $N_{\text{seg}}$ and the corresponding spatial resolution $N_{\text{res}}$ [S1, unofficial][S2, unofficial].
*   **Pipe Geometry:** Defined by a centerline path (sequence of 3D points from the Hilbert curve) and a radius $r$ [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Define Annotation Regions:** Identify the start and end indices $(s_i, e_i)$ for each annotation in the 1D sequence [S2, unofficial].
2.  **Map to 3D Coordinates:** Map the 1D indices to 3D coordinates using the Hilbert curve function $H$. For an index $k$, the 3D position is $P_k = H(k)$ [S2, unofficial][G].
3.  **Select Resolution:** Choose a Hilbert curve resolution level based on the desired detail and coverage, where lower resolutions use fewer segments and larger pipe diameters to indicate greater volume coverage [S1, unofficial][S2, unofficial].
4.  **Generate Pipe Centerlines:** For each annotation $i$, generate the sequence of 3D points along the Hilbert curve from $P_{s_i}$ to $P_{e_i}$ [S2, unofficial].
5.  **Draw Pipes:** Render the annotation as a cylinder (pipe) along the centerline [S2, unofficial]. The pipe radius $r$ is inversely related to the resolution: lower resolution curves use larger diameters to show they cover a greater volume [S1, unofficial][S2, unofficial][G].
6.  **Handle Overlaps:** If multiple annotations overlap or are close, draw multiple Hilbert curves with a slight offset to distinguish them [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hilbert_index_to_point(index, dim=3, resolution=256):
    """Convert a 1D Hilbert curve index to a 3D point [G]."""
    n = resolution
    x, y, z = 0, 0, 0
    # Standard iterative 3D Hilbert curve mapping [G]
    for i in range(int(n.bit_length())):
        mask = 1 << i
        rx = 1 if (index & mask) else 0
        ry = 1 if ((index >> 1) & mask) else 0
        rz = 1 if ((index >> 2) & mask) else 0
        if rz == 0:
            if rx == 1:
                x, y, z = n - 1 - x, n - 1 - y, z
            x, y = y, x
        else:
            x, y, z = z, x, y
        x += rx * (n >> 1)
        y += ry * (n >> 1)
        z += rz * (n >> 1)
    return (x, y, z)

def render_annotations(annotations, hilbert_levels, resolution_index):
    """
    Render genomic annotations as 3D pipes using a multiresolution Hilbert curve.
    
    Args:
        annotations: List of tuples (start_index, end_index)
        hilbert_levels: List of dicts with keys 'num_segments' and 'resolution'
        resolution_index: Index into hilbert_levels to select the curve resolution
        
    Returns:
        List of pipe geometry dicts
    """
    pipes = []
    level = hilbert_levels[resolution_index]
    num_segments = level['num_segments']
    resolution = level['resolution']
    
    # Calculate pipe radius based on resolution level [G]
    base_radius = 1.0
    max_segments = hilbert_levels[0]['num_segments']
    pipe_radius = base_radius * (max_segments / num_segments)
    
    # Offset directions for overlapping annotations [G]
    offsets = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.1, 0.1, 0.0)]
    
    for idx, (start_idx, end_idx) in enumerate(annotations):
        # Map 1D indices to 3D coordinates using the Hilbert curve [S2, unofficial]
        start_point = hilbert_index_to_point(start_idx, resolution=resolution)
        end_point = hilbert_index_to_point(end_idx, resolution=resolution)
        
        # Generate centerline points along the Hilbert curve segment
        centerline = []
        for k in range(start_idx, end_idx + 1):
            centerline.append(hilbert_index_to_point(k, resolution=resolution))
        
        # Create pipe geometry
        pipe = {
            'centerline': centerline,
            'radius': pipe_radius,
            'offset': offsets[idx % len(offsets)]
        }
        
        pipes.append(pipe)
        
    return pipes
```

**Parameters:**
*   **Pipe Radius:** Determined by the resolution level [G]. Low-resolution curves use larger diameters [S1, unofficial][S2, unofficial].
*   **Offset:** A slight displacement applied to overlapping curves to distinguish them [S1, unofficial][S2, unofficial][G].

**Edge Cases and Pitfalls:**
*   **Clutter:** Large annotations increase the number of pipes, causing display clutter and slowing down interaction [S1, unofficial][S2, unofficial].
*   **Indistinguishability:** In 1D or high-resolution 3D, closely spaced annotations may merge and become indistinguishable [S1, unofficial][S2, unofficial].
*   **Performance:** High-resolution pipes for many annotations can significantly impact rendering performance [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:**
    *   Reduces display clutter and interaction slowdown compared to single high-resolution approaches [S1, unofficial][S2, unofficial].
    *   Allows distinct visibility of annotations that would otherwise merge in 1D or high-resolution 3D representations [S1, unofficial][S2, unofficial].
    *   Efficient use of screen real estate by leveraging 3D space [S1, unofficial].
*   **Limitations:**
    *   High-resolution pipes for many annotations can still clutter the display and slow interaction if not managed [S2, unofficial].
    *   Requires careful selection of resolution levels to balance detail and performance [S1, unofficial][S2, unofficial].
*   **When to Use:** When visualizing large genomic sequences with many annotations where 1D representations are insufficient and single-resolution 3D representations cause clutter [S1, unofficial][S2, unofficial].
*   **When Not to Use:** Not given in the sources [G].

## Background
This method was developed for the volume visualization of multiple alignments of large genomic DNA sequences [S1, unofficial][S2, unofficial]. It addresses the challenge of displaying annotations (e.g., gene start/end, exons) alongside similarity plots in a way that is both informative and performant [S1, unofficial][S2, unofficial]. The approach leverages the space-filling properties of the Hilbert curve to map 1D genomic data to 3D space, preserving locality and allowing for multiresolution visualization [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume visualization of multiple alignment of large genomicDNA, https://digital.library.unt.edu/ark:/67531/metadc887169/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Volume visualization of multiple alignment of genomic DNA, https://digital.library.unt.edu/ark:/67531/metadc780327/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
