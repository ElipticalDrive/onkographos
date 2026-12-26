# k-buffer

Also called: Bounded A-Buffer, fixed depth A-buffer, modified A-buffer of fixed depth

## Overview
The k-buffer is a per-pixel, fixed-size fragment buffer maintained in GPU memory that extends the traditional A-buffer by limiting storage to a constant $K$ fragments, enabling Order-Independent Transparency (OIT) without requiring pre-sorted geometry [S1, book][S5]. Unlike the unbounded A-buffer, which requires potentially unlimited memory per pixel, the k-buffer discards the farthest (for front-to-back) or closest (for back-to-front) fragment upon insertion to manage memory, making it suitable for real-time rendering on hardware with limited fragment buffer resources [S3, S6, unofficial]. It is distinct from depth peeling, which requires multiple geometric passes, as the k-buffer achieves visibility sorting in a single pass [S1, book].

## How it works
The k-buffer operates as a fragment stream sorter that maintains the $k$ closest fragments to the viewpoint for each pixel [S5]. It is typically used in conjunction with a CPU-side partial sorting phase to ensure the input fragment stream is $k$-nearly sorted, guaranteeing correct compositing results [S2, S3, unofficial].

### Inputs and Outputs
*   **Input:** A stream of rasterized fragments, each containing a view-space distance $d$, a scalar data value $v$ (e.g., density), and color/opacity attributes [S5]. The fragments are assumed to be $k$-nearly sorted, meaning each fragment is within $k$ positions of its correct position in the fully sorted sequence [S3, unofficial][S5].
*   **Output:** An accumulated color and opacity value written to the framebuffer, and the remaining $k$ fragments written back to the k-buffer for subsequent processing [S5].

### Data Structures
For each pixel, the k-buffer stores a constant $k$ entries [S3, unofficial]. In the standard hardware implementation (e.g., $k=3$), the structure consists of:
*   **Framebuffer:** Stores the accumulated color $c_{acc}$ and opacity $\alpha_{acc}$ of fragments that have already been composited and discarded from the buffer [S5].
*   **k-Buffer Entries:** Stored in separate floating-point RGBA buffers (e.g., using `ATI_draw_buffers` or multiple render targets) [S5]. Each entry $f_i$ contains:
    *   $d_i$: The distance of the fragment from the viewpoint (view-space depth) [S3, unofficial][S5].
    *   $v_i$: A scalar data value associated with the fragment (e.g., integrated density) [S5].
    *   Note: In some implementations, boundary tags are stored as the signs of $v_i$ and $d_i$ [S5].

### Parameters
*   **$k$:** The maximum number of fragments stored per pixel. Common values are $k=1$ (classic Z-buffer) or $k=3$ (Z3 buffer) [S7, unofficial]. The example implementation uses $k=3$, allowing the sorting of up to 7 fragments in a single pass (6 from buffer + 1 incoming) [S5].
*   **Threshold:** An opacity threshold for early ray termination. If the accumulated opacity exceeds this value, processing for the pixel stops [S5].

### Algorithm Steps
The algorithm processes each incoming fragment $f_{new}$ with distance $d_{new}$ and scalar $v_{new}$ [S5]. It assumes front-to-back compositing (sorting by increasing distance) [S4, unofficial].

1.  **Read Accumulated Color:** Read the current accumulated color $c_1$ and opacity from the framebuffer [S5].
2.  **Early Termination:** If $c_1$ is opaque (opacity above threshold), return immediately and discard $f_{new}$ [S5].
3.  **Read Buffer:** Read the current $k$ fragments $(f_1, f_2, \dots, f_k)$ from the k-buffer [S5]. Each $f_i$ has distance $d_i$ and scalar $v_i$ [S5].
4.  **Identify Closest Fragment ($n_1$):** Compare $f_{new}$ with all stored fragments to find the single closest fragment to the eye [S5].
5.  **Identify Remaining Fragments ($r$):** Let $(r_1, r_2, \dots, r_k)$ be the set of fragments excluding $n_1$ from the combined set $\{f_{new}, f_1, \dots, f_k\}$ [S5].
6.  **Identify Second Closest Fragment ($n_2$):** From the set $\{r_1, \dots, r_k\}$, find the fragment closest to the eye [S5].
7.  **Retrieve Depths and Scalars:**
    *   Let $d_1$ be the depth of $n_1$ and $v_1$ be its scalar [S5].
    *   Let $d_2$ be the depth of $n_2$ and $v_2$ be its scalar [S5].
    *   Compute the distance between them: $d = d_2 - d_1$ [S5].
8.  **Lookup:** Use the scalar values $v_1, v_2$ and the distance $d$ to look up the color $c_2$ and opacity $\alpha_2$ of the ray segment defined by $n_1$ and $n_2$ from a 3D preintegrated texture table [S5].
9.  **Composite:** Composite $c_2$ and $\alpha_2$ with the framebuffer color $c_1$ to produce the new accumulated color [S5].
10. **Update Buffer:** Discard $n_1$ (the closest fragment, as it has been composited) [S5]. Write the remaining fragments $(r_1, \dots, r_k)$ back into the k-buffer [S5]. The buffer is kept unsorted to simplify hardware logic; the next pass will re-evaluate the closest fragments [S5].

### Pseudocode
The following pseudocode implements the GPU fragment sorter for $k=3$ [S5]. Helper functions are defined as standard operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions (standard operations)
def read_framebuffer_color(): ...
def is_opaque(c): return c.opacity > THRESHOLD
def read_k_buffer_entry(i): ...
def lookup_preintegrated_table(v1, v2, d): ...
def composite(c1, c2): ...
def write_framebuffer_color(c): ...
def write_k_buffer_entry(i, f): ...

def k_buffer_process(f_new):
    # f_new is a fragment with attributes .d (distance) and .v (scalar)
    
    # Stage 1: Read accumulated color from framebuffer
    c1 = read_framebuffer_color()
    
    # Early ray termination
    if is_opaque(c1):
        return

    # Stage 2: Fetch current k-buffer entries (k=3)
    f1 = read_k_buffer_entry(0)
    f2 = read_k_buffer_entry(1)
    f3 = read_k_buffer_entry(2)
    
    # Combine incoming fragment with buffer entries
    candidates = [f_new, f1, f2, f3]
    
    # Find the closest fragment (n1) to the eye (minimum distance)
    n1 = min(candidates, key=lambda f: f.d)
    
    # Identify the remaining fragments (excluding n1)
    remaining = [f for f in candidates if f is not n1]
    
    # Find the second closest fragment (n2) among the remaining
    n2 = min(remaining, key=lambda f: f.d)
    
    # Retrieve depths and scalars
    d1 = n1.d
    v1 = n1.v
    d2 = n2.d
    v2 = n2.v
    
    # Compute distance between the two closest fragments
    d = d2 - d1
    
    # Lookup color and opacity from preintegrated table
    c2 = lookup_preintegrated_table(v1, v2, d)
    
    # Composite c2 into the framebuffer
    new_c1 = composite(c1, c2)
    write_framebuffer_color(new_c1)
    
    # Update k-buffer: Discard n1, write remaining fragments back
    write_k_buffer_entry(0, remaining[0])
    write_k_buffer_entry(1, remaining[1])
    write_k_buffer_entry(2, remaining[2])
```

### Edge Cases and Pitfalls
*   **k-Nearly Sorted Requirement:** The k-buffer outputs fragments in the correct order only if the input sequence is $k$-nearly sorted. If the incoming sequence is highly out of order, the output will be incorrect, leading to visible artifacts [S5]. A CPU-side sort (e.g., by face centroid) is required to satisfy this condition [S2, S3, unofficial].
*   **Read-Write Race Condition:** Simultaneously reading and writing a buffer in the same rendering pass is undefined due to lack of memory synchronization between primitives. A mitigation strategy is to draw triangles in an order that maximizes the distance between fragments of overlapping primitives in the pipeline (e.g., equidistant layers) [S5].
*   **Screen-Space Interpolation:** Computing texture coordinates by projecting vertices to screen space yields incorrect results due to perspective-correct texture coordinate interpolation in the rasterization stage. The solution is to compute texture coordinates from the fragment window position or use projective texture mapping [S5].
*   **Boundary Handling:** Vertices on the boundary must be tagged. Ray segments with both vertices on the boundary are assigned zero color and opacity. Tags can be stored as the signs of the scalar data value $v$ and view distance $d$. However, full boundary logic may exceed current hardware instruction limits, leading to holes in the data [S5].
*   **Memory Limit:** The technique can store only $K$ fragments per pixel, limiting its ability to handle high transparency complexity. This is addressed by extensions like Adaptive Transparency [S1, book].

## Operating characteristics
*   **Time Complexity:** $O(n)$ for sorting a $k$-nearly sorted sequence of $n$ fragments [S3, S6, unofficial].
*   **Memory Complexity:** Fixed memory usage of $O(K)$ per pixel, where $K$ is the buffer size. This is significantly less than the unbounded A-buffer [S6, unofficial].
*   **Performance:** Requires only one geometric pass, making it more efficient than depth peeling, which requires multiple passes [S1, book]. The hardware implementation is simple enough for existing graphics architectures [S3, unofficial].
*   **Strengths:** Low memory overhead, automatic preprocessing, efficient GPU implementation [S5].
*   **Limitations:** Limited to $K$ fragments per pixel; incorrect results if input is not $k$-nearly sorted; potential artifacts from read-write races and boundary handling [S5].

## Background
The k-buffer was introduced by Callahan et al. in 2005 as a fixed-depth A-buffer for sorting fragments in image space, shifting the sorting burden to the GPU [S2, unofficial][S5]. It is a contribution to the Hardware Assisted Visibility Sorting (HAVS) algorithm for unstructured volume rendering [S2, S3, unofficial]. The concept generalizes the Z-buffer (where $k=1$) and the Z3 buffer (where $k=3$) [S7, unofficial]. It has been implemented on GPUs using the `ATI_draw_buffers` OpenGL extension and later using stencil routing algorithms or atomic operations in OpenGL 4.0 [S1, book].

## Sources
[S1] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
[S2] THE K-BUFFER AND ITS APPLICATIONS TO VOLUME RENDERING, https://ctsilva.github.io/thesis/steve-callahan-ms-thesis.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S5] PDF Hardware-Assisted Visibility Sorting for Unstructured Volume Rendering, https://www.sci.utah.edu/~stevec/papers/havs.pdf, fetched 2026-10-29
[S6] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S7] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
