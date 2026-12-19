# Mammen's Technique

Also called: A-buffer visibility sort, Carpenter's A-buffer, Per-pixel transparent fragment sorting

## Overview
Carpenter proposed the A-buffer, an image-space technique that rasterizes all objects into per-pixel linked lists of fragments, storing depth for each fragment to sort them after rasterization, thereby eliminating the need for object-space ordering [S1, S4, unofficial]. It operates on pixel fragments instead of object fragments, allowing objects to be rasterized in any order without object-space visibility sorting [S1, S4, unofficial]. Unlike its sibling [Nearly-Sorted Object-Space Visibility Ordering](3983-nearly-sorted-object-space-visibility-ordering.md), which relies on spatial coherence and incremental updates, this technique performs independent, full sorts at each pixel from scratch [S2, unofficial]. It differs from [Prioritized-Layered Projection (PLP)](9043-prioritized-layered-projection-plp.md) by not using a fixed number of layers or prioritization heuristics, but rather sorting all visible fragments [S1, S4, unofficial].

## How it works
**Inputs:** A set of geometric primitives (polygons) defining the scene [G].
**Outputs:** A final composited image where transparent fragments are correctly ordered and blended [G].

**Data Structures:**
*   **Per-Pixel Linked Lists:** For each pixel $(x, y)$ in the frame buffer, a linked list stores fragments [S1, unofficial].
*   **Fragment Structure:** Each node in the linked list contains:
    *   `depth`: The depth value ($z$) of the fragment at the pixel center.
    *   `color`: The color and opacity of the fragment.
    *   `next`: Pointer to the next fragment in the list.

**Steps:**
1.  **Rasterization:** Rasterize all objects in the scene into sets of pixel fragments [S1, S4, unofficial].
2.  **Storage:** Save these fragments in per-pixel linked lists [S1, S4, unofficial]. Each fragment stores its depth [S1, S4, unofficial].
3.  **Sorting:** After all objects have been rasterized, sort the fragments in each per-pixel linked list using the stored depth values [S1, S4, unofficial].
4.  **Compositing:** Iterate through the sorted lists for each pixel and composite the fragments to produce the final color [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Fragment:
    def __init__(self, x, y, depth, color):
        self.x = x
        self.y = y
        self.depth = depth
        self.color = color

class PixelList:
    def __init__(self):
        self.fragments = []
    def append(self, frag):
        self.fragments.append(frag)
    def sort(self):
        self.fragments.sort(key=lambda f: f.depth, reverse=True)

def rasterize_object(object, width, height):
    # Standard rasterization: returns list of Fragment objects.
    # Not given in the sources. [G]
    pass

def composite_fragments(fragments):
    # Standard alpha compositing (back-to-front)
    accumulated_color = (0.0, 0.0, 0.0, 0.0)
    for frag in fragments:
        a = frag.color[3]
        accumulated_color = (
            accumulated_color[0] * (1 - a) + frag.color[0] * a,
            accumulated_color[1] * (1 - a) + frag.color[1] * a,
            accumulated_color[2] * (1 - a) + frag.color[2] * a,
            accumulated_color[3] + a * (1 - accumulated_color[3])
        )
    return accumulated_color

def mammens_technique(scene_objects, width, height):
    # Initialize per-pixel linked lists for all pixels in the image
    frame_buffer = [PixelList() for _ in range(width * height)]

    # Step 1 & 2: Rasterize all objects and store fragments
    for obj in scene_objects:
        for frag in rasterize_object(obj, width, height):
            pixel_index = frag.y * width + frag.x
            frame_buffer[pixel_index].append(frag)

    # Step 3: Sort fragments in each per-pixel list
    for pixel_list in frame_buffer:
        pixel_list.sort()

    # Step 4: Composite
    final_image = []
    for pixel_list in frame_buffer:
        final_image.append(composite_fragments(pixel_list.fragments))

    return final_image
```

**Edge Cases and Pitfalls:**
*   **Memory Requirements:** Memory requirements are substantial because it stores all incoming fragments in a list [S1, unofficial][S3][S4, unofficial].
*   **Performance:** The sorts are repeated from scratch independently at each pixel, instead of incrementally updating a sort from the previous pixel to the left [S2, unofficial].
*   **Hardware Implementation:** Current hardware implementations require multiple passes through the polygons in the scene [S2, unofficial][S3].

## Subtopics

### [R-Buffer](2357-r-buffer.md)
The R-Buffer is a hardware architecture proposal for implementing order-independent transparency (OIT) by storing fragments in a large, unordered, recirculating buffer shared across the entire screen, rather than using fixed-size per-pixel buffers. It implements a sorting and compositing method similar to Mammen's software algorithm to handle transparent fragments in front of the front-most opaque one. Unlike previous hardware implementations that required multiple passes through the geometry, the R-Buffer scan-converts all polygons only once, storing uncomposited fragments in the recirculating buffer for subsequent depth-comparison passes. It is distinguished from its sibling [Mammen's Technique](1279-mammen-s-technique.md) by moving the sorting logic from software to dedicated hardware logic, and from [k-Buffer](1280-k-buffer.md) by using a single global FIFO buffer instead of fixed-size per-pixel arrays, thereby amortizing storage costs over the screen.

## Operating characteristics
*   **Time Complexity:** $O(N \log N)$ per pixel for sorting, where $N$ is the number of fragments per pixel [G]. Total time is $O(P \cdot N \log N)$, where $P$ is the number of pixels [G].
*   **Memory Complexity:** $O(F)$, where $F$ is the total number of fragments generated [G].
*   **Measured Performance:** Not given in the sources [S1, S4, unofficial].
*   **Strengths:** Objects can be rasterized in any order, eliminating the need for complex object-space visibility sorting [S1, S4, unofficial]. It handles visibility cycles gracefully since a visibility sort always exists for each pixel center [G].
*   **Limitations:** Substantial memory requirements [S1, unofficial][S3][S4, unofficial]. High computational cost due to per-pixel sorting from scratch [S2, unofficial]. Current hardware implementations require multiple passes through the polygons [S2, unofficial][S3].
*   **When to use:** When object-space ordering is difficult or impossible to compute, and memory is not a constraint [G].
*   **When not to use:** When memory is limited or performance is critical, especially for high-resolution images or scenes with many overlapping fragments [G].

## Background
Carpenter proposed the A-buffer, an image-space technique that operates on pixel fragments instead of object fragments [S1, S4, unofficial]. The basic idea is to rasterize all the objects into sets of pixel fragments, then save those fragments in per-pixel linked lists [S1, S4, unofficial]. Each fragment stores its depth, which can be used to sort the lists after all the objects have been rasterized [S1, S4, unofficial]. A nice property of the A-buffer is that the objects can be rasterized in any order, and thus, do not require any object-space ordering [S1, S4, unofficial]. A main shortcoming of the A-buffer is that the memory requirements are substantial [S1, S4, unofficial]. Recently, there have been proposals for implementing the A-buffer in hardware [S1, unofficial][S3][S4, unofficial]. The R-buffer [23] is a pointerless A-buffer hardware architecture that implements a method similar to a software algorithm described in [24] for sorting transparent fragments in front of the frontmost opaque fragment [S3]. Current hardware implementations of this technique require multiple passes through the polygons in the scene [S2, unofficial][S3].

## Sources
[S1] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Hardware-Assisted Visibility Sorting for Unstructured Volume Rendering, https://www.sci.utah.edu/~stevec/papers/havs.pdf, fetched 2026-10-29
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
