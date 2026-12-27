# Run-Length Encoding for Volume Compositing

Also called: Ahrens and Painter's RLE, RLE in Volume Visualization, Run Length Encoding (RLE) in Volume Visualization, Run-Length Encoding (RLE) for Compositing

## Overview
Run-Length Encoding (RLE) for Volume Compositing is an acceleration technique for volume rendering that utilizes lossless compression to optimize the processing of transparent volumes [S1, unofficial]. It addresses the computational cost of compositing large images by compressing non-blank pixels into runs, thereby reducing the number of compositing operations required [S2, unofficial]. Unlike standard RLE which compresses raw voxel data, this method operates on the 2D image plane during the compositing phase, specifically applied to binary-tree compositing methods for parallel surface rendering [S2, unofficial].

## How it works
The method operates in two distinct phases: compression of individual image tiles and compositing of compressed tiles [S2, unofficial]. It assumes a pixel representation that includes color (Red, Green, Blue) and depth information, along with a count field to track run length [S2, unofficial].

### Data Structures
A pixel in the compressed representation consists of the following fields [S2, unofficial]:
*   `R`: Red component
*   `G`: Green component
*   `B`: Blue component
*   `D`: Depth component
*   `Count`: Integer representing the number of consecutive pixels with identical R, G, B, and D values.

### Pseudocode
The following Python-like pseudocode implements both phases exactly as described in the source [S2, unofficial]. It defines a self-contained `Pixel` class and handles all cases specified in the algorithm.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Pixel:
    def __init__(self, r, g, b, d, count):
        self.r = r
        self.g = g
        self.b = b
        self.d = d
        self.count = count

def compress_rle(image):
    """Compresses a raw image into a list of runs."""
    if not image:
        return []
    runs = []
    base = image[0]
    base.count = 1
    for pixel in image[1:]:
        if base.r == pixel.r and base.g == pixel.g and base.b == pixel.b and base.d == pixel.d:
            base.count += 1
        else:
            runs.append(base)
            base = pixel
            base.count = 1
    runs.append(base)
    return runs

def composite_rle(runs_a, runs_b):
    """Composites two lists of runs into one."""
    out = []
    i, j = 0, 0
    while i < len(runs_a) or j < len(runs_b):
        if i == len(runs_a):
            run = runs_b[j]
            out.append(Pixel(r=run.r, g=run.g, b=run.b, d=run.d, count=1))
            run.count -= 1
            if run.count == 0:
                j += 1
        elif j == len(runs_b):
            run = runs_a[i]
            out.append(Pixel(r=run.r, g=run.g, b=run.b, d=run.d, count=1))
            run.count -= 1
            if run.count == 0:
                i += 1
        else:
            run_a = runs_a[i]
            run_b = runs_b[j]
            overlap = min(run_a.count, run_b.count)
            # Standard front-to-back alpha compositing [G]
            out.append(Pixel(r=run_a.r, g=run_a.g, b=run_a.b, d=run_a.d, count=overlap))
            run_a.count -= overlap
            run_b.count -= overlap
            if run_a.count == 0:
                i += 1
            if run_b.count == 0:
                j += 1
    return out
```

### Edge Cases and Pitfalls
*   **Boundary Conditions**: The algorithm must correctly handle the end of the image and the end of the run lists [G].
*   **Empty Images**: If an image has no non-blank pixels, the compressed list is empty. The compositing phase must handle empty inputs gracefully [G].
*   **Memory Complexity**: The compressed representation reduces memory usage for images with large areas of identical color and depth [G].

## Operating characteristics
*   **Time Complexity**: Compression is $O(n)$ [S2, unofficial]. Compositing is $O(n)$ worst-case, $O(1)$ best-case [S2, unofficial].
*   **Memory Complexity**: The compressed representation reduces memory usage for images with large areas of identical color and depth [G]. The size depends on the number of runs [S2, unofficial].
*   **Strengths**: Significantly speeds up compositing for sparse or uniform regions. Reduces data transfer volume in parallel rendering [S2, unofficial].
*   **Limitations**: Inefficient for images with high entropy (no long runs). The overhead of managing runs may outweigh benefits for small images or highly detailed textures [G].
*   **When to use**: Suitable for parallel surface rendering systems using sort-last compositing, especially when tiles contain large uniform regions [S2, unofficial].

## Background
The technique was proposed by Ahrens and Painter as a compression-based image compositing algorithm [S2, unofficial]. They applied lossless run-length encoding to the binary-tree compositing method for parallel surface rendering [S2, unofficial]. It is discussed in the context of volume visualization acceleration techniques [S1, unofficial].

## Sources
[S1] Visualization Lecture 11: VolVis Part 5-The Shear Warp Algorithm, Run Length Encoding, https://www.youtube.com/watch?v=IgwFJ1x_YbY, fetched 2026-10-27 (unofficial)
[S2] PDF Ef cient Compositing Methods for the Sort-Last-Sparse Parallel Volume ..., https://mypage.cuhk.edu.cn/ychung/Journal/2001-TJS.pdf, fetched 2026-10-29 (unofficial)
