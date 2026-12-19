# MPIRE Raycasting on Tera MTA

Also called: MPIRE, Tera MTA Raycasting

## Overview
MPIRE is a massively parallel direct volume raycasting implementation designed for the Tera MTA architecture, leveraging a flat global memory model and hardware multithreading to hide memory latency [S1, unofficial]. It distinguishes itself from distributed-memory alternatives like the Cray T3E by eliminating the need for a pixel composition step and avoiding the overhead of message passing and local memory partitioning [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Image raster dimensions (`xsize`, `ysize`), a shaded volume data structure (`v`), and a ray structure (`R`) containing camera parameters [S1, unofficial].
*   **Output:** An image buffer (`image`) containing the final color and opacity for each pixel [S1, unofficial].

**Data Structures**
*   `image`: A linear array indexed by `index`. The size is `xsize * ysize` [S1, unofficial].
*   `R`: A structure of type `ray` passed to the sampling function [S1, unofficial].
*   `v`: The volume data structure containing the scalar field and transfer functions [S1, unofficial].

**Numbered Steps**
1.  Initialize a double loop iterating over the image raster dimensions [S1, unofficial].
2.  Calculate the linear index for the current pixel in the image buffer using the formula:
    $$index = i + j \times xsize$$
3.  Invoke the `SampleRay` function with the ray `R` and volume `v` to compute the final color and opacity [S1, unofficial].
4.  Store the result in the image buffer at the calculated index:
    $$image[index] = SampleRay(R, v)$$
5.  Attach the pragma `#pragma tera assert parallel` to both the outer and inner loops to explicitly instruct the Tera compiler to multithread the execution [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures and parameters
xsize = 400
ysize = 400
image = [None] * (xsize * ysize)
v = VolumeData()
camera_params = CameraParams()

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

def create_ray(i, j, params):
    # Standard pinhole camera ray generation
    dir_x = (i - params.cx) * params.focal_length
    dir_y = (j - params.cy) * params.focal_length
    return Ray(params.eye, normalize([dir_x, dir_y, params.focal_length]))

def SampleRay(ray, vol):
    C = [0.0, 0.0, 0.0]
    A = 0.0
    t = 0.0
    step = 0.5
    max_dist = 100.0
    while t < max_dist and A < 1.0:
        pos = [ray.origin[k] + ray.direction[k] * t for k in range(3)]
        if vol.contains(pos):
            density = vol.sample(pos)
            c_val, alpha = vol.transfer_function(density)
            # Front-to-back compositing
            C = [C[k] + (1.0 - A) * c_val[k] * alpha for k in range(3)]
            A = A + (1.0 - A) * alpha
        t += step
    return C, A

# #pragma tera assert parallel
for i in range(xsize):
    # #pragma tera assert parallel
    for j in range(ysize):
        index = i + j * xsize
        R = create_ray(i, j, camera_params)
        color, opacity = SampleRay(R, v)
        image[index] = (color, opacity)
```

**Parameters**
*   **Image Resolution:** Typically 400 x 400 pixels, resulting in 160,000 rays (threads) [S1, unofficial].
*   **Hardware Thread Capacity:** 128 threads per processor [S1, unofficial].
*   **Memory Size:** 4 gigabytes of globally addressable, physically distributed memory with no local memory [S1, unofficial].
*   **Processor-Memory Bandwidth:** 8 bytes per cycle [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Compiler Parallelization Uncertainty:** The Tera compiler may refuse to automatically parallelize the loop if it cannot verify the absence of side effects in called functions like `SampleRay`. Explicit pragmas are required to force multithreading [S1, unofficial].
*   **Thread Granularity:** Since there are 128 threads per processor, it is only efficient to use more than one processor if there are more than 128 calls to `SampleRay` (i.e., more than 128 pixels) [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity**
*   **Time Complexity:** The algorithm scales linearly with the number of pixels ($N = xsize \times ysize$) and the number of processors ($P$), assuming sufficient parallelism [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the image buffer and $O(V)$ for the volume data, where $V$ is the volume size. The flat memory model requires all data to be globally addressable [S1, unofficial].

**Measured Performance**
*   **MTA Performance:** On a $256^3$ sample data volume and 400x400 pixel image:
    *   1 processor: 3.67s
    *   2 processors: 1.89s (97% efficiency)
    *   3 processors: 1.32s (93% efficiency)
    *   4 processors: 0.97s (95% efficiency) [S1, unofficial]
*   **T3E Performance (Comparison):** On the same problem:
    *   1 processor: 16.31s
    *   2 processors: 8.56s (95% efficiency)
    *   3 processors: 6.82s (80% efficiency)
    *   4 processors: 5.45s (75% efficiency)
    *   8 processors: 3.19s (64% efficiency)
    *   16 processors: 2.08s (49% efficiency) [S1, unofficial]

**Scaling and Trade-offs**
*   **Scalability:** The MTA scales well with problem size due to fine-grained parallelism (one thread per ray) [S1, unofficial].
*   **Strengths:** The MTA outperforms the T3E by more than 4:1 on single processors due to higher memory bandwidth (8 bytes/cycle vs. 2 bytes/cycle on cache miss) and hardware multithreading that hides latency [S1, unofficial]. It avoids the pixel composition step required by distributed-memory machines [S1, unofficial].
*   **Limitations:** The MTA configuration described has only 4 gigabytes of main memory, compared to the T3E's aggregate total of more than 36 gigabytes [S1, unofficial].
*   **When to use:** Small to medium-sized problems where memory bandwidth and low-latency parallelism are critical, and the volume fits within 4GB [S1, unofficial].
*   **When not to use:** Very large renders that exceed the MTA's 4GB memory limit, or problems where the overhead of message passing on the T3E is amortized by a sufficiently large problem size [S1, unofficial].
*   **Large Render Capacity:** The T3E remains the machine of choice for truly large renders that exceed the MTA's memory capacity [S1, unofficial].

## Background
MPIRE was developed for the Tera MTA architecture, a massively parallel machine designed to handle memory-intensive problems like raycasting [S1, unofficial]. The implementation highlights the advantages of a flat global memory model over distributed-memory architectures like the Cray T3E, which require complex decomposition and message passing [S1, unofficial]. The work was presented in the context of comparing data-intensive volume visualization on the Tera MTA and Cray T3E [S1, unofficial].

## Sources
[S1] Data Intensive Volume Visualization on the Tera MTA and Cray T3E, https://www.cs.uaf.edu/~genetti/Research/Papers/HPC99/astc.html, fetched 2026-10-29 (unofficial)
