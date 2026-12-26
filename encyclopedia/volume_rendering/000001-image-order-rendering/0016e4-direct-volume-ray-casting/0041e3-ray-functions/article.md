# Ray Functions

Also called: Alpha Compositing Ray Function, Max/Avg/Distance compositing

## Overview
Ray functions are alternative methods to standard alpha compositing for determining the final color or value of a pixel along a ray [S1, unofficial]. While standard compositing accumulates optical properties to produce a result that cannot be represented as a simple scalar on the ray profile, other ray functions compute scalar values such as the maximum intensity, the average value, or the distance to a specific threshold [S2, book].

## Shared principles
The family of ray functions shares the following core mechanism:

1. **Ray Sampling**: For each pixel, a ray $r(t)$ is defined and intersected with the volume bounding box to determine the entry $t_{near}$ and exit $t_{far}$ [G]. The segment is discretized into $N$ samples at positions $t_i = t_{near} + i \cdot \Delta t$ [G].
2. **Data Retrieval**: At each sample position $\mathbf{p}_i = r(t_i)$, the scalar volume value $V(\mathbf{p}_i)$ is retrieved, typically via interpolation [G].
3. **Function Application**: A specific mathematical function $F$ is applied to the sequence of scalar values $\{V(\mathbf{p}_1), \dots, V(\mathbf{p}_N)\}$ along the ray to produce a single output value or color [S1, unofficial].
    * Scalar ray functions (e.g., maximum, average, distance) output a scalar value derived directly from the data values $V$, which can be represented on the ray profile [S2, book].
    * The alpha compositing ray function treats values along the ray as samples of opacity accumulated per unit distance, producing a color and opacity result that is not a scalar representable on the ray profile [S2, book].
4. **Transfer Function Mapping**: The resulting scalar value from a scalar ray function is often mapped to a color using a transfer function $T(V) \rightarrow \mathbf{c}$ for display [S3].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_ray_function(samples, func_type, threshold=30, delta_t=1.0):
    if func_type == 'max':
        return max(samples)
    elif func_type == 'avg':
        return sum(samples) / len(samples)
    elif func_type == 'distance':
        for i, v in enumerate(samples):
            if v >= threshold:
                return i * delta_t
        return None
    elif func_type == 'alpha_composite':
        # Requires optical properties (color, opacity) per sample
        # See [Direct volume ray casting](19-direct-volume-ray-casting.md)
        pass
```

## Subtopics

### Alpha Compositing Ray Function
A ray function that uses an alpha compositing technique, treating the volume values along the ray as samples of opacity accumulated per unit distance [S2, book]. Unlike maximum or average value functions, the result is not a scalar value or distance that can be represented on the ray profile [S2, book]. This is the standard method described in [Direct volume ray casting](19-direct-volume-ray-casting.md).

### Average Value Projection
A basic ray function that computes the average of the scalar values along the ray [S2, book]. It produces a scalar result representable on the ray profile [S2, book].

### Distance to Value
A ray function that computes the distance along the ray at which a scalar value at or above a specific threshold (e.g., 30) is first encountered [S2, book].

### Commutative Blend Direct Volume Rendering
A rendering technique for unsorted cell projection using optical models that lead to a commutative blend function, allowing compositing in arbitrary order [S3]. Models allowing arbitrary order compositing include maximum intensity projection and restrictions of the full volume density model to either the source term or the absorption term [S3]. For these models, arbitrary transfer functions can be applied via texture lookup, which only affects the generation of the texture map [S3].

### Basic Transparent Volume Blending
A simplified volume rendering technique that skips density evaluation and remarching [S4, unofficial]. It calculates how much light transmits through a point and blends the volume color proportionally to the transmission against the background color [S4, unofficial]. For each pixel/ray, the transmission factor at the intersection point is computed. The final pixel color is produced by multiplying the volume color by the transmission factor and adding the remaining transmission multiplied by the background color [S4, unofficial].

## Background
Ray functions are discussed as alternatives to standard compositing in volume rendering literature [S1, unofficial]. The distinction between compositing and scalar ray functions is described in the VTK Book [S2, book]. Commutative blending for unsorted cell projection was developed to enable hardware-based view-independent rendering [S3]. Basic transparent blending is used as a simplified baseline for volume visualization [S4, unofficial].

## Sources
[S1] PPT - Volume Rendering, Part 2 PowerPoint Presentation, free download - ID:2205448, https://slideserve.com/walter/volume-rendering-part-2-powerpoint-ppt-presentation, fetched 2026-10-24 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S4] Volume Rendering Final Project (Longer), https://www.youtube.com/watch?v=j4tECzsy0CE, fetched 2026-10-27 (unofficial)
