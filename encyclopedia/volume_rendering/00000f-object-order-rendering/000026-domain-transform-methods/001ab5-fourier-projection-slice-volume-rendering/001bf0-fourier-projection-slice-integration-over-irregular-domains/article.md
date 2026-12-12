# Fourier Projection-Slice Integration over Irregular Domains

Also called: Fourier Projection-Slice Integration, Irregular Domain Fourier Integration

## Overview
This method computes line integrals of volumetric functions over arbitrary spatial domains by decomposing the domain into disjoint intervals and summing their Fourier projection-slice integrals [S1, unofficial][S2, unofficial]. It extends the Fourier projection-slice theorem to handle non-uniform, spatially clipped paths rather than full-volume projections, enabling applications like spatially clipped volume rendering and zonal radiosity attenuation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric function $f(\mathbf{x})$ and a ray segment defined by two interior points $\mathbf{p}_1$ and $\mathbf{p}_2$ within the volume [S1, unofficial].
*   **Output:** The scalar integral $\int_{\mathbf{p}_1}^{\mathbf{p}_2} f(\mathbf{x}) \, d\mathbf{x}$ along the segment [S1, unofficial].

**Data Structures:**
*   A list of spatially disjoint intervals $\{I_k\}$ that collectively span the segment from $\mathbf{p}_1$ to $\mathbf{p}_2$ [S1, unofficial].
*   The underlying volume grid layout is not given in the sources [S1, unofficial][S2, unofficial].

**Steps:**
1.  Decompose the ray segment connecting $\mathbf{p}_1$ and $\mathbf{p}_2$ into spatially disjoint intervals $\{I_k\}$ that span the segment [S1, unofficial].
2.  Compute each interval integral $\int_{I_k} f(\mathbf{x}) \, d\mathbf{x}$ using the projection-slice theorem, assuming well-behaved functions [S1, unofficial].
3.  Sum the results of all interval integrals to obtain the total integral [S1, unofficial].

**Formulas:**
$$I_{\text{total}} = \sum_{k} \int_{I_k} f(\mathbf{x}) \, d\mathbf{x}$$
where each $\int_{I_k}$ is evaluated via the projection-slice theorem [S1, unofficial].

**Parameters:**
*   The method assumes $f(\mathbf{x})$ is well-behaved [S1, unofficial].
*   Typical grid resolution values are not given in the sources [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   The method requires well-behaved functions for the projection-slice theorem to apply accurately [S1, unofficial].
*   Accurate geometric decomposition of the ray segment into disjoint intervals is required to avoid integration errors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_irregular_domain(f, p1, p2):
    # Step 1: Decompose segment into disjoint intervals
    intervals = decompose_segment(p1, p2)
    
    total_integral = 0.0
    # Step 2 & 3: Compute and sum integrals
    for interval in intervals:
        interval_integral = compute_projection_slice_integral(f, interval)
        total_integral += interval_integral
    return total_integral

def decompose_segment(p1, p2):
    # Sources do not specify the exact clipping algorithm.
    # [G] Standard ray-box intersection computes direction d = p2 - p1,
    # finds valid parameter ranges [t_min, t_max], and returns intervals.
    return [(0.0, 1.0)]

def compute_projection_slice_integral(f, interval):
    # Sources do not specify the exact integration formula.
    # [G] Compute 3D FFT of f, extract central slice along ray direction,
    # compute 1D IFFT, and integrate over interval bounds using trapezoidal rule.
    return 0.0
```

## Subtopics

### Recursive Octant Subdivision for Integrals
An algorithm variant that uses recursive subdivision of the volume into octants to compute the integrals over irregular domains [S2, unofficial]. It computes the integral of a function over a ray segment as a sum of integrals over spatially disjoint intervals, where each interval's integral is computed using the projection-slice theorem [S2, unofficial]. This approach achieves a time complexity of $O(N^2 \log_2 N)$ [S2, unofficial]. It is chosen when efficient computation of integrals over complex, clipped domains is required, particularly in contexts like zonal radiosity or spatially clipped medical visualization [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N^2 \log_2 N)$ for the octant subdivision algorithm [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Strengths:** Efficient computation of line integrals over arbitrary, clipped paths; suitable for applications requiring repeated integration over different segments (e.g., radiosity) [S1, unofficial].
*   **Limitations:** Assumes well-behaved functions; accuracy depends on the precision of the Fourier transform and the decomposition of the domain [S1, unofficial].
*   **When to Use:** Rendering spatially clipped volumes, calculating inter-element attenuation in zonal radiosity, and approximate visibility determination [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
The technique was introduced by researchers at the Stanford Center for Integrated Systems, supported by the NSF and NASA [S1, unofficial][S2, unofficial]. The work was presented at Graphics Interface 1992 [S2, unofficial]. It was motivated by the need for fast calculation of integrals in applications such as medical visualization (spatially clipped volumes) and zonal radiosity algorithms [S1, unofficial]. The authors note that the octant subdivision algorithm is currently under investigation [S1, unofficial].

## Sources
[S1] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
