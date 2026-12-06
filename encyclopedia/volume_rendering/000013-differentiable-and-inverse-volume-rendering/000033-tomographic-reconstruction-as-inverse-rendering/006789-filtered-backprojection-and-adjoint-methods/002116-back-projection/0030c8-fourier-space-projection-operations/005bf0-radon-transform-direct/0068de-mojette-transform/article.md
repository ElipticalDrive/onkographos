# Mojette Transform

Also called: Discrete Radon Transform, Exact Discrete Radon Transform, Mojette Projection, Mojette Transformation

## Overview
The Mojette transform is an exact discrete version of the Radon transform that allows the projection of discrete data onto a discrete hyperplane [S1, unofficial]. Unlike the continuous Radon transform, which requires interpolation for arbitrary angles, the Mojette transform restricts projection directions to discrete angles defined by integer vectors, ensuring that line integrals pass exactly through pixel centers [S1, unofficial]. This induces regular sampling on the projections and eliminates interpolation errors for a finite number of angles [S1, unofficial]. It builds on [Radon Transform (Direct)](17030-radon-transform-direct.md) by replacing the continuous integral with a discrete sum constrained by integer geometry [G].

## How it works
**Inputs and Outputs:**
- Input: A discrete 2D image $f(k, l)$ defined on a Cartesian grid, where $k, l$ are integer coordinates [S1, unofficial].
- Output: A projection bin value $proj(t, \theta)$ for a specific discrete angle defined by integers $(p, q)$ [S1, unofficial].

**Data Structures:**
- Image $f$: A 2D array indexed by integer coordinates $(k, l)$ [S1, unofficial].
- Projection direction: Defined by two integers $(p, q)$, where $p$ is the displacement in pixels along the x-axis ($\vec{x}$) and $q$ is the displacement in pixels along the y-axis ($\vec{y}$) [S1, unofficial].
- Projection coordinate $t$: The position along the projection axis, orthogonal to the direction $(p, q)$ [G].

**Mathematical Formulation:**
The continuous object $f(x, y)$ is modeled using Dirac pixels [S1, unofficial]:
$$ f(x, y) = \sum_{k=-\infty}^{+\infty} \sum_{l=-\infty}^{+\infty} f(k, l) \delta(x - \Delta_p k) \delta(y - \Delta_p l) $$
where $\delta(x) = 1$ if $x = 0$ and $0$ otherwise, and $\Delta_p$ is the pixel size [S1, unofficial].

The Radon transform at angle $\theta$ is:
$$ proj(t, \theta) = \int_{-\infty}^{+\infty} \int_{-\infty}^{+\infty} f(x, y) \delta(t + x \sin \theta - y \cos \theta) dx dy $$
Substituting the Dirac model yields:
$$ proj_\delta(t, \theta) = \sum_{k=-\infty}^{+\infty} \sum_{l=-\infty}^{+\infty} f(k, l) \delta(t + \Delta_p k \sin \theta - \Delta_p l \cos \theta) $$
For the projection to be non-zero, the argument of the delta function must be zero:
$$ t + \Delta_p k \sin \theta - \Delta_p l \cos \theta = 0 $$
Regular sampling is achieved only when $\tan \theta = q/p$ for integers $p, q$ [S1, unofficial]. In this case:
$$ \cos \theta = \frac{p}{\sqrt{p^2 + q^2}}, \quad \sin \theta = \frac{q}{\sqrt{p^2 + q^2}} $$
The condition for a pixel $(k, l)$ to contribute to bin $t$ becomes:
$$ t = \Delta_p (l \cos \theta - k \sin \theta) = \frac{\Delta_p}{\sqrt{p^2 + q^2}} (l p - k q) $$
Let $u = l p - k q$. The projection bin index $t$ is proportional to $u$ [S1, unofficial]. The value of the projection bin corresponding to $u$ is the sum of all $f(k, l)$ such that $l p - k q = u$ [S1, unofficial].

**Algorithm Steps:**
1. Define the discrete projection direction by integers $(p, q)$ [S1, unofficial].
2. Initialize a projection array with zeros [G].
3. Determine the valid range of indices for the projection array based on image bounds and $(p, q)$ [G].
4. Iterate over all pixels $(k, l)$ in the input image [G].
5. Calculate the projection coordinate value $u = l \cdot p - k \cdot q$ [S1, unofficial].
6. Map $u$ to the appropriate bin index in the projection array [G].
7. Add $f(k, l)$ to the value at that bin index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mojette_transform(image, p, q):
    """
    Computes the Mojette projection for direction (p, q).
    Args:
        image: 2D array where image[l][k] accesses the pixel at integer coordinates (k, l).
        p: Displacement in pixels along the x-axis.
        q: Displacement in pixels along the y-axis.
    Returns:
        projection: Array of summed values indexed by u.
    """
    height = image.shape[0]  # Number of l values (y)
    width = image.shape[1]   # Number of k values (x)
    
    # Calculate range of u = l*p - k*q
    min_l, max_l = 0, height - 1
    min_k, max_k = 0, width - 1
    
    min_lp = min_l * p if p >= 0 else max_l * p
    max_lp = max_l * p if p >= 0 else min_l * p
    min_kq = min_k * q if q >= 0 else max_k * q
    max_kq = max_k * q if q >= 0 else min_k * q
    
    min_u = min_lp - max_kq
    max_u = max_lp - min_kq
    
    size = max_u - min_u + 1
    projection = [0.0] * size
    offset = -min_u
    
    for l in range(height):
        for k in range(width):
            u = l * p - k * q
            idx = u + offset
            projection[idx] += image[l][k]
            
    return projection
```

**Parameters:**
- $(p, q)$: Integer vector defining the projection direction. Typical values are coprime integers to avoid redundant sampling [G].
- $\Delta_p$: Pixel size. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Degenerate Directions:** If $p=0$ and $q=0$, the direction is undefined [G].
- **Boundary Conditions:** The projection array size depends on the image bounds and $(p, q)$ [G]. Pixels near the boundary contribute to bins that might be outside the central range if not handled correctly [G].
- **Precision:** Since the transform is exact and discrete, floating-point precision issues are minimal compared to interpolated Radon transforms, provided integer arithmetic is used for $u$ [G].

## Subtopics

### Matus and Flusser Discrete Radon Transform
Defined on a $p \times p$ table where $p$ is a prime number [S1, unofficial]. The continuous Radon transform integral is replaced by a discrete sum on lines $k = ml + t \mod p$ for all intersection points $0 \le t \le p$, for a line slope $m$ such that $0 \le m \le p$ [S1, unofficial]. The image space is considered toroidal, meaning projection lines "wrap around" the image [S1, unofficial]. For an image $f(k, l)$, the transform is:
$$ R(t, m) = \begin{cases} \sum_{i=0}^{p-1} f(i, t) & \text{if } m=0 \\ \sum_{j=0}^{p-1} f((mj + t)\mod p, j) & \text{if } 0 < m \le p \end{cases} $$
This variant is chosen when a finite, cyclic geometry is required, such as in certain algebraic reconstruction techniques or discrete geometry applications [S1, unofficial]. It differs from the standard Mojette transform by enforcing toroidal topology and prime-sized dimensions [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Linear with image size. The number of bins scales with the image dimensions and the slope $(p, q)$ [S1, unofficial].
- **Strengths:** Exact reconstruction for a finite set of angles; no interpolation errors [S1, unofficial].
- **Limitations:** Limited to discrete angles defined by integer vectors $(p, q)$; cannot represent arbitrary continuous angles without approximation [S1, unofficial].
- **When to use:** Applications in discrete geometry, network coding, and medical image protection where exact discrete projections are required [S1, unofficial].
- **When not:** When arbitrary angle coverage is needed without discrete constraints [G].

## Background
The Mojette transform was developed in 1995 by Jean-Pierre Guédon in the IVC (Image and Video Communication) team at the IRCCyN laboratory [S1, unofficial]. It was introduced as an exact discrete version of the Radon transform to facilitate tomographic reconstruction and other applications requiring discrete projections [S1, unofficial]. Applications include discrete geometry, networks, and medical image protection [S1, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
