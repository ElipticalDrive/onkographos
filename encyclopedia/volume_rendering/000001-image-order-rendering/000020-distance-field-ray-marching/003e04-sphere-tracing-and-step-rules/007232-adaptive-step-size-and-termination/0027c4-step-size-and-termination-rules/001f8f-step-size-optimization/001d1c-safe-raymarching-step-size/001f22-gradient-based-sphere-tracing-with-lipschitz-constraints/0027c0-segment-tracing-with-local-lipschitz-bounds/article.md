# Segment Tracing with Local Lipschitz Bounds

Also called: Local Lipschitz Segment Tracing, Segment Tracing Using Local Lipschitz Bounds

## Overview
Segment Tracing is a ray marching algorithm that computes a local Lipschitz bound $\lambda(e)$ for each ray segment $e$ to determine safe, larger stepping distances, significantly reducing the number of field function queries compared to global bound methods like Sphere Tracing [S1]. It solves the problem of inefficient stepping near grazing surfaces and complex implicit structures by adapting the step size to the local geometry's smoothness, allowing for convergence in fewer steps while maintaining safety via an overstepping check [S2, unofficial][S3, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, scalar field defined by a Blob Tree (or implicit surface model), scene bounding box $[t_{min}, t_{max}]$ [S3, unofficial].
**Outputs:** Intersection point (or null), accumulated opacity and color [S3, unofficial].

**Data Structures:**
*   `Segment`: Defined by endpoints $\mathbf{a}$ and $\mathbf{b}$ [S3, unofficial].
*   `BlobTreeNode`: Base class for the implicit field hierarchy.
    *   Fields: `Box box` (bounding box), `double k` (global Lipschitz constant).
    *   Methods: `Intensity(p)`, `Gradient(p)`, `K()`, `K(Segment s)` [S3, unofficial].
*   `BlobTreeBlend`: Inherits `BlobTreeNode`.
    *   Fields: `BlobTreeNode* e[2]` (left and right children).
    *   Methods: `Intensity` returns sum of children's intensity; `Gradient` returns sum of children's gradient; `K` returns sum of children's $K$ [S3, unofficial].
*   `BlobTreePoint`: Inherits `BlobTreeNode`.
    *   Fields: `Vector c` (center), `double r` (radius), `double e` (energy/intensity).
    *   Methods: `Intensity`, `K(Segment s)` [S3, unofficial].
*   `Box`:
    *   Fields: `Vector a` (min corner), `Vector b` (max corner).
    *   Methods: `Inside(p)`, `Intersect(Ray)`, `Intersect(Box)` [S3, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set current position $t$ to near bounding box intersection $t_{min}$, step count $s$ to $0$, initial step size $t_s$ to full bounding box depth $t_{max} - t_{min}$, previous step size $t_e$ to $0.0$, and overstep factor $c_e$ to $e_{over} - 1.0$ [S3, unofficial].
2.  **Marching Loop:** While $t < t_{max}$ and accumulated opacity $\alpha < 1.0$:
    *   Increment step count $s$.
    *   Evaluate intensity $i = \text{Tree}.\text{Intensity}(\mathbf{o} + t\mathbf{d})$ [S3, unofficial].
    *   If $i > 0.0$, return true (intersection found) [S3, unofficial].
    *   Compute local Lipschitz constant $K$ for the segment from $t$ to $t + t_s$ [S3, unofficial].
    *   Calculate safe stepping distance $t_k = |i| / K$ [S3, unofficial].
    *   Clamp $t_k$ to be at most $t_s$: $t_k = \min(t_k, t_s)$ [S3, unofficial].
    *   Update maximum allowed step size $t_s$ to this new safe distance $t_k$ [S3, unofficial].
    *   Perform overstepping safety check: if $t_k < c_e \cdot t_e$, the previous step was too large relative to the local Lipschitz bound [S3, unofficial]. Backtrack by subtracting $c_e \cdot t_e$ from $t$, and reset $t_e$ to $0.0$ [S3, unofficial].
    *   If safety check passes, update previous step size $t_e$ to $\max(t_k \cdot e_{over}, \epsilon)$ and advance ray position $t$ by adding $t_e$ [S3, unofficial].
    *   After advancing, attempt to increase maximum allowed step size for future iterations by multiplying current safe distance $t_k$ by acceleration factor $c_{acc}$: $t_s = t_k \cdot c_{acc}$ [S3, unofficial].
    *   Compute density/opacity contribution: $\alpha_{seg} = 1 - \exp(-\sigma \cdot t_e)$, where $\sigma$ is derived from intensity $i$ [S3, unofficial]. Update accumulated opacity $\alpha$ [G].
3.  **Termination:** If $t \geq t_{max}$, terminate and return no intersection [S3, unofficial].

**Optimized Bisection (for root finding):**
*   Given segment $e=[a,b]$ with center $c$ and bound $\lambda(e)$: if $|f(c)| / \lambda(e) > \|e\|$, the segment does not intersect the surface [S1].
*   Shrink interval to $[e_a, e_b]$ where $e_a = a + |f(a)|/\lambda(e)$ and $e_b = b - |f(b)|/\lambda(e)$ [S1].

**Formulas:**
1.  **Deformed Field Gradient:** For a warping $\omega$, the gradient is $\nabla f_W = \nabla f_N \circ \omega^{-1} \cdot \mathbf{J}_{\omega^{-1}}$ [S1].
2.  **Lipschitz Bound Estimate:** $\|\nabla f_W\| \leq \|\nabla f_N \circ \omega^{-1}\| \cdot \|\mathbf{J}_{\omega^{-1}}\|$ [S1].
3.  **Bounding Sphere Inclusion:** $\omega^{-1}(e) \subset S(\omega^{-1}(c), \lambda \|e\|/2)$, where $c$ is the segment center [S1].
4.  **Jacobian Norm:** Computed as $\sqrt{\rho(\mathbf{J}_{\omega^{-1}} \mathbf{J}_{\omega^{-1}}^*)}$, where $\rho$ is the spectral radius [S1]. If difficult, use Frobenius norm $\|\mathbf{J}\|_F$ as a fallback [S1].
5.  **Cubic Falloff Intensity:** $I(p) = (1 - \frac{\|p-c\|}{r})^3$ if $\|p-c\| < r$, else $0$ [S3, unofficial].
6.  **Cubic Falloff Lipschitz Constant:** $K = 1.72 \frac{|e|}{r}$ for a point [S3, unofficial].

**Parameters:**
*   $\epsilon$: Small constant for numerical stability, $10^{-3}$ [S3, unofficial].
*   $e_{over}$: Overstep factor, range $[1.0, 2.0]$, typically $1.0$ [S3, unofficial].
*   $c_{acc}$: Acceleration factor for step size increase, typically $1.5$ [S3, unofficial].
*   $\lambda$: Global Lipschitz bound of the inverse deformation $\omega^{-1}$, used for bounding sphere radius in deformed fields [S1].

**Pitfalls:**
*   **Jacobian Computation:** Computing the spectral norm of the Jacobian is difficult. Use the Frobenius norm as a fallback, which is less accurate but easier to compute [S1].
*   **Uniform Fields:** For objects with uniform primitive distribution and uniform Lipschitz bounds (e.g., Chess king, Amphora, Mechanic), the overhead of computing $\lambda(e)$ can make Segment Tracing slower than Sphere Tracing; use Ray or Sphere variations instead [S1].
*   **Ray-Box Intersection:** If a ray direction component is near zero (parallel to slab), handle carefully to avoid division by zero or incorrect intersection tests [S3, unofficial].
*   **BVH Degeneracy:** If partitioning places all elements on one side, adjust `midIndex` to `(begin + end) / 2` to ensure recursion progresses [S3, unofficial].
*   **Segment-BVH Intersection:** `BlobTreeBlend::K` checks if the segment's bounding box intersects the node's box before recursing. If not, it returns $0$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Segment:
    def __init__(self, start, end):
        self.start = start
        self.end = end

def segment_trace(ray_o, ray_d, tree, t_min, t_max):
    t = t_min
    t_s = t_max - t_min
    t_e = 0.0
    c_e = 1.0 - 1.0  # e_over = 1.0 per [S3, unofficial]
    alpha = 0.0
    epsilon = 1e-3
    c_acc = 1.5
    e_over = 1.0

    while t < t_max and alpha < 1.0 - epsilon:
        p = ray_o + t * ray_d
        i = tree.intensity(p)
        if i > 0.0:  # Matches blob tree intensity field convention [S3, unofficial]
            return True, p
        
        seg = Segment(p, p + t_s * ray_d)
        K = tree.K(seg)
        if K < epsilon:  # Guard against division by zero [G]
            K = epsilon
            
        t_k = abs(i) / K
        t_k = min(t_k, t_s)
        t_s = t_k
        
        if t_k < c_e * t_e:
            t = t - c_e * t_e
            t_e = 0.0
            continue
            
        t_e = max(t_k * e_over, epsilon)
        t = t + t_e
        
        sigma = max(i, 0.0)  # Density derived from intensity [G]
        alpha_seg = 1.0 - exp(-sigma * t_e)
        alpha = 1.0 - (1.0 - alpha) * (1.0 - alpha_seg)
        
        t_s = t_k * c_acc
        
    return False, None
```

## Subtopics

### Local Lipschitz Bound Computation for Density Segments
A variant for volume rendering of neural implicit surfaces where the Lipschitz constant $K_i$ of density $\sigma$ within segment $[t_i, t_{i+1}]$ is bounded using distance information [S4, unofficial]. The bound satisfies $K_i \leq \frac{\alpha}{2\beta} \exp\left(-\frac{d_i^*}{\beta}\right)$, where $d_i^*$ is a lower distance bound to the surface [S4, unofficial]. $d_i^*$ is computed based on distances $|d_i|$ and $|d_{i+1}|$ at segment endpoints and segment length $\delta_i$: if $|d_i| + |d_{i+1}| \leq \delta_i$, $d_i^*=0$; if $|d_i|^2 - |d_{i+1}|^2 \geq \delta_i^2$, $d_i^* = \min\{|d_i|, |d_{i+1}|\}$; otherwise $d_i^* = h_i$ (Heron's formula variant) [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the cost of evaluating $\lambda(e)$ [S1]. For complex deformed fields, computing the bounding sphere and traversing the tree adds overhead per step [S1]. However, the number of field function queries is reduced by one to two orders of magnitude for complex models [S1].
*   **Memory Complexity:** Memory usage remains comparable to Sphere Tracing because it reuses the hierarchical Blob Tree or BVH without allocating additional large buffers [S1].
*   **Performance:** On an nVidia GeForce 2070, Segment Tracing achieved 67 Hz rendering speed compared to 6 Hz for standard Sphere Tracing, an acceleration factor close to an order of magnitude [S1]. On CPU (Intel Core i7 3GHz), it reduced field function queries significantly for models like Chandelier and Temple [S1].
*   **Strengths:** Dramatically reduces step count for grazing surfaces and complex implicit structures [S2, unofficial].
*   **Limitations:** Overhead of local bound computation can negate benefits for uniform fields or simple primitives [S1]. Computing spectral norms is expensive; Frobenius norm fallback reduces accuracy [S1].
*   **When to use:** Complex implicit surfaces, deformed fields, grazing angles [S1][S2, unofficial].
*   **When not to use:** Uniform primitive distributions, simple primitives where global bounds are tight, or when hardware limits prevent efficient tree traversal [S1].

## Background
Segment Tracing was introduced by Eric Galin, Eric Guérin, Axel Paris, and Adrien Peytavie in 2020 in the paper "Segment Tracing Using Local Lipschitz Bounds" published in Computer Graphics Forum [S1][S3, unofficial]. It builds on the concept of using Lipschitz continuity to bound function changes, extending it from global bounds (Sphere Tracing) to local bounds computed over segments [S2, unofficial]. The method addresses the inefficiency of Sphere Tracing near silhouettes and backward-facing surfaces by adapting step sizes to local geometry [S2, unofficial][S3, unofficial].

## Sources
[S1] Segment Tracing Using Local Lipschitz Bounds, https://doi.org/10.1111/cgf.13951, fetched 2026-10-26
[S2] Understanding segment tracing - the faster alternative to ..., https://www.reddit.com/r/GraphicsProgramming/comments/1jhcd6m/understanding_segment_tracing_the_faster/, fetched 2026-10-27 (unofficial)
[S3] aparis69/Segment-Tracing, https://github.com/aparis69/Segment-Tracing, fetched 2026-10-27 (unofficial)
[S4] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
