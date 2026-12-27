# Clipping
Also called: Front Clipping for Perspective Projection, Near-plane clipping, Viewpoint-relative slab clipping

## Overview
Clipping is an interaction technique in volume rendering that restricts the visible portion of a dataset by defining geometric boundaries, typically relative to the camera viewpoint [S1, unofficial][S2, unofficial]. It enables correct perspective projection in sliced-based rendering by defining a near clipping boundary, ensuring only slabs beyond a user-specified distance are processed [S1, unofficial]. It clips the volume bounding box against all active clipping planes and the camera near/far planes [S2, unofficial]. Unlike global cropping which modifies the data domain, clipping operates as a view-dependent filter during rendering traversal, dynamically adjusting the visible window without altering the underlying dataset [S2, unofficial].

## How it works
Clipping implementations depend on the rendering paradigm. The following sections detail viewpoint-relative slab clipping for sliced-based rendering and hard culling for Gaussian primitive rendering.

### Viewpoint-Relative Slab Clipping (Sliced-Based)
This method ensures correct perspective projection in sliced-based volume rendering by defining a near clipping boundary relative to the viewpoint [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** User-defined distance from the viewpoint to the first slab ($d_{\text{near}}$) [S1, unofficial].
*   **Input:** Volume data and camera transformation matrices [S1, unofficial].
*   **Output:** Rendered image with correct depth impression for inside views [S1, unofficial].

**Data Structures:**
*   **Slab Buffer:** Holds the current slice or slab of volume data during processing [S1, unofficial].
*   **Camera State:** Stores the viewpoint position and projection parameters [S1, unofficial].

**Steps:**
1. The user specifies the distance $d_{\text{near}}$ from the viewpoint to the first slab to be processed [S1, unofficial].
2. The rendering engine calculates the spatial position of the first slab based on $d_{\text{near}}$ [S1, unofficial].
3. The traversal loop iterates through slabs, skipping those closer than $d_{\text{near}}$ [S1, unofficial].
4. Only slabs with a distance $d > d_{\text{near}}$ are rendered [S1, unofficial].
5. Super-sampling levels are adjusted differentially, applying higher sampling rates to slabs closer to the viewpoint to mitigate interpolation artifacts [S1, unofficial].

**Parameters:**
*   $d_{\text{near}}$: Distance from viewpoint to the first rendered slab. Values depend on volume scale and desired zoom [S1, unofficial].

**Pitfalls:**
*   Incorrect $d_{\text{near}}$ values (e.g., too large) unintentionally occlude internal structures [S1, unofficial].
*   Insufficient interpolation near the viewpoint causes severe visual artifacts, requiring higher super-sampling levels for near slabs [S1, unofficial].

### Hard Cull (Primitive-Based)
Hard Cull (HC) is a clipping operator for Gaussian Splatting-based volume rendering that discards primitives based on their center position relative to a clip plane [S3, unofficial].

**Inputs and Outputs:**
*   **Input:** Set of Gaussian primitives, each defined by mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ [S3, unofficial].
*   **Input:** Clip plane defined by normal $\mathbf{n}$ and threshold $\tau$ [S3, unofficial].
*   **Output:** Subset of primitives kept for rendering [S3, unofficial].

**Data Structures:**
*   **Primitive List:** Array of Gaussian primitives [S3, unofficial].
*   **Clip Plane:** Defined by $\mathbf{n}$ and $\tau$ [S3, unofficial].

**Steps:**
1. For each primitive $i$ with mean $\boldsymbol{\mu}_i$:
2. Compute the dot product: $v = \mathbf{n}^\top \boldsymbol{\mu}_i$ [S3, unofficial].
3. If $v \leq \tau$, keep the primitive [S3, unofficial].
4. If $v > \tau$, drop the primitive [S3, unofficial].
5. Render only the kept primitives [S3, unofficial].

**Formulas:**
*   Decision function: $1[\mathbf{n}^\top \boldsymbol{\mu} \leq \tau]$ [S3, unofficial].

**Pitfalls:**
*   **Boundary Artifacts:** Primitives straddling the clip plane either overshoot (if kept) or vanish (if dropped), producing a center-quantized boundary artifact as the plane sweeps [S3, unofficial].
*   **Non-Differentiability:** The decision is non-differentiable, preventing gradient-based optimization of the clip plane position through the primitives themselves [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hard_cull(primitives, n, tau):
    kept = []
    for prim in primitives:
        # Standard vector dot product
        val = sum(n[j] * prim.mu[j] for j in range(len(n)))
        if val <= tau:
            kept.append(prim)
    return kept
```

## Subtopics

### Hard Cull
A clipping operator that keeps or drops each Gaussian primitive entirely based on whether its center lies within the half-space defined by the clip plane [S3, unofficial]. It adds no per-pixel attenuation factor [S3, unofficial]. Unlike Moment-Matched Truncation (MM) and analytic operators, HC has no gradient through its binary decision and updates only kept primitives [S3, unofficial]. It is chosen when computational simplicity is prioritized over smooth boundary transitions, though it suffers from center-quantized boundary artifacts [S3, unofficial].

## Operating characteristics
**Time Complexity:**
*   **Slab Clipping:** $O(N)$ where $N$ is the number of slabs between the near plane and the far plane [S1, unofficial].
*   **Hard Cull:** $O(P)$ where $P$ is the number of primitives, as each primitive requires a single dot product and comparison [S3, unofficial].

**Memory Complexity:**
*   **Slab Clipping:** Depends on the slab size and super-sampling level [S1, unofficial].
*   **Hard Cull:** $O(P)$ to store the primitive list, with no additional memory for the clipping decision itself [S3, unofficial].

**Strengths and Limitations:**
*   **Slab Clipping:** Essential for correct perspective projection in inside views [S1, unofficial]. Limited by interpolation artifacts if super-sampling is insufficient [S1, unofficial].
*   **Hard Cull:** Computationally efficient and simple to implement [S3, unofficial]. Produces visual artifacts at boundaries due to binary truncation [S3, unofficial].

**When to Use:**
*   Use slab clipping for sliced-based volume rendering requiring perspective projection [S1, unofficial].
*   Use Hard Cull for fast, approximate clipping in Gaussian Splatting when gradient information through the clip boundary is not required [S3, unofficial].

## Background
Clipping in volume rendering originated with the need to support perspective projection in early hardware-accelerated systems like the VolumePro board, which initially only supported parallel projection [S1, unofficial]. The Shear-Warp Factorization Volume Rendering System (SWF VRS) introduced front clipping to solve the lack of perspective projection, allowing users to define the distance to the first slab [S1, unofficial]. Hard Cull is a more recent operator derived from Gaussian Splatting literature, specifically designed for differentiable rendering pipelines where binary decisions must be isolated from learned components [S3, unofficial].

## Sources
[S1] Shear-warp factorization volume rendering visualization system, https://archive.org/details/0162018299360, fetched 2026-10-26 (unofficial)
[S2] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S3] XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting, https://doi.org/10.48550/arxiv.2608.07760, fetched 2026-10-26 (unofficial)
