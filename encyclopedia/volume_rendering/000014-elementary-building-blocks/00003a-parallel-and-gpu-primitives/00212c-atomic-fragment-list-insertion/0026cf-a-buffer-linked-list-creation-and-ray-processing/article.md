# A-buffer linked-list creation and ray processing

Also called: A-buffer linked-list creation, Ray processing with A-buffer linked-list

## Overview
This method constructs a dynamic acceleration structure (A-buffer) on the GPU to efficiently identify which segment primitives overlap a given ray, avoiding the evaluation of empty space in expensive field computations [S1]. It differs from brute-force ray marching by using segment-aligned quads to limit generated fragments and a fragment shader to compute ray-support intersections, storing entry/exit points in a linked list [S1]. Unlike [Bru19], which requires explicit cutoff of primitive influences, this approach leverages compact support kernels (specifically clipped sphere-cones for Cauchy kernels) to naturally limit the interaction domain [S1].

## How it works
**Inputs:**
*   Skeleton geometry defined as a set of segment primitives [S1].
*   Kernel parameters (e.g., scale $\sigma$, clipping radius) [S1].
*   View ray $(i, j)$ for each pixel [S1].
*   Optional occluding depth buffer for output sensitivity [S1].

**Outputs:**
*   Isosurface intersection point or null if no intersection is found within bounds [S1].

**Data Structures:**
1.  **A-Buffer Linked List:** Stores fragments per pixel [S1]. Each fragment contains entry depth ($z_{in}$), exit depth ($z_{out}$), and primitive ID [S1]. The list is sorted by entry depth $z_{in}$ [S1].
2.  **Processing Heaps (per ray):**
    *   `primitives`: A heap of active primitives, keyed by their exit depth ($z_{out}$) [S1].
    *   `argmins`: A min-heap storing the minimum field value contributed by each active primitive at the current ray position [S1].

**Steps:**

1.  **Initialization:** Initialize `primitives` and `argmins` as empty heaps [S1]. Initialize `frags` as the linked list of fragments for pixel $(i, j)$ via `InitFragList(i, j)` [S1]. Set `targmin` $\leftarrow \infty$ [S1]. Set `tentry` $\leftarrow$ `frags.currZIn()` [S1]. Initialize `te` $\leftarrow 0.0$ and `he` $\leftarrow 0.0$ to avoid undefined state in the first loop iteration [G].
2.  **Occlusion Culling (Optional but recommended):** Render an occluding depth buffer in a first pass to determine the maximum depth $z_{max}$ guaranteed to be inside the volume [S1]. Ignore any primitive whose support entry $z_{in}$ is beyond $z_{max}$ [S1]. Compute scaling factors for sphere-cone radii based on the worst-case skeleton configuration and kernel scale to ensure the implicit surface encloses modified primitives [S1]. For compact polynomial kernels with $\sigma \in [1.5, 2]$, scaling factors range from $\approx 0.62$ to $\approx 0.35$ [S1].
3.  **Ray Processing Loop:** While `!frags.empty()` OR `!primitives.empty()`:
    a.  **Prepare Current Interval:** Store current state: $t_b, h_b \leftarrow t_e, h_e$ [S1]. Get potential exit from active primitives: $t_{exit} \leftarrow$ `primitives.back().val` (the largest $z_{out}$ in the heap, or $\infty$ if empty) [S1].
    b.  **Determine Next Event:** If `primitives.empty()` OR `targmin < t_exit` OR `tentry < t_exit`:
        *   If `primitives.empty()`: Set interval start $t_b, h_b \leftarrow t_{entry}, (g(0), \dots)$ [S1]. *Note:* $g(0)$ represents the field value where the field is null [S1].
        *   **Refill Active Primitives:** While `targmin > tentry` AND `!frags.empty()`: Get primitive ID from current fragment: `segId` $\leftarrow$ `frags.currSegId()` [S1]. Compute the argument minimizing the field contribution for this primitive: $t_{prim} \leftarrow \text{Argmin}(\sigma, \text{segId})$ [S1]. Get fragment exit depth: $t_{out} \leftarrow$ `frags.currZOut()` [S1]. Insert into active primitives heap: `primitives.insert({t_out, segId})` [S1]. Insert into argmins heap: `argmins.insert(t_prim)` [S1]. Update target minimum: `targmin` $\leftarrow$ `argmins.front()` [S1]. Advance fragment: `frags.next()` [S1]. Update next entry: $t_{entry} \leftarrow$ (`!frags.empty()`) ? `frags.currZIn()` : $\infty$ [S1].
        *   Set interval start: $t_e, h_e \leftarrow t_{argmin}, \text{HermiteData}(t_{argmin})$ [S1].
    c.  **Else:** Set interval start: $t_e, h_e \leftarrow t_{exit}, (g(0), \dots)$ [S1].
    d.  **Process Interval:** If $t_b < t_e$: Evaluate field and derivative over $[t_b, t_e]$: $f, t \leftarrow \text{processInterval}(t_b, h_b, t_e, h_e)$ [S1]. If intersection found ($f$ is true): Generate isosurface at $t$: `GenerateIsoSurface(t)` [S1]. Return [S1].
    e.  **Cleanup:** Remove primitives that have exited the current interval: `primitives.popElements([](x){x \le t_e})` [S1]. Remove argmins that have exited: `argmins.popElements([](x){x \le t_e})` [S1]. Update target minimum: `targmin` $\leftarrow$ (`!argmins.empty()`) ? `argmins.front()` : $\infty$ [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** The normalized field derivative is discontinuous when the field switches from null to non-null [S1]. Apply one step of sphere tracing to avoid these areas [S1]. This requires no field evaluation as the field is null at the support limit [S1].
*   **Bent Skeletons:** Due to the integral formulation, the minimal radius around primitives may not match the prescribed radius [S1]. Use skeleton end-point correctors and assume bounded radius variations (neither sphere at a primitive endpoint completely encompasses the other) [S1]. Do not render occluders for primitives corresponding to end-point correctors [S1].
*   **Blending Artifacts:** Sphere-tracing and Sherstyuk's fast ray tracing can present visual artifacts in the presence of large amounts of blending (e.g., many segments connecting at one vertex) [S1]. Use under-relaxation to properly find the surface [S1].
*   **Subdivision Strategy:** Use four subdivisions per primitive for the coarsest subdivision allowing visually acceptable results on primitives with constant radius [S1]. Limit sphere-tracing steps per subinterval (typically 256) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class FragmentList:
    """Minimal linked-list iterator for A-buffer fragments."""
    def __init__(self, fragments):
        self.fragments = fragments
        self.idx = 0
    def empty(self):
        return self.idx >= len(self.fragments)
    def currZIn(self):
        return self.fragments[self.idx].z_in if not self.empty() else float('inf')
    def currZOut(self):
        return self.fragments[self.idx].z_out if not self.empty() else float('inf')
    def currSegId(self):
        return self.fragments[self.idx].seg_id if not self.empty() else -1
    def next(self):
        self.idx += 1

def InitFragList(i, j):
    # Returns the linked list of fragments for pixel (i, j) from the A-buffer.
    # Implementation depends on the specific A-buffer construction method.
    return FragmentList([])

def GenerateRay(i, j, frags, sigma):
    primitives = [] # Heap of (z_out, seg_id)
    argmins = []    # Heap of (min_field_val, seg_id)
    frags = InitFragList(i, j)
    targmin = float('inf')
    tentry = frags.currZIn()
    te = 0.0        # Initialized to avoid undefined state in first iteration [G]
    he = 0.0
    while not (frags.empty() and not primitives):
        tb, hb = te, he
        texit = primitives.back().val if primitives else float('inf') # back() refers to element with largest exit depth
        if not primitives or targmin < texit or tentry < texit:
            if not primitives:
                tb, hb = tentry, (0.0, 0.0, 0.0, 0.0) # g(0)
            while targmin > tentry and not frags.empty():
                seg_id = frags.currSegId()
                tprim = Argmin(sigma, seg_id)
                tout = frags.currZOut()
                primitives.append((tout, seg_id))
                argmins.append(tprim)
                targmin = min(a[0] for a in argmins)
                frags.next()
                tentry = frags.currZIn() if not frags.empty() else float('inf')
            te, he = targmin, HermiteData(targmin)
        else:
            te, he = texit, (0.0, 0.0, 0.0, 0.0) # g(0)
        if tb < te:
            f, t = processInterval(tb, hb, te, he)
            if f:
                GenerateIsoSurface(t)
                return t
        primitives = [p for p in primitives if p[0] > te]
        argmins = [a for a in argmins if a[0] > te]
        targmin = min(a[0] for a in argmins) if argmins else float('inf')
    return None

def Argmin(sigma, seg_id):
    # Computes the parameter t along the ray that minimizes the field contribution of primitive seg_id.
    pass

def HermiteData(t):
    # Returns the field value and derivative at parameter t.
    pass

def processInterval(tb, hb, te, he):
    # Evaluates the field over [tb, te] using Hermite interpolation and checks for isosurface intersection.
    # Returns (True, t) if intersection found, else (False, None).
    pass

def GenerateIsoSurface(t):
    # Outputs the isosurface intersection at parameter t.
    pass
```

## Subtopics

### [GPU A-Buffer Construction for Ray-Primitive Intersection](4000-gpu-a-buffer-construction-for-ray-primitive-intersection.md)
This method constructs a dynamic acceleration structure (A-buffer) on the GPU to efficiently identify which segment primitives overlap a given ray, avoiding the evaluation of empty space in expensive field computations. It differs from brute-force ray marching by using segment-aligned quads to limit generated fragments and a fragment shader to compute ray-support intersections, storing entry/exit points in a linked list. Unlike [Bru19], which requires explicit cutoff of primitive influences, this approach leverages compact support kernels (specifically clipped sphere-cones for Cauchy kernels) to naturally limit the interaction domain.

### [A-Buffer Visibility Pass](16279-a-buffer-visibility-pass.md)
The A-Buffer Visibility Pass is a GPU fragment-stage algorithm that generates an approximate visibility function $\tilde{v}(x_e, x)$ for each view ray by storing depth and visibility control points in an A-Buffer. It solves the problem of efficiently representing volumetric occlusion along semi-transparent view rays to enable optimized illumination calculations, such as determining entry points for light rays or approximating multiple scattering. Unlike sibling methods that focus on primitive intersection or general buffer construction, this method specifically targets the generation of a sparse, error-thresholded visibility function using a fixed maximum number of layers, similar in concept to deep shadow maps but applied to view-space volumetric visibility.

## Operating characteristics
**Time and Memory Complexity:**
The method limits the number of segment primitives stored at once by combining subdivision strategies, trading off memory usage per thread for fewer compulsory field evaluations [S1]. Rendering time reduction compared to sphere tracing ranges from -46.2% to -81.3% on nVidia RTX at 1536x1536 resolution for Cauchy kernels [S1]. For compact polynomial kernels at 2048x2048 resolution, rendering time reductions range from -34.2% to -48.7% on Intel UHD Graphics 630, -51.5% to -78.0% on nVidia Quadro P1000, and -35.3% to -72.1% on nVidia GeForce 2080 RTX compared to the most competitive alternative method [S1].

**Measured Performance:**
On nVidia RTX at 1536x1536 resolution with Cauchy kernel ($\sigma=0.3, \epsilon_{clipping}=0.005$), timings range from 7 to 54 milliseconds (excluding specific figures) [S1]. Stress test: Rendered a foam structure with 526k segments at 15 frames per second using the compact polynomial kernel on nVidia RTX [S1].

**Strengths and Limitations:**
Strengths include avoiding evaluation of empty space, output sensitivity via occluding depth buffer reducing primitive count, and compact support kernels eliminating need for explicit cutoff [S1]. Limitations include numerical instability at field boundaries requiring sphere tracing steps, blending artifacts requiring under-relaxation, and larger kernel footprints (e.g., Cauchy) increasing computational time and A-buffer overflow risk [S1].

**When to Use:**
Use for real-time rendering of skeleton-based implicit surfaces where empty space evaluation is expensive [S1]. Use when compact support kernels are applicable [S1]. Do not use if high blending density causes severe artifacts without significant performance penalty from under-relaxation [S1].

## Background
The method is implemented in C++ using OpenGL, with shaders in GLSL [S1]. It was tested on Intel UHD Graphics 630, nVidia Quadro P1000, and nVidia GeForce 2080 RTX [S1]. Test cases included artistic shapes, truss structures, branching structures, procedural foam structures, and random skeletons [S1]. The approach builds on [Atomic Fragment List Insertion](2465-atomic-fragment-list-insertion.md) and is compared to sphere-tracing [Bru19], Sherstyuk fast ray-tracing [She99], and segment-tracing [GGPP20] [S1]. Blending can be sharper than summation blending using Ricci's blending [Ric73] [S1].

## Sources
[S1] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
