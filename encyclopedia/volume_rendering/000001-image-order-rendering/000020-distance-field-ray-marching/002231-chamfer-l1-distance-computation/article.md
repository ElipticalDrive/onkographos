# Chamfer-L1 Distance Computation
Also called: Distance-Aided Ray Marching

## Overview
Chamfer-L1 Distance Computation estimates the Chamfer distance between a predicted implicit surface and a ground-truth mesh by sampling the surface via sphere tracing [S1]. It sets itself apart from discrete point-cloud methods by generating samples through continuous ray-marching through an SDF field, where each step size corresponds to the radius of a sphere touching the surface [S1][S2, unofficial].

## How it works
**Inputs:** Bounding volume $B$, target sample count $N_{\text{target}} = 2^{17} = 131,072$ [S1], SDF function $f(\mathbf{p})$, convergence threshold $\epsilon$, maximum ray distance $t_{\text{max}}$.
**Outputs:** Point set $P_{\text{samples}}$ on the SDF surface [S1].
**Data Structures:** Ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$; list of 3D coordinates for $P_{\text{samples}}$ [G].
**Steps:**
1. Initialize empty sample set $P_{\text{samples}}$ [G].
2. While $|P_{\text{samples}}| < N_{\text{target}}$ and rays cast $< N_{\text{rays}}$:
   a. Uniformly sample a point $\mathbf{o}$ in $B$ and assign a random spherical direction $\mathbf{d}$ [S1].
   b. Trace the ray using sphere tracing: initialize $t = 0$; evaluate $d = f(\mathbf{o} + t\mathbf{d})$; if $d < \epsilon$ add $\mathbf{o} + t\mathbf{d}$ to $P_{\text{samples}}$ and break; otherwise advance $t \leftarrow t + d$ [G].
3. Compute the Chamfer distance between $P_{\text{samples}}$ and the ground-truth point set using a standard implementation [S1].
**Formulas:**
* Ray: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G]
* Step: $t \leftarrow t + f(\mathbf{r}(t))$ [G]
* Chamfer Distance: $\frac{1}{|P|} \sum_{\mathbf{p} \in P} \min_{\mathbf{q} \in Q} \|\mathbf{p} - \mathbf{q}\|^2 + \frac{1}{|Q|} \sum_{\mathbf{q} \in Q} \min_{\mathbf{p} \in P} \|\mathbf{q} - \mathbf{p}\|^2$ [G]
**Parameters:** $N_{\text{target}} = 131,072$ [S1]. $\epsilon$ and $t_{\text{max}}$ follow standard sphere tracing conventions [G].
**Edge Cases:** If a ray escapes $t_{\text{max}}$ without $f(\mathbf{r}(t)) < \epsilon$, no sample is added [G]. The stopping criterion for sample collection matches the surface convergence threshold of the parent sphere tracing method [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_sdf_surface(B, N_target, SDF, epsilon, t_max):
    samples = []
    rays_cast = 0
    max_rays = N_target
    while len(samples) < N_target and rays_cast < max_rays:
        o = random_point_in_volume(B)  # [G] Uniform sampling in bounding volume
        d = random_unit_vector()       # [G] Uniform sampling on unit sphere
        rays_cast += 1
        t = 0.0
        while t < t_max:
            p = o + t * d
            dist = SDF(p)
            if dist < epsilon:
                samples.append(p)
                break
            t += dist
    return samples
```

## Subtopics

### [Sphere Assisted Raymarching](4497-sphere-assisted-raymarching.md)
Stores the radius of the largest empty sphere centered at each voxel in a separate shape texture. Sets itself apart by providing optimal step sizes in empty regions at the cost of higher preprocessing complexity. Choose when rendering large empty volumes.

### [STEVE 4D Normal Vector Computation](16340-steve-4d-normal-vector-computation.md)
Computes oriented normal vectors for 4D simplex defined by space-time events. Sets itself apart by handling mixed spatial-temporal signatures of Minkowski space. Choose for relativistic heavy-ion collision simulations.

### [2-Pass Distance Transformation](20316-2-pass-distance-transformation.md)
Computes shortest distance from every voxel to the nearest object boundary using discrete grid propagation. Sets itself apart by simultaneously processing part and die within a single voxel volume. Choose for quantitative wall thickness evaluation in manufacturing.

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Performance:** Generating $2^{17}$ samples requires significant computational resources [S1].
* **Strengths:** Works directly with implicit SDF representations [S1].
* **Limitations:** Requires a valid SDF [G].
* **When to use:** Evaluating surface metrics for implicit shapes [G].
* **When not to use:** Explicit polygonal meshes [G].

## Background
The method is described in the context of Neural Geometric Level of Detail (NGLD) for real-time rendering with implicit 3D shapes [S1]. It applies sphere tracing to generate surface samples for Chamfer distance computation between predicted and ground-truth meshes [S1].

## Sources
[S1] Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes, https://doi.org/10.1109/cvpr46437.2021.01120, fetched 2026-10-26
[S2] http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, fetched 2026-10-26 (unofficial)
