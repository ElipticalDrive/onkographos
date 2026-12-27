# Metropolis Mutations

Also called: Caustic Perturbations, Perturbations, Propagation Perturbation, Scattering Perturbations, Sensor Perturbations

## Overview
Metropolis Mutations are local path-space sampling strategies used within Metropolis Light Transport (MLT) to explore neighborhoods of high-contribution paths with high acceptance probabilities [S1]. Specifically designed for participating media, they exploit the fact that small variations to a path's geometry often yield similar image contributions, allowing efficient sampling of bright areas such as caustics [S1]. Unlike global mutation strategies, they alter the image location, leading to a better distribution of paths over the image plane and significantly reduced variance [S1].

## How it works
**Inputs:** A current transport path $\bar{x} = x_0, \dots, x_k$, where $x_0$ is on a light source and $x_k$ is on the sensor [S1]. The path must contain at least one interaction point in the participating medium [S1].
**Outputs:** A proposed mutated path $\bar{y} = y_0, \dots, y_k$ and an acceptance probability [S1].

**Data Structures:**
*   Path vertices: Points $x_i \in \mathbb{R}^3$ and direction vectors [S1].
*   Camera model: Pinhole camera specified by an eye point and an image plane [S1].

**Mutation Types:**
The method distinguishes between two primary types of perturbations, which are complementary [S1].
1.  **Scattering Perturbations:** Displace the direction vector at a certain vertex [S1].
    *   *Sensor Perturbations:* Alter the location on the image plane and retrace the path towards the light source [S1]. This combines lens and multi-chain perturbations [S1].
    *   *Caustic Perturbations:* Retrace the path towards the eye after perturbing the direction vector of the second path edge from the eye [S1].
2.  **Propagation Perturbations:** Displace the interaction point along a certain ray segment [S1]. This is specifically designed for participating media [S1].

**Propagation Perturbation Algorithm:**
This is the primary mutation strategy for participating media described in the sources [S1].
1.  **Select Vertex:** Choose an interaction point $x_{k-1}$ in the medium from the current path $\bar{x}$ [S1].
2.  **Determine Displacement Direction:** Define the vector $\vec{v} = x_{k-1} - x_{k-2}$, where $x_{k-2}$ is the previous vertex on the path [S1].
3.  **Sample Distance $D$:** Sample a distance $D$ from the probability density function (PDF):
    $$ p_D(D) = \frac{1}{D \ln(D_{max}/D_{min})} \quad \text{for} \quad D_{min} \le D \le D_{max} $$
    where $D_{min}$ and $D_{max}$ specify the minimal and maximal displacement distances [S1]. The sign of the displacement (direction along the ray) is chosen randomly (either $+D$ or $-D$ along $\vec{v}$) [S1].
4.  **Compute New Vertex:** Calculate the new interaction point $y_{k-1}$:
    $$ y_{k-1} = x_{k-1} \pm D \cdot \frac{\vec{v}}{\|\vec{v}\|} $$
    [S1].
5.  **Check Validity:** If $y_{k-1}$ falls outside the medium, or if the original vertex $x_{k-1}$ is invalid for mutation, reject the mutation (acceptance probability is zero) [S1].
6.  **Connect to Sensor:** Connect the new vertex $y_{k-1}$ with the eyepoint to determine the new sensor location $y_k$ [S1].
7.  **Occlusion Test:** Perform one occlusion test to check if the connection between $y_{k-1}$ and the eyepoint is unobstructed [S1].
8.  **Retrace:** Retrace the original path from the light source to $y_{k-1}$, preserving the path characteristic, to complete the proposed path $\bar{y}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def norm(v):
    return math.sqrt(sum(c * c for c in v))

def sample_propagation_distance(d_min, d_max):
    # PDF: p(D) = 1 / (D * ln(d_max / d_min)) for d_min <= D <= d_max
    # CDF: F(D) = ln(D / d_min) / ln(d_max / d_min)
    # Inverse CDF: D = d_min * (d_max / d_min)^u
    u = random.uniform(0.0, 1.0)
    return d_min * (d_max / d_min) ** u

def is_inside_medium(point, medium_bounds):
    # Standard point-in-volume query
    return medium_bounds.contains(point)

def is_occluded(origin, target, scene_geometry):
    # Standard ray-scene intersection test
    return scene_geometry.intersects_ray(origin, target)

def project_to_sensor(point, eye_point, image_plane_params):
    # Pinhole camera projection: find intersection of ray (eye_point -> point) with image plane
    direction = (point[0] - eye_point[0], point[1] - eye_point[1], point[2] - eye_point[2])
    return image_plane_params.intersect_ray(eye_point, direction)

def compute_mlt_acceptance(proposed_path, current_path):
    # Standard Metropolis acceptance ratio based on path PDFs and contributions
    # A = min(1, (p_propose(y|x) * p_path(y)) / (p_propose(x|y) * p_path(x)))
    return min(1.0, (proposed_path.pdf * proposed_path.contribution) / (current_path.pdf * current_path.contribution))

def propagate_mutation(path, medium_bounds, eye_point, image_plane_params, scene_geometry, d_min, d_max):
    if len(path) < 3:
        return None, 0.0

    x_prev = path[-2]
    x_curr = path[-1]

    direction = (x_curr[0] - x_prev[0], x_curr[1] - x_prev[1], x_curr[2] - x_prev[2])
    dist = norm(direction)

    if dist == 0:
        return None, 0.0

    unit_direction = (direction[0] / dist, direction[1] / dist, direction[2] / dist)

    D = sample_propagation_distance(d_min, d_max)
    sign = 1 if random.random() > 0.5 else -1

    y_curr = (x_curr[0] + sign * D * unit_direction[0],
              x_curr[1] + sign * D * unit_direction[1],
              x_curr[2] + sign * D * unit_direction[2])

    if not is_inside_medium(y_curr, medium_bounds):
        return None, 0.0

    y_k = project_to_sensor(y_curr, eye_point, image_plane_params)

    if is_occluded(y_curr, eye_point, scene_geometry):
        return None, 0.0

    new_path = path[:-1] + [y_curr, y_k]

    acceptance_prob = compute_mlt_acceptance(new_path, path)

    return new_path, acceptance_prob
```

**Edge Cases and Pitfalls:**
*   If the displaced vertex $y_{k-1}$ falls outside the medium, the mutation is rejected [S1].
*   If the connection to the eyepoint is obstructed, the mutation is rejected [S1].
*   Precision issues may arise if $D_{min}$ is very small or $D_{max}$ is very large, affecting the sampling of $1/D$ [S1].

## Subtopics

### Primary Sample Space Mutation
A mutation strategy where paths are defined by points in the infinitely-dimensional unit cube $[0, 1)^\infty$ (primary sample space $U$) [S2]. Mutations are performed in $U$ rather than path space $P$, automatically adapting to the integrand's modalities if importance sampling is used [S2]. The mutation step generates a new path by perturbing the primary sample point corresponding to the current path by a small exponentially distributed amount [S2]. The mutation type is chosen at random before each mutation step [S2]. The path integral is transformed to the primary sample space: $I_j = \int_{\mathcal{U}} \frac{f_j(s(\bar{u}))}{p(s(\bar{u}))} d\mu^*(\bar{u})$, where $s: U \rightarrow P$ is the transformation determined by the path tracing algorithm [S2]. Because the perturbation in the primary sample space is symmetric, the acceptance probability simplifies to $a(\bar{u} \rightarrow \bar{v}) = \min\{1, f^*(\bar{v}) / f^*(\bar{u})\}$, where $f^*(\bar{u}) := f(s(\bar{u})) / p(s(\bar{u}))$ [S2]. Compared to Veach's original perturbations, this mutation is simpler to implement, reduces correlation between samples, is more robust, and requires no extensive modifications to handle participating media [S2].

## Operating characteristics
*   **Time Complexity:** Computationally very cheap, requiring only one occlusion test to check the connection with the eyepoint [S1].
*   **Memory Complexity:** Low, as it modifies a single vertex and reuses most of the path structure [S1].
*   **Strengths:** Explores path space locally with high acceptance probabilities; beneficial for bright areas like caustics; reduces variance by better distributing paths over the image plane [S1].
*   **Limitations:** Limited to local exploration; may not escape local minima in path space as effectively as global mutations [S1].
*   **When to Use:** When rendering participating media with bright, localized light transport features (caustics) [S1].
*   **When Not to Use:** When global path space exploration is required or when the medium is sparse and local perturbations rarely yield valid paths [S1].

## Background
Metropolis Mutations were adapted from the bidirectional mutation strategy described in [VG97] to the generalized path integral framework for participating media [S1]. The specific propagation perturbation strategy was implemented using the experimental ray tracing kernel McRender [S1]. The phase function of the medium was modeled using a convex combination of Schlick’s base functions [S1].

## Sources
[S1] Metropolis Light Transport for Participating Media, https://doi.org/10.1007/978-3-7091-6303-0_2, fetched 2026-10-26
[S2] Unbiased Global Illumination with Participating Media, http://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/ugiwpm.pdf, fetched 2026-10-30
