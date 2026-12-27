# Surface Photon Mapping

Also called: PathTracerPhoton, gatherPhotons

## Overview
Surface Photon Mapping is a photon-based rendering technique that estimates surface illumination by accumulating energy from photons stored on the same object surface, weighted by distance and surface normal alignment [S1, unofficial]. It solves the problem of accurately computing indirect diffuse illumination and caustics, which are difficult to capture with standard path tracing due to high variance [S2, unofficial]. It sets itself apart from its siblings by storing photons in a Bounding Box Hierarchy (BBH) and querying them via fixed-radius or k-nearest neighbors (KNN) searches at the first diffuse hit point [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A scene description, light sources, and a photon count $N$ for emission [S2, unofficial].
*   **Output:** A rendered image with indirect illumination estimates at diffuse surfaces [S1, unofficial].

**Data Structures**
*   **Photon Structure:** Derived from a `Sphere` class to enable BBH construction [S2, unofficial]. Stores:
    *   Position $\mathbf{p}_i$ (center of the sphere) [S2, unofficial].
    *   Radius $r_i$ (set to a fixed search radius for fixed-radius mode, or a negligible value for KNN mode) [S2, unofficial].
    *   Power $\Phi_i$ (stored as `Color3f`, but treated as a scalar for weighting by taking the maximum RGB channel value) [S2, unofficial].
    *   Incident direction $\boldsymbol{\omega}_i$ (unit vector) [S2, unofficial].
*   **Storage:** Photons are stored in a Bounding Box Hierarchy (BBH) to accelerate spatial queries [S2, unofficial].

**Numbered Steps**
1.  **Photon Emission:**
    *   Call `emit_photons(int N, const float &radius)` to generate $N$ photons [S2, unofficial].
    *   For each photon, trace it recursively using `recursive_photon` [S2, unofficial].
    *   **Russian Roulette:** In `recursive_photon`, use Russian Roulette to keep photon power near constant during bounces [S2, unofficial].
    *   **Storage:** Store valid photons in the BBH. If using fixed-radius, set the photon radius to the search radius. If using KNN, set the photon radius to a negligible value [S2, unofficial].
2.  **Radiance Estimation (Rendering):**
    *   Trace a primary ray from the camera [S2, unofficial].
    *   Call `Li()` which invokes `recursive_Li` [S2, unofficial].
    *   **Termination:** The recursion terminates at the first diffusive material hit [S2, unofficial].
    *   **Query:** Query the BBH for photons near the hit point $\mathbf{p}$ using either Fixed Radius or KNN [S2, unofficial].
    *   **Fixed Radius Query:**
        *   Iterate through all photons stored for the object [S1, unofficial].
        *   Calculate squared distance $d^2 = \|\mathbf{p} - \mathbf{p}_i\|^2$ [S1, unofficial].
        *   If $d^2 < \text{sqRadius}$ (where $\text{sqRadius} = 0.7$):
            *   Calculate weight $w_i = \max(0.0, -\mathbf{n} \cdot \boldsymbol{\omega}_i)$, where $\mathbf{n}$ is the surface normal at $\mathbf{p}$ [S1, unofficial].
            *   Accumulate energy: $E \leftarrow E + \Phi_i \cdot w_i \cdot \frac{1.0 - d}{\text{exposure}}$ [S1, unofficial].
    *   **KNN Query:**
        *   Use a max-heap to store the $n$ nearest photons [S2, unofficial].
        *   Traverse the BBH. Prune subtrees if the minimum distance from the bounding box to $\mathbf{p}$ is greater than the maximum distance in the heap [S2, unofficial].
        *   Push candidate photons into the heap. If heap size $> n$, pop the element with the largest distance [S2, unofficial].
        *   After traversal, let $r_i$ be the distance of the farthest photon in the heap [S2, unofficial].
        *   For each of the $n$ photons:
            *   Calculate weight $w_i = \max(0.0, -\mathbf{n} \cdot \boldsymbol{\omega}_i)$ [S1, unofficial].
            *   Accumulate energy: $E \leftarrow E + \Phi_i \cdot w_i$ [S1, unofficial].
3.  **Final Color:**
    *   The accumulated energy $E$ contributes to the final radiance $L_o$ at the hit point [S1, unofficial].

**Formulas**
*   **Fixed-Radius Weight:** $w_i = \max(0.0, -\mathbf{n} \cdot \boldsymbol{\omega}_i)$ [S1, unofficial].
*   **Fixed-Radius Accumulation:** $E \leftarrow E + \Phi_i \cdot w_i \cdot \frac{1.0 - d}{\text{exposure}}$ [S1, unofficial].
*   **KNN Weight:** $w_i = \max(0.0, -\mathbf{n} \cdot \boldsymbol{\omega}_i)$ [S1, unofficial].
*   **KNN Accumulation:** $E \leftarrow E + \Phi_i \cdot w_i$ [S1, unofficial].
*   **Russian Roulette Survival:** $p_{\text{survive}} = \max(\Phi_i.\text{max\_channel}(), \epsilon)$; if $\text{rand}() < p_{\text{survive}}$, $\Phi_{\text{new}} = \Phi / p_{\text{survive}}$ [S2, unofficial].

**Parameters**
*   **sqRadius:** Fixed search radius squared. Default value: $0.7$ [S1, unofficial].
*   **KNN Count ($n$):** Number of nearest photons to query. Typical validation value: $50$ [S2, unofficial].
*   **Photon Count ($N$):** Number of photons to emit. Typical validation values: $200$ for simple scenes, up to $500,000$ for the Jensen box scene [S2, unofficial].
*   **exposure:** Normalization factor for radiance accumulation. Not given in the sources. [G]

**Edge Cases and Pitfalls**
*   **Power Representation:** Equations use scalar power $\Phi$, but code uses `Color3f`. Use the largest value among the RGB channels as the scalar power for Russian Roulette and weighting [S2, unofficial].
*   **Double Cosine Term:** If `Material::eval()` already includes the cosine term, multiplying it again in the photon query causes dark results. Ensure the cosine term is applied only once [S2, unofficial].
*   **Bias:** Photon mapping is a biased estimator. Highlights under light sources may be lost or smeared [S2, unofficial].
*   **Parameter Sensitivity:** Rendering results are highly sensitive to the fixed radius $r$ and KNN count $n$ [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import random

class Color3f:
    def __init__(self, r, g, b):
        self.r, self.g, self.b = r, g, b
    def max_channel(self):
        return max(self.r, self.g, self.b)
    def __mul__(self, s): return Color3f(self.r*s, self.g*s, self.b*s)
    def __add__(self, o): return Color3f(self.r+o.r, self.g+o.g, self.b+o.b)

class Photon:
    def __init__(self, pos, power, omega, radius):
        self.pos = pos
        self.power = power
        self.omega = omega
        self.radius = radius

class BBHNode:
    def __init__(self, min_b, max_b, photons=None, left=None, right=None):
        self.min_b = min_b
        self.max_b = max_b
        self.photons = photons if photons else []
        self.left = left
        self.right = right

def distance_sq(a, b):
    return sum((a[i]-b[i])**2 for i in range(3))

def dot(a, b):
    return sum(a[i]*b[i] for i in range(3))

def bbox_min_dist_sq(node, point):
    dist = 0.0
    for i in range(3):
        if point[i] < node.min_b[i]: dist += (point[i] - node.min_b[i])**2
        elif point[i] > node.max_b[i]: dist += (point[i] - node.max_b[i])**2
    return dist

def trace_ray(origin, direction):
    # [G] Standard ray-scene intersection returning (point, normal, material) or None
    pass

def sample_light_ray():
    # [G] Standard light sampling returning (origin, direction, initial_power)
    pass

def reflect_or_refract(hit, direction):
    # [G] Standard reflection/refraction returning new direction
    pass

def build_bbh(photons):
    # [G] Standard recursive bounding box hierarchy construction
    pass

def get_photons_for_object(obj_id):
    # [G] Standard scene query returning list of photons for object
    pass

def emit_photons(N, radius, exposure):
    photons = []
    for _ in range(N):
        origin, dir, power = sample_light_ray()
        photon = recursive_photon(origin, dir, power, radius, exposure, more_bounces=10)
        if photon is not None:
            photons.append(photon)
    return build_bbh(photons)

def recursive_photon(origin, dir, power, radius, exposure, more_bounces):
    if more_bounces <= 0:
        return None
    hit = trace_ray(origin, dir)
    if hit is None:
        return None
    p_survive = max(power.max_channel(), 0.01)
    if random.random() > p_survive:
        return None
    new_power = power / p_survive
    if hit.material.is_diffuse():
        return Photon(hit.point, new_power, -dir, radius)
    new_dir = reflect_or_refract(hit, dir)
    return recursive_photon(hit.point, new_dir, new_power, radius, exposure, more_bounces - 1)

def query_photons_fixed_radius(hit_point, normal, sq_radius, exposure):
    energy = Color3f(0, 0, 0)
    photons = get_photons_for_object(hit_point.object)
    for photon in photons:
        dist_sq = distance_sq(hit_point.position, photon.position)
        if dist_sq < sq_radius:
            dist = dist_sq ** 0.5
            cosine = max(0.0, -dot(normal, photon.omega))
            weight = cosine * (1.0 - dist) / exposure
            energy += photon.power * weight
    return energy

def traverse_bbknn(node, point, n, heap):
    if node is None:
        return
    min_dist_sq = bbox_min_dist_sq(node, point)
    if heap and min_dist_sq > -heap[0][0]:
        return
    if not node.left and not node.right:
        for photon in node.photons:
            d_sq = distance_sq(point, photon.position)
            heapq.heappush(heap, (-d_sq, photon))
            if len(heap) > n:
                heapq.heappop(heap)
        return
    traverse_bbknn(node.left, point, n, heap)
    traverse_bbknn(node.right, point, n, heap)

def query_photons_knn(hit_point, normal, n, exposure):
    heap = []
    traverse_bbknn(hit_point.bbh_root, hit_point.position, n, heap)
    energy = Color3f(0, 0, 0)
    for _, photon in heap:
        cosine = max(0.0, -dot(normal, photon.omega))
        energy += photon.power * cosine
    return energy

def Li(scene, ray, more_bounces, exposure):
    hit = trace_ray(ray.origin, ray.dir)
    if hit is None:
        return Color3f(0, 0, 0)
    if hit.material.is_diffuse():
        radiance = query_photons_knn(hit, hit.normal, n=50, exposure=exposure)
        return radiance
    return Li(scene, reflect_or_refract(hit, ray), more_bounces - 1, exposure)
```

## Operating characteristics
*   **Validation Scale:** Tested with $200$ photons for simple scenes and up to $500,000$ photons for the Jensen box scene [S2, unofficial].
*   **Correctness:** KNN search produces identical results to a naive sort-and-take-$n$ algorithm, validating the heap-based traversal [S2, unofficial].
*   **Strengths:** Accurately captures caustics and indirect diffuse illumination. BBH allows efficient spatial queries [S2, unofficial].
*   **Limitations:** Biased estimator. Sensitive to parameter tuning (radius, $n$). Can suffer from splotch artifacts if parameters are not optimal [S2, unofficial].
*   **When to use:** Scenes with complex indirect lighting, caustics, or diffuse interreflection [S2, unofficial].
*   **When not to use:** Real-time applications requiring strict performance guarantees, or scenes where unbiased results are critical [S2, unofficial].

## Background
Surface Photon Mapping was implemented as part of a volumetric photon mapping project, specifically in the `PathTracerPhoton` integrator [S2, unofficial]. The method was validated against reference images from Jensen's box scene and a three-sphere light setup [S2, unofficial]. The implementation details, including the use of BBH and KNN, were developed and documented by the authors of the referenced GitHub repository and blog post [S1, S2, unofficial].

## Sources
[S1] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
[S2] https://sking8.github.io/BioluminescenceRendering/, fetched 2026-10-30 (unofficial)
