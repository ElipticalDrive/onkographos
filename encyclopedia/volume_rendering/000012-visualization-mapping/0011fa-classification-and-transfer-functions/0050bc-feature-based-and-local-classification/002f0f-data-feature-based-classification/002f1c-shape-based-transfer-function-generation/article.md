# Shape-based Transfer Function Generation

Also called: Shape classification, Shape-based TF (Skeleton), Shape-based Transfer Functions, Curve-Skeleton Shape Classification TF, Shape classification for volume visualization, Skeleton-based shape descriptor classification

## Overview
Shape-based Transfer Function Generation is a classification method that assigns optical properties to volumetric features based on their 3D shape rather than just intensity or gradient magnitude [S3]. It solves the problem of distinguishing features with overlapping intensity ranges (e.g., contrast-filled vessels vs. bones) by using a shape descriptor derived from curve-skeletons [S3]. Unlike per-voxel classification methods such as [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) which rely on local filters, this method classifies complete volumetric features using curve-skeletons, allowing for a more intuitive user interface where optical properties are assigned to shape classes rather than individual voxels [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw volume data $V$ and intensity thresholds for pre-segmentation [S3].
*   **Output:** For each voxel in the pre-segmented volume, a shape descriptor triple $(\tau, surf, blob)$ representing membership in tubular, surface-like, and blobby classes, respectively [S3]. Voxels outside the pre-segmentation receive a descriptor of $(0, 0, 0)$ [S3].

**Data Structures:**
*   **Pre-segmentation Mask:** Binary volume indicating surface voxels of interest, obtained via threshold-based windowing [S3].
*   **Curve-Skeleton:** A set of polygonal chains (segments) representing the medial axis of volumetric structures [S3].
*   **Skeleton Regions:** A partition of the pre-segmented volume where each region $R$ corresponds to one or more merged skeleton segments [S3].
*   **Distance Map:** A volume $D$ where $D(\vec{v})$ is the minimal Euclidean distance from voxel $\vec{v}$ to the nearest skeleton point [S3].

**Parameters:**
*   **Skeleton Length Threshold ($L_{thresh}$):** Used to split long skeleton segments. Length thresholds of five to ten voxels gave good results for datasets of sizes $256^3$ to $512^3$ [S3].
*   **Field Strength:** Parameter for the potential field method. Default: 4 (to minimize skeleton complexity) [S3].
*   **High Divergence Points:** Percentage of high divergence points used. Default: 20% [S3].

**Steps:**

1.  **Pre-segmentation:** Perform a rough, threshold-based pre-segmentation (windowing) of the volume data to obtain surface information about objects of interest [S3].
2.  **Skeleton Computation:** Compute the curve-skeletons for each resulting volumetric structure using the potential field method (e.g., Cornea’s pfSkel) [S3]. Input is the pre-segmented volume specifying surface voxels [S3]. Output is multiple skeleton segments (polygonal chains of seed points) [S3].
3.  **Skeleton Normalization:**
    *   **Gap Closing:** Connect each end node of the skeleton graph with its next neighboring skeleton point outside the end node's segment, if the connecting line lies completely within the pre-segmented object [S3].
    *   **Segment Splitting:** Split curve-skeleton segments not exceeding length $L_{thresh}$ [S3].
    *   **Pruning:** Discard degenerated skeleton branches shorter than a defined threshold (typically similar to $L_{thresh}$) [S3].
4.  **Decomposition:** Decompose the pre-segmented volume based on the normalized curve-skeleton segments [S3]. Divide the volume into 'skeleton regions', where each region corresponds to one segment of the curve-skeleton [S3].
5.  **Merging:** Merge adjacent skeleton regions based on criteria to improve classifiability, as individual skeleton regions from ad-hoc decomposition may not have a meaningful shape [S3].
6.  **Shape Analysis:** For each merged skeleton region $R$, compute the shape scores (membership values) for the three classes: tubiness, surfaceness, and blobbiness [S3].
7.  **Transfer Function Specification:** Use the shape scores to allow the user to assign optical properties (color, opacity) to the shape classes via a continuous triangle-shaped plot (Barycentric Shape Selection Widget) [S1, unofficial][S3].

**Formulas:**

*   **Tubiness $\tau(R)$:**
    $$ \tau(R) := \frac{1}{\max\left(\sqrt{\frac{1}{|\partial R|} \sum_{\vec{v} \in \partial R} (D(\vec{v}) - \bar{d})^2}, 1\right)} \in [0; 1] $$
    Where $\partial R$ is the set of surface voxels of $R$, $D$ is the distance map from skeleton region growing, and $\bar{d}$ is the mean skeleton distance of all $\vec{v} \in \partial R$ [S3].

*   **Planarity $plan(R)$:**
    $$ plan(R) := \text{clamp}\left(\frac{1}{5} \frac{b_m(R)}{b_s(R)} - 1, 0, 1\right) \in [0; 1] $$
    Where $b_m(R)$ is the second shortest side and $b_s(R)$ is the shortest side of the minimal oriented bounding box of $R$ [S3]. Regions with $b_m \ge 10 \cdot b_s$ are maximal flat; regions with $b_m \le 5 \cdot b_s$ are not flat at all [S3].

*   **Convexity $conv(R)$:**
    Select an arbitrary set of pairs of surface points [S3]. For each line segment formed by a point pair, determine the fraction that runs inside the shape [S3]. $conv(R)$ is the average of these fractions [S3].

*   **Surfaceness $surf(R)$:**
    $$ surf(R) := (plan(R) + conv(R)) \cdot (1 - \tau(R)) \in [0; 2] $$
    Weighted by inverse tubiness to prevent curved longitudinal shapes from being misclassified as surfaces [S3].

*   **Blobbiness $blob(R)$:**
    $$ blob(R) := \frac{\sigma^2_{sph}(vol)}{\sigma^2(R)} \in [0; 1] $$
    Where $\sigma^2(R)$ is the variance of the region and $\sigma^2_{sph}(vol)$ is the variance of a sphere with the same volume [S3].

*   **Variance $\sigma^2(R)$:**
    $$ \sigma^2(R) := \sum_{\vec{r} \in R} |\vec{r} - m|^2 $$
    Where $\vec{r}$ are voxel coordinates and $m$ is the center of mass: $m = \frac{1}{|R|} \sum_{\vec{r} \in R} \vec{r}$ [S3].

*   **Sphere Variance $\sigma^2_{sph}(vol)$:**
    $$ \sigma^2_{sph}(vol) = \frac{4}{5} \pi \left(\frac{3}{4\pi} vol\right)^{5/3} $$
    Derived from sphere radius $r(vol) = \left(\frac{3}{4\pi} vol\right)^{1/3}$ and integral $\sigma^2_{r0} = \frac{4}{5} \pi r_0^5$ [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shape_based_transfer_function(volume_data, intensity_thresholds):
    # Step 1: Pre-segmentation
    pre_seg = {v: 1 if intensity_thresholds[0] <= volume_data[v] <= intensity_thresholds[1] else 0 for v in volume_data}
    
    # Step 2: Skeleton Computation
    # Uses potential field method (e.g., pfSkel) [G]
    skeleton_segments = compute_skeleton_potential_field(pre_seg)
    
    # Step 3: Skeleton Normalization
    normalized_segments = []
    for seg in skeleton_segments:
        seg = close_gaps(seg, pre_seg)
        sub_segs = split_by_length(seg, L_thresh=8)
        valid_segs = [s for s in sub_segs if len(s) >= L_thresh / 2]
        normalized_segments.extend(valid_segs)
        
    # Step 4: Decomposition
    D = compute_distance_map(normalized_segments, pre_seg)
    skeleton_regions = decompose_volume(pre_seg, normalized_segments, D)
    
    # Step 5: Merging
    merged_regions = merge_regions(skeleton_regions, pre_seg)
    
    # Step 6: Shape Analysis
    shape_descriptors = {}
    for rid, voxels in merged_regions.items():
        shape_descriptors[rid] = compute_shape_descriptor(voxels, D, pre_seg)
        
    return shape_descriptors

def compute_skeleton_potential_field(pre_seg):
    # Not given in the sources. Standard potential field skeletonization [G]
    return []

def close_gaps(seg, pre_seg):
    # Connect end nodes to next neighbor if the connecting line lies completely within the pre-segmented object [S3].
    # Not given in the sources [G]
    return seg

def split_by_length(seg, L_thresh):
    # Split segment into sub-segments of length <= L_thresh [S3]
    # Not given in the sources [G]
    return [seg]

def compute_distance_map(segments, pre_seg):
    D = {}
    for v in pre_seg:
        if pre_seg[v] == 1:
            min_dist = float('inf')
            for seg in segments:
                for p in seg:
                    d = math.sqrt(sum((v[k]-p[k])**2 for k in range(3)))
                    if d < min_dist: min_dist = d
            D[v] = min_dist
        else:
            D[v] = 0
    return D

def decompose_volume(pre_seg, segments, D):
    regions = {i: [] for i in range(len(segments))}
    for v in pre_seg:
        if pre_seg[v] == 1:
            min_d = float('inf')
            best_seg = -1
            for idx, seg in enumerate(segments):
                for p in seg:
                    d = math.sqrt(sum((v[k]-p[k])**2 for k in range(3)))
                    if d < min_d:
                        min_d = d
                        best_seg = idx
            if best_seg != -1:
                regions[best_seg].append(v)
    return regions

def merge_regions(regions, pre_seg):
    # Merge adjacent regions to form coherent shape primitives [S3]
    # Not given in the sources [G]
    return regions

def get_surface_voxels(region_voxels):
    # Surface voxels have at least one neighbor not in region_voxels [G]
    surface = []
    for v in region_voxels:
        is_surface = False
        for k in range(3):
            for sign in [-1, 1]:
                neighbor = tuple(v[i] + (sign if i == k else 0) for i in range(3))
                if neighbor not in region_voxels:
                    is_surface = True
                    break
            if is_surface: break
        if is_surface: surface.append(v)
    return surface

def get_bounding_box_extents(region_voxels):
    # Compute minimal oriented bounding box extents [G]
    # Source requires Har-Peled's technique for OBB [G]
    mins = [min(v[k] for v in region_voxels) for k in range(3)]
    maxs = [max(v[k] for v in region_voxels) for k in range(3)]
    extents = sorted([maxs[k] - mins[k] for k in range(3)])
    return extents[0], extents[1]

def compute_convexity(surface_voxels, region_voxels):
    # Average fraction of line segments between surface points inside the shape [S3]
    if len(surface_voxels) < 2: return 0.0
    total_frac = 0.0
    count = 0
    for i in range(len(surface_voxels)):
        for j in range(i + 1, len(surface_voxels)):
            inside_count = 0
            steps = 10
            for t in range(steps + 1):
                pt = tuple(surface_voxels[i][k] + t/steps * (surface_voxels[j][k] - surface_voxels[i][k]) for k in range(3))
                if pt in region_voxels: inside_count += 1
            total_frac += inside_count / steps
            count += 1
    return total_frac / count if count > 0 else 0.0

def compute_shape_descriptor(region_voxels, D, pre_seg):
    surface_voxels = get_surface_voxels(region_voxels)
    
    # 1. Tubiness
    if len(surface_voxels) == 0:
        tau = 0.0
    else:
        distances = [D[v] for v in surface_voxels]
        mean_d = sum(distances) / len(distances)
        std_d = math.sqrt(sum((d - mean_d)**2 for d in distances) / len(distances))
        tau = 1.0 / max(std_d, 1.0)
        
    # 2. Surfaceness
    b_s, b_m = get_bounding_box_extents(region_voxels)
    planarity = max(0.0, min(1.0, (1/5) * (b_m / b_s) - 1)) if b_s > 0 else 0.0
    
    convexity = compute_convexity(surface_voxels, region_voxels)
    surf = (planarity + convexity) * (1 - tau)
    
    # 3. Blobbiness
    center_of_mass = tuple(sum(v[k] for v in region_voxels) / len(region_voxels) for k in range(3))
    variance = sum(sum((v[k] - center_of_mass[k])**2 for k in range(3)) for v in region_voxels)
    
    vol = len(region_voxels)
    sphere_radius = (3 * vol / (4 * math.pi))**(1/3)
    sphere_variance = (4/5) * math.pi * sphere_radius**5
    
    blob = sphere_variance / variance if variance > 0 else 0.0
    
    return (tau, surf, blob)
```

## Subtopics

### [Barycentric Shape Selection Widget](5970-barycentric-shape-selection-widget.md)
The Barycentric Shape Selection Widget is a user interface component for shape-based transfer function generation that maps three normalized shape attributes (tubiness, surfaceness, blobbiness) into a 2D equilateral triangle using barycentric coordinates. It allows users to visually select specific shape classes by placing markers on the triangle, serving as the first stage of classification before intensity-based optical property assignment. It differs from intensity-only transfer functions by decoupling morphological selection from density selection, and from other shape methods by providing an interactive, geometric selection interface rather than a purely mathematical thresholding approach.

## Operating characteristics
*   **Time Complexity:** The method is computationally expensive due to skeleton computation (potential field method is noted as the slowest examined technique) and the decomposition/merging steps [S3].
*   **Memory Complexity:** Requires storage for the volume, binary mask, distance map, skeleton segments, and region assignments [S3].
*   **Strengths:** Allows distinction of features with overlapping intensities (e.g., contrast-filled vessels vs. bones) [S3]. Provides a more intuitive user interface by classifying complete volumetric features rather than per-voxel [S3]. Robust to moderate deformations [S3].
*   **Limitations:** Requires proper pre-segmentation (masking), which can be challenging [S1, unofficial]. Imperfect pre-segmentations (noise, low SNR) cause instabilities in skeletons [S3]. Tubiness classifier reliability depends on skeleton quality; incomplete skeletons boost standard deviation [S3]. Cavities inside pre-segmentation disturb skeleton computation [S3].
*   **When to use:** When features have similar intensity/gradient but distinct shapes (e.g., medical imaging of vessels vs. bones) [S3]. When an intuitive, feature-based classification is preferred over per-voxel histogram-based classification [S3].
*   **When not to use:** When reliable pre-segmentation cannot be obtained [S1, unofficial]. Preprocessing time is not a main issue for the intended use case, though the potential field method is the slowest examined technique [S3].

## Background
The concept of axial description of shape (skeleton) was proposed in 2D by Blum [S3]. Binford proposed generalized cylinders in 3D [S3]. Cornea et al. introduced hierarchical curve-skeletons using repulsive force fields [S3]. The specific method of Shape-based Transfer Functions was proposed by Praßni et al. [S3][S1, unofficial]. It is described in reference [17] [S1, unofficial].

## Sources
[S1] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S3] Shape-based Transfer Functions for Volume Visualization, https://www.diva-portal.org/smash/get/diva2:623421/FULLTEXT01.pdf, fetched 2026-10-29
