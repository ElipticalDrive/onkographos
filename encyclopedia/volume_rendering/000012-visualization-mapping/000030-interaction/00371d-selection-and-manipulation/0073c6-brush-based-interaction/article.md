# Brush-based Interaction
Also called: Brushing

## Overview
Brush-based interaction allows users to select, modify, or inspect subsets of volumetric or splat-based data by defining a spatial region (the "brush") and applying operations to elements within it [G]. It solves the problem of intuitively targeting specific data structures without requiring precise geometric modeling or manual indexing [G]. Unlike [Ray-based Picking](19665-ray-based-picking.md) which targets single objects or points, this family supports continuous, multi-point selection and modification [G]. It differs from [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md) by focusing on spatial manipulation of the volume/splats themselves rather than encoding selection states for linked views, and from [Object Manipulation](22032-object-manipulation.md) by operating on raw data samples rather than abstracted scene objects [G].

## Shared principles
The core mechanism involves a user-defined region $B$ (the brush) and a set of data elements $P$ (voxels, samples, or splats) [G]. An element $p \in P$ is considered "selected" if it satisfies a spatial predicate relative to the brush center $c$ and radius $r$ [G].

1. **Brush Definition**: The brush is typically defined by a center $c$ (in screen or world coordinates) and a radius $r$ [G].
2. **Selection Predicate**: For a point $p$, the selection status $S(p)$ is determined by:
   $$ S(p) = \begin{cases} \text{true} & \text{if } \|p - c\| \le r \\ \text{false} & \text{otherwise} \end{cases} $$
   In some variants, this is extended to smooth degrees of interest (DOI) where $S(p) \in [0, 1]$ [G].
3. **Operation Application**: Once selected, elements undergo an operation $Op$ (e.g., lock, delete, highlight) [G]. The state of the dataset is updated based on $Op(S(p))$ [G].
4. **Feedback**: The visual representation is updated to reflect the new state, either immediately (direct) or after a computation step (indirect) [G].

## How it works
### Lock Tool
The Lock Tool maintains a set $L$ of locked identifiers [S1]. Users add to $L$ via `Shift`+Click and remove via `Control`+Click [S1]. Rendering visibility is masked such that only points in $L$ are drawn [S1]. Double-clicking inverts the lock set [S1]. The brush radius $r$ is adjustable via the mouse wheel [S1].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

SHIFT = 0x01
CONTROL = 0x02

def draw(point):
    # Standard graphics API call to render the point
    pass

class LockTool:
    def __init__(self, all_points):
        self.all_points = all_points
        self.locked_set = set()
        self.brush_radius = 5.0

    def on_mouse_wheel(self, delta):
        self.brush_radius += delta * 0.5
        if self.brush_radius < 1.0:
            self.brush_radius = 1.0

    def on_mouse_down(self, x, y, modifiers):
        is_shift = bool(modifiers & SHIFT)
        is_ctrl = bool(modifiers & CONTROL)
        points_in_brush = self._get_points_in_radius(x, y, self.brush_radius)
        if is_shift:
            self.locked_set.update(points_in_brush)
        elif is_ctrl:
            self.locked_set -= points_in_brush

    def on_double_click(self, x, y):
        # Invert lock set [S1]
        self.locked_set = set(self.all_points) - self.locked_set

    def _get_points_in_radius(self, cx, cy, radius):
        # Project (cx, cy) to the view plane and find points within distance radius [G]
        return {p for p in self.all_points if self._euclidean_distance(p, (cx, cy)) <= radius}

    def _euclidean_distance(self, p, center):
        # Use 3D distance for world-space brushing [G]
        return math.sqrt((p.x - center[0])**2 + (p.y - center[1])**2 + (p.z - center[2])**2)

    def render(self):
        for point in self.all_points:
            if point in self.locked_set:
                draw(point)
```

### Interactive Feature Specification via Brushing
This technique defines complex data features by selecting subsets across multiple linked visualizations [S1]. It uses composite non-binary brushes to assign a continuous Degree of Interest (DOI) to every sample point [S1]. The system compiles interactive selections into a Feature Definition Language (FDL) structure, then computes the smooth DOI function $D(p) \in [0, 1]$ for every sample point [S1]. $D(p)=1$ indicates full interest and $D(p)=0$ indicates no interest [S1]. The exact mathematical formulation of the "smooth" range and logical combination is not specified in the sources [S1].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class FeatureCharacteristic:
    def __init__(self, attribute, smooth_range_func):
        self.attribute = attribute
        self.smooth_range_func = smooth_range_func  # Maps attribute value to [0, 1] [S1]

    def evaluate(self, value):
        return self.smooth_range_func(value)

class Feature:
    def __init__(self):
        self.characteristics = []

    def evaluate(self, data_point):
        # Combine characteristics logically (e.g., min for AND, max for OR)
        # Exact combination logic not specified in sources [G]
        result = 1.0
        for char in self.characteristics:
            val = char.evaluate(data_point[char.attribute])
            result = min(result, val)  # Standard smooth AND [G]
        return result

class FeatureSet:
    def __init__(self):
        self.features = []

    def evaluate(self, data_point):
        # Combine features in the set (e.g., max for OR)
        # Exact combination logic not specified in sources [G]
        max_interest = 0.0
        for feature in self.features:
            interest = feature.evaluate(data_point)
            if interest > max_interest:
                max_interest = interest
        return max_interest

class FDL:
    def __init__(self, filename):
        self.filename = filename
        self.feature_sets = []

    def get_doi(self, data_point):
        doi = 0.0
        for fs in self.feature_sets:
            val = fs.evaluate(data_point)
            if val > doi:
                doi = val
        return doi
```

## Subtopics

### [Lock Tool](13353-lock-tool.md)
The Lock Tool specifies data points immune to modification by the brush or dig tools, allowing users to protect specific data subsets during exploration. It maintains a lock set $L$ and updates it via modifier keys (Shift to add, Control to remove) and mouse wheel for radius adjustment. Choose it when preserving specific regions during iterative editing is required.

### [Interactive Feature Specification via Brushing](19538-interactive-feature-specification-via-brushing.md)
Interactive Feature Specification via Brushing uses multiple linked visualizations to define complex data features by selecting subsets across an n-dimensional domain. It solves the problem of intuitively identifying high-dimensional structures by allowing iterative refinement in one view while observing immediate effects in all linked views. Unlike binary selection methods, it employs composite non-binary brushes to assign a continuous degree of interest (DOI) to every sample point. Choose it for exploring high-dimensional simulation data.

### Direct Selection and Deletion
An approach where users instantly highlight all splats that intersect with the brush during selection, contrasting with indirect approaches that compute intersections after brushing [S1]. Selection/deletion brushes may be either circular (screen space) or spherical (world space) [S1]. Users may choose selections based on splat centers or their border [S1]. In case of circular brushes and splat-border intersection tests, an approximation checks whether the center of the brush circle is inside an ellipse that is enlarged by the radius of the brush [S1]. To remove deleted splats, all splats are sorted by their deletion flag, putting deleted splats towards the end of the buffer [S1]. Physical allocations at the buffer's end are unmapped and released in steps of the GPU's granularity [S1]. Using radix sort is not required; developers may implement this functionality with GPU-friendly stream compaction [S1].

### Color Pick-Up
A feature where the brush picks up color from the canvas at each sampling point and blends it with the current brush color, restoring the original brush color when the stroke is complete [S2, unofficial]. This automatically generates spatially-varying colors for painting strokes [S2, unofficial].

## Background
The direct selection method for splats addresses performance limitations in WebGL and VR environments where immediate feedback is critical [S1]. The specific variants described here, such as the Lock Tool and Interactive Feature Specification, are detailed in recent literature on Gaussian Splat editing and high-dimensional data exploration [S1]. The origin of brushing in visual analytics and its adaptation to volume rendering is not given in the sources [S1].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S2] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
