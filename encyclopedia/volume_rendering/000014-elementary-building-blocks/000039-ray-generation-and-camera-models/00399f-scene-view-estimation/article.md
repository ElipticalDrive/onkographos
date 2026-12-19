# Scene View Estimation

Also called: Estimate Scene View, Make Render Input

## Overview
Scene View Estimation automatically computes the camera position, orientation, and projection parameters required to render a 3D scene (such as a set of splats or volumes) into a target 2D image resolution [S1, unofficial]. It solves the problem of determining appropriate camera intrinsics and extrinsics without manual user input, ensuring the entire scene fits within the viewport [S1, unofficial]. It differs from sibling methods like [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md), which handle the mathematical conversion of coordinates, by providing the high-level geometric configuration (eye position, look-at target, and frustum bounds) derived from the scene's spatial extent [S1, unofficial].

## How it works
The method consists of two phases: first, computing the bounding volume of the scene to determine a center and radius; second, using these bounds to calculate the camera eye position and projection matrix [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `scene`: A data structure containing `sceneBounds` (initial bounds) and `splatSets` (a list of splat sets, each with its own bounds) [S1, unofficial].
- `width`, `height`: The target resolution of the rendered image in pixels [S1, unofficial].
- `frameIndex`: An integer identifier for the current frame [S1, unofficial].

**Outputs:**
- `input`: A configuration structure containing:
  - `view`: A view matrix (LookAt) [S1, unofficial].
  - `proj`: A projection matrix (Perspective) [S1, unofficial].
  - `cameraPosition`: The eye position vector [S1, unofficial].
  - `viewportWidth`, `viewportHeight`: The resolution [S1, unofficial].
  - `nearPlane`, `farPlane`: The clipping plane distances [S1, unofficial].
  - `frameIndex`: The frame identifier [S1, unofficial].
  - `settings`: A structure with `antialiasing` (bool) and `fastCulling` (bool) [S1, unofficial].

### Data Structures
The implementation relies on basic geometric primitives:
- **Vector3**: A 3D vector $(x, y, z)$ [G].
- **AABB (Axis-Aligned Bounding Box)**: Defined by a minimum corner $\mathbf{min}$ and maximum corner $\mathbf{max}$ [G].
- **Matrix4x4**: 4x4 transformation matrices for view and projection [G].

### Steps
1. **Initialize Bounds**: Set `bounds` to `scene.sceneBounds` [S1, unofficial].
2. **Merge Bounds**: Iterate through each set in `scene.splatSets` [S1, unofficial]. For each set, merge its bounds into `bounds` using the union operation:
   $$ \mathbf{bounds.min} = \min(\mathbf{bounds.min}, \mathbf{set.bounds.min}) $$
   $$ \mathbf{bounds.max} = \max(\mathbf{bounds.max}, \mathbf{set.bounds.max}) $$ [S1, unofficial].
3. **Validate Bounds**: Check if `bounds` is valid (i.e., $\mathbf{bounds.min} \le \mathbf{bounds.max}$ component-wise) [S1, unofficial].
   - If invalid, return a default view:
     - Center: $\{0, 0, 2.5\}$
     - Radius: $1.0$
   - If valid, compute:
     - Center: $\mathbf{c} = \text{ComputeAABBCenter}(\mathbf{bounds}) = \frac{\mathbf{bounds.min} + \mathbf{bounds.max}}{2}$
     - Radius: $r = \max(\text{ComputeAABBRadius}(\mathbf{bounds}), 0.5)$
     - Where $\text{ComputeAABBRadius}$ returns the distance from the center to the furthest corner:
       $$ r_{raw} = \max(|\mathbf{bounds.max.x} - c_x|, |\mathbf{bounds.max.y} - c_y|, |\mathbf{bounds.max.z} - c_z|) $$ [S1, unofficial].
4. **Calculate Distance**:
   $$ d = \max(r \times 2.5, 1.5) $$ [S1, unofficial].
5. **Set Eye Position**:
   $$ \mathbf{eye} = \{c_x, c_y, c_z - d\} $$ [S1, unofficial]. The camera is placed directly above the center along the negative Z-axis relative to the center [S1, unofficial].
6. **Set View Matrix**:
   $$ \text{input.view} = \text{LookAt}(\mathbf{eye}, \mathbf{c}, \{0, 1, 0\}) $$ [S1, unofficial]. The up vector is fixed at $\{0, 1, 0\}$ [S1, unofficial].
7. **Calculate Aspect Ratio**:
   $$ \text{aspect} = \frac{\text{width}}{\text{height}} $$ [S1, unofficial].
8. **Set Projection Parameters**:
   - Field of View (vertical): $1.0$ (units not specified in sources) [S1, unofficial].
   - Near Plane: $n = 0.01$ [S1, unofficial].
   - Far Plane: $f = \max(100.0, d + r \times 4.0)$ [S1, unofficial].
   $$ \text{input.proj} = \text{Perspective}(1.0, \text{aspect}, 0.01, f) $$ [S1, unofficial].
9. **Populate Input Structure**:
   - `input.cameraPosition` = $\mathbf{eye}$ [S1, unofficial].
   - `input.viewportWidth` = `width` [S1, unofficial].
   - `input.viewportHeight` = `height` [S1, unofficial].
   - `input.nearPlane` = $0.01$ [S1, unofficial].
   - `input.farPlane` = $f$ [S1, unofficial].
   - `input.frameIndex` = `frameIndex` [S1, unofficial].
   - `input.settings.antialiasing` = `true` [S1, unofficial].
   - `input.settings.fastCulling` = `true` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def EstimateSceneView(scene, width, height, frameIndex):
    bounds = scene.sceneBounds
    for splat_set in scene.splatSets:
        bounds = MergeBounds(bounds, splat_set.bounds)
        
    if not IsBoundsValid(bounds):
        center = Vector3(0.0, 0.0, 2.5)
        radius = 1.0
    else:
        center = ComputeAABBCenter(bounds)
        raw_radius = ComputeAABBRadius(bounds)
        radius = max(raw_radius, 0.5)
        
    distance = max(radius * 2.5, 1.5)
    eye = Vector3(center.x, center.y, center.z - distance)
    
    up_vector = Vector3(0.0, 1.0, 0.0)
    view_matrix = LookAt(eye, center, up_vector)
    
    aspect = width / height
    near_plane = 0.01
    far_plane = max(100.0, distance + radius * 4.0)
    fov_y = 1.0
    proj_matrix = Perspective(fov_y, aspect, near_plane, far_plane)
    
    return {
        "view": view_matrix, "proj": proj_matrix, "cameraPosition": eye,
        "viewportWidth": width, "viewportHeight": height,
        "nearPlane": near_plane, "farPlane": far_plane, "frameIndex": frameIndex,
        "settings": {"antialiasing": True, "fastCulling": True}
    }

class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x+other.x, self.y+other.y, self.z+other.z)
    def __sub__(self, other): return Vector3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vector3(self.x/s, self.y/s, self.z/s)
    def __abs__(self): return abs(self.x)
    def __neg__(self): return Vector3(-self.x, -self.y, -self.z)

class AABB:
    def __init__(self, min_c, max_c): self.min, self.max = min_c, max_c

def MergeBounds(b1, b2):
    return AABB(Vector3(min(b1.min.x, b2.min.x), min(b1.min.y, b2.min.y), min(b1.min.z, b2.min.z)),
                Vector3(max(b1.max.x, b2.max.x), max(b1.max.y, b2.max.y), max(b1.max.z, b2.max.z)))

def ComputeAABBCenter(aabb):
    return (aabb.min + aabb.max) / 2.0

def ComputeAABBRadius(aabb):
    c = ComputeAABBCenter(aabb)
    return max(abs(aabb.max.x - c.x), abs(aabb.max.y - c.y), abs(aabb.max.z - c.z))

def IsBoundsValid(aabb):
    return aabb.min.x <= aabb.max.x and aabb.min.y <= aabb.max.y and aabb.min.z <= aabb.max.z

def LookAt(eye, target, up):
    z = normalize(eye - target)
    x = normalize(cross(up, z))
    y = cross(z, x)
    return [[x.x, y.x, z.x, 0], [x.y, y.y, z.y, 0], [x.z, y.z, z.z, 0], [-dot(x, eye), -dot(y, eye), -dot(z, eye), 1]]

def Perspective(fov_y, aspect, near, far):
    f = 1.0 / tan(fov_y / 2.0)
    return [[f/aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far+near)/(near-far), -1], [0, 0, (2*far*near)/(near-far), 0]]

def normalize(v):
    l = (v.x**2 + v.y**2 + v.z**2)**0.5
    return Vector3(v.x/l, v.y/l, v.z/l)

def cross(a, b):
    return Vector3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)

def dot(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z
```

### Parameters and Edge Cases
- **Default View**: If the scene bounds are invalid (e.g., empty scene), a hardcoded default view is returned with center $\{0, 0, 2.5\}$ and radius $1.0$ [S1, unofficial].
- **Minimum Radius**: The radius is clamped to a minimum of $0.5$ to prevent division by zero or extremely tight frustums in small scenes [S1, unofficial].
- **Minimum Distance**: The camera distance is clamped to a minimum of $1.5$ to ensure the camera is not too close to the center [S1, unofficial].
- **Far Plane**: The far plane is dynamically calculated as $\max(100.0, d + 4r)$ to ensure the entire scene is visible, with a floor of $100.0$ [S1, unofficial].

## Subtopics

### [Depth Network](13169-depth-network.md)
The Depth Network is a component in sparse-view novel view synthesis systems that refines initial depth estimates to construct accurate 3D point clouds for rendering. It solves the problem of inaccurate depth estimation in sparse input scenarios, where traditional Multi-View Stereo (MVS) fails due to limited overlap and large baselines, and single-image estimation suffers from scaling/shifting ambiguity. It distinguishes itself from sibling methods like [Viewpoint Estimation via Sphere Classification](15364-viewpoint-estimation-via-sphere-classification.md) and [Batch Active View Selection](15787-batch-active-view-selection.md) by explicitly regressing geometric depth maps from image features rather than estimating camera poses or selecting views.

### [Viewpoint Estimation via Sphere Classification](15364-viewpoint-estimation-via-sphere-classification.md)
This method estimates the camera viewpoint (azimuth and elevation) of a rendered volume image by classifying the image into discrete regions on a viewing sphere, rather than regressing continuous angles. It differs from previous classification methods that divide azimuth and elevation domains independently by dividing the sphere uniformly using HEALPix, allowing loss evaluation via geodesic distance. It differs from regression methods, which fail to capture viewpoint ambiguity (e.g., similar rendered images for nearby viewpoints), by providing probabilities for each interval.

### [Batch Active View Selection](15787-batch-active-view-selection.md)
Batch Active View Selection selects a batch of $B$ candidate views to maximize the expected information gain for a scene representation, explicitly avoiding the selection of highly redundant or similar views. It employs a greedy optimization algorithm that yields a $1/e$-approximation of the optimal Fisher Information gain. The method is designed for active mapping scenarios where an agent plans a trajectory to acquire new training data, rather than for static dataset subsampling.

### MG + (Geodesic Bin & Delta Mode)
A viewpoint estimation method that predicts the viewpoint label first by classification, then estimates the viewpoint residual by regression, and finally combines the viewpoint label and residual to obtain the final viewpoint [S2]. It uses a K-means dictionary of size $K=24$ and a geodesic distance importance weight $\alpha=10$ [S2]. Unlike the VGGNet (UD+GS) model which uses a single network, MG+ uses a two-stage process (classification then regression) [S2]. The authors modified MG+ to be category-specific rather than category-independent, as category-specific networks proved better in previous experiments [S2].

### AlexNet (SD+GS)
A viewpoint estimation method based on AlexNet [S2]. In the specific experiment described, it ignores the camera-lit angle and only cares about azimuth and elevation [S2]. The authors' VGGNet (UD+GS) model achieves better classification accuracy than AlexNet (SD+GS) across all tested categories and angle tolerances (2° to 15°) [S2].

## Operating characteristics
- **Time Complexity**: The bounding box computation is linear with respect to the number of splat sets $N$, i.e., $O(N)$ [G]. The matrix calculations are constant time $O(1)$ [G].
- **Memory Complexity**: $O(1)$ auxiliary memory, as it only stores the bounds and a few vectors [G].
- **Strengths**: Simple, deterministic, and fast. It guarantees the entire scene is visible within the frustum [G].
- **Limitations**: It does not consider the content of the scene (e.g., salient objects) or the desired aesthetic framing [G]. It assumes a fixed up vector and camera orientation relative to the scene center [S1, unofficial].
- **When to use**: When automatic camera setup is needed for visualization or when manual camera placement is not feasible [G].
- **When not to use**: When specific artistic framing or focus on particular scene elements is required [G].

## Background
The method originates from the DirectXSplat implementation [S1, unofficial]. The geometric principles of bounding box merging and frustum calculation are standard in computer graphics [G]. The specific parameters (e.g., distance multiplier 2.5, radius clamp 0.5) are empirical choices to ensure robustness across various scene scales [G].

## Sources
[S1] pbkx/DirectXSplat, https://github.com/pbkx/DirectXSplat, fetched 2026-10-27 (unofficial)
[S2] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
