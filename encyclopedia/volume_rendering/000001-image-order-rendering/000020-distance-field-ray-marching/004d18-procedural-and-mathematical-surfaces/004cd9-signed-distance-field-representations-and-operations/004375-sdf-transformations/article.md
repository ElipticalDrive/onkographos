# SDF Transformations

Also called: Arbitrary Direction Mirroring, Reflection Transformation, SDF Composition, SDF Mirroring, SDF Modifiers

## Overview
SDF Transformations modify the spatial domain of a Signed Distance Field (SDF) primitive by applying geometric operations to the query point $\mathbf{p}$ before evaluation, enabling complex procedural geometry such as repetition, deformation, and dynamic animation without mesh processing [S1, unofficial][S2, unofficial]. It sets itself apart from [SDF Primitive Definitions](1578-sdf-primitive-definitions.md) by focusing on the manipulation of the input coordinate space rather than the analytical distance formula itself [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Query point $\mathbf{p}$ (typically in world space), transformation parameters (e.g., spacing, twist function), and optionally time $t$ for dynamic variations [G].
*   **Output:** Transformed point $\mathbf{p}'$ used to evaluate the base SDF, or the final distance value $d = \text{SDF}_{\text{base}}(\mathbf{p}')$ [G].

**Data Structures:**
No persistent data structures are required, as the transformation is computed on-the-fly per ray march step [G].

**Steps:**
1.  **Identify Transformation Type:** Determine if the operation is static (mirroring, repetition, deformation) or dynamic (time-varying) [S1, unofficial][S2, unofficial][S3].
2.  **Apply Coordinate Mapping:** Transform the query point $\mathbf{p}$ into the transformed space $\mathbf{p}'$ using the specific transformation function $T(\mathbf{p})$ [S1, unofficial][S2, unofficial].
    *   For **Mirroring**: Reflect coordinates across a normalized direction [S1, unofficial].
    *   For **Repetition (Tiling)**: Apply modular arithmetic to create a periodic grid [S1, unofficial].
    *   For **Deformation**: Apply a coordinate warping function [S2, unofficial].
    *   For **Dynamic Operators**: Apply an additional transformation to the position on the ray at each iteration of the ray marching algorithm [S3].
3.  **Evaluate Base SDF:** Compute the distance $d$ using the base primitive's SDF function with the transformed point: $d = \text{SDF}_{\text{base}}(\mathbf{p}')$ [S1, unofficial][S2, unofficial].
4.  **Return Distance:** Return $d$ to the ray marching loop [G].

**Formulas:**
*   **Mirroring:**
    $$ \mathbf{p}' = \mathbf{p} - 2.0 \cdot \mathbf{dir} \cdot \max(\mathbf{p} \cdot \mathbf{dir}, 0.0) $$
    Where $\mathbf{dir}$ is a normalized direction vector [S1, unofficial].
*   **Repetition (Tiling):**
    $$ \mathbf{p}' = \text{mod}(\mathbf{p} + \mathbf{s}/2.0, \mathbf{s}) - \mathbf{s}/2.0 $$
    Where $\mathbf{s}$ is the spacing vector [S1, unofficial].
*   **Deformation:**
    $$ \mathbf{p}' = \text{twist}(\mathbf{p}) $$
    Where `twist` is a custom coordinate mapping function [S2, unofficial].
*   **Dynamic Transformation:**
    The position on the ray is transformed at each iteration to preserve the correct form of the SDF [S3]. The Holistic Scene Dynamics Function is defined as $f_{\text{HSD}}: D \times t \rightarrow V$, where $D$ is object input data, $t$ is simulation time, and $V$ is the dynamics variation [S3].

**Parameters:**
*   **Spacing ($\mathbf{s}$):** Vector defining the tile dimensions [S1, unofficial].
*   **Twist Function:** Coordinate warping function for deformation [S2, unofficial].
*   **Time ($t$):** Float for dynamic animations, updated per frame [S3].

**Edge Cases and Pitfalls:**
*   **Lipschitz Condition:** Transformations must preserve the Lipschitz constant of 1 to ensure the distance value remains a safe lower bound for sphere tracing [G].
*   **Mirroring Artifacts:** Mirroring works best when perpendicular to the shape's edge; otherwise, concave edges may break the interior distance field [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, v): return Vec3(self.x + v.x, self.y + v.y, self.z + v.z)
    def __sub__(self, v): return Vec3(self.x - v.x, self.y - v.y, self.z - v.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vec3(self.x / s, self.y / s, self.z / s)
    def dot(self, v): return self.x * v.x + self.y * v.y + self.z * v.z
    def mod(self, s): return Vec3(self.x % s.x, self.y % s.y, self.z % s.z)

class Mat4:
    def __init__(self, vals): self.m = vals # 16 floats representing row-major 4x4 matrix
    def transform(self, p):
        x, y, z = p.x, p.y, p.z
        return Vec3(
            self.m[0]*x + self.m[4]*y + self.m[8]*z + self.m[12],
            self.m[1]*x + self.m[5]*y + self.m[9]*z + self.m[13],
            self.m[2]*x + self.m[6]*y + self.m[10]*z + self.m[14]
        )

def sdf_transformations(p, primitive_func, transform_type, params):
    """
    Applies SDF transformations to a query point.
    
    Args:
        p: Vec3, query point in world space.
        primitive_func: function, base SDF function (e.g., sphere, box).
        transform_type: str, 'mirroring', 'repetition', 'deformation', or 'dynamic'.
        params: dict, transformation parameters.
        
    Returns:
        float, signed distance to the transformed surface.
    """
    p_prime = p
    
    if transform_type == 'mirroring':
        dir_vec = params.get('direction', Vec3(0.0, 1.0, 0.0))
        # Mirror across normalized direction: p - 2*dir*max(dot(p, dir), 0)
        dot_val = p.dot(dir_vec)
        p_prime = p - (dir_vec * 2.0) * max(dot_val, 0.0)
        
    elif transform_type == 'repetition':
        spacing = params.get('spacing', Vec3(1.0, 1.0, 1.0))
        # Apply tiling transformation: mod(p + s/2, s) - s/2
        p_prime = (p + spacing / 2.0).mod(spacing) - spacing / 2.0
        
    elif transform_type == 'deformation':
        # Apply twist deformation: rotate x,y based on z
        twist_angle = params.get('twist_angle', 0.0)
        z = p.z
        angle = z * twist_angle
        c = math.cos(angle)
        s = math.sin(angle)
        p_prime = Vec3(p.x * c - p.y * s, p.x * s + p.y * c, z)
        
    elif transform_type == 'dynamic':
        # Dynamic Operators require additional processing pass
        # 1. Calculate grid cell vector independently from Instancing operator
        grid_size = params.get('grid_size', 1.0)
        grid_cell = p / grid_size
        
        # 2. Apply HSD function to get transformation matrix
        # HSD: f_HSD(D, t) -> V. Implementation details not specified in sources [G]
        time = params.get('time', 0.0)
        object_id = params.get('object_id', 0)
        # transformation_matrix = hsd_function(grid_cell, time, object_id)
        transformation_matrix = Mat4([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]) # Identity fallback
        
        # 3. Apply transformation to ray position at each iteration
        p_prime = transformation_matrix.transform(p)
        
    # Evaluate base primitive with transformed point
    distance = primitive_func(p_prime)
    
    return distance
```

## Subtopics

### Dynamic Operators
An extension to the Global operators collection that applies unique affine transformations and material animations to 3D objects using the Holistic Scene Dynamics Function [S3]. Unlike original Global operators which used the Instancing operator's output as input, Dynamic Operators calculate the grid cell vector independently and transform the ray before the Instancing operator [S3]. This preserves the correct form of the SDF by applying an additional transformation to the position on the ray from the camera to an SDF component at each iteration of the ray marching algorithm [S3].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ray march step, as transformations are simple arithmetic or matrix operations [G].
*   **Memory Complexity:** $O(1)$, as no scene data structures are stored; only shader code and parameters [G].
*   **Limitations:** Transformations must preserve the Lipschitz condition to avoid tunneling; complex deformations may require smaller step sizes or adaptive marching [G].

## Background
SDF Transformations are a core technique in procedural ray marching, using `mod` for repetition and coordinate manipulation for deformation, standard in GLSL shader programming [S1, unofficial][S2, unofficial]. Dynamic Operators were introduced in the context of the Holistic UOI rendering pipeline to address the need for dynamic, unlimited object instancing with unique variations [S3].

## Sources
[S1] Signed Distance Fields - by Xor - GM Shaders, https://mini.gmshaders.com/p/sdf, fetched 2026-10-27 (unofficial)
[S2] ray marching vs ray tracing, https://tutorials.tektite.studio/ray-marching/ray-marching-vs-ray-tracing/, fetched 2026-10-27 (unofficial)
[S3] Real-time visualization of Dynamic Unlimited Objects Instancing, https://doi.org/10.24132/csrn.2018.2802.4, fetched 2026-10-26
