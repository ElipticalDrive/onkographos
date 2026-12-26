# Frustum Creation and View Culling

Also called: CheckFrustomView, FrustumFromCamera

## Overview
This method constructs the six planes of a perspective view frustum from camera parameters and performs a strict containment test to determine if an object is visible [S1, unofficial]. It differs from hierarchical culling methods by operating on individual object bounding volumes without acceleration structures [G].

## How it works
**Inputs:**
- Camera position ($P$) as a 3D vector [G].
- Camera orientation vectors: front ($\mathbf{f}$), right ($\mathbf{r}$), and up ($\mathbf{u}$) [G].
- Near plane distance ($d_{\text{near}}$) [S1, unofficial].
- Far plane distance ($d_{\text{far}}$) [S1, unofficial].
- Vertical field of view in degrees ($\theta$) [S1, unofficial].
- Aspect ratio ($a$) [S1, unofficial].
- Object translation ($C$) [S1, unofficial].

**Outputs:**
- Boolean: `true` if the object is strictly inside the frustum, `false` otherwise [S1, unofficial].

**Data Structures:**
- **Plane:** Defined by a point $Q$ and a normal vector $\mathbf{n}$ [G]. The plane equation is $(X - Q) \cdot \mathbf{n} = 0$ [G]. For culling, the normal points into the frustum [G].

**Steps:**

1.  **Calculate Frustum Extents at Far Plane:** Compute the half-height and half-width of the frustum at the far plane distance [S1, unofficial].
    $$ h_{\text{far}} = d_{\text{far}} \cdot \tan\left(\frac{\theta}{2}\right) $$
    $$ w_{\text{far}} = h_{\text{far}} \cdot a $$

2.  **Construct the Six Planes:** The frustum is defined by six planes [S1, unofficial].
    -   **Near Plane:** Point $Q_{\text{near}} = P + d_{\text{near}} \cdot \mathbf{f}$, Normal $\mathbf{n}_{\text{near}} = \mathbf{f}$ [S1, unofficial].
    -   **Far Plane:** Point $Q_{\text{far}} = P + d_{\text{far}} \cdot \mathbf{f}$, Normal $\mathbf{n}_{\text{far}} = -\mathbf{f}$ [S1, unofficial].
    -   **Right Plane:** Point $Q_{\text{right}} = P$, Normal $\mathbf{n}_{\text{right}} = (d_{\text{far}} \cdot \mathbf{f} - w_{\text{far}} \cdot \mathbf{r}) \times \mathbf{u}$ [S1, unofficial].
    -   **Left Plane:** Point $Q_{\text{left}} = P$, Normal $\mathbf{n}_{\text{left}} = \mathbf{u} \times (d_{\text{far}} \cdot \mathbf{f} + w_{\text{far}} \cdot \mathbf{r})$ [S1, unofficial].
    -   **Top Plane:** Point $Q_{\text{top}} = P$, Normal $\mathbf{n}_{\text{top}} = \mathbf{r} \times (d_{\text{far}} \cdot \mathbf{f} - h_{\text{far}} \cdot \mathbf{u})$ [S1, unofficial].
    -   **Bottom Plane:** Point $Q_{\text{bot}} = P$, Normal $\mathbf{n}_{\text{bot}} = (d_{\text{far}} \cdot \mathbf{f} + h_{\text{far}} \cdot \mathbf{u}) \times \mathbf{r}$ [S1, unofficial].

3.  **Perform Containment Test:** For each plane $i$, calculate the signed distance from the object's translation $C$ to the plane: $d_i = (C - Q_i) \cdot \mathbf{n}_i$ [S1, unofficial]. The object is strictly inside the frustum if and only if $d_i > 0$ for all six planes [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List

class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def add(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def sub(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def scale(self, s):
        return Vector3(self.x * s, self.y * s, self.z * s)

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other):
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x
        )

class Plane:
    def __init__(self, point: Vector3, normal: Vector3):
        self.point = point
        self.normal = normal

    def distance_from_point(self, p: Vector3) -> float:
        return (p.sub(self.point)).dot(self.normal)

def create_frustum_planes(position: Vector3, front: Vector3, right: Vector3, up: Vector3, 
                          near: float, far: float, fov_deg: float, aspect: float) -> List[Plane]:
    fov_rad = math.radians(fov_deg)
    
    half_v_side = far * math.tan(fov_rad / 2.0)
    half_h_side = half_v_side * aspect
    
    front_mult_far = front.scale(far)
    
    planes = []
    
    near_point = position.add(front.scale(near))
    planes.append(Plane(near_point, front))
    
    far_point = position.add(front_mult_far)
    planes.append(Plane(far_point, front.scale(-1)))
    
    vec_right_far = front_mult_far.sub(right.scale(half_h_side))
    planes.append(Plane(position, vec_right_far.cross(up)))
    
    vec_left_far = front_mult_far.add(right.scale(half_h_side))
    planes.append(Plane(position, up.cross(vec_left_far)))
    
    vec_top_far = front_mult_far.sub(up.scale(half_v_side))
    planes.append(Plane(position, right.cross(vec_top_far)))
    
    vec_bot_far = front_mult_far.add(up.scale(half_v_side))
    planes.append(Plane(position, vec_bot_far.cross(right)))
    
    return planes

def is_object_in_frustum(planes: List[Plane], object_translation: Vector3) -> bool:
    for plane in planes:
        if plane.distance_from_point(object_translation) <= 0:
            return False
    return True
```

**Parameters:**
- `fov_deg`: Vertical field of view in degrees. Default 60 [S1, unofficial].
- `aspect`: Aspect ratio. Default 1.77 [S1, unofficial].
- `near`: Near plane distance. Default 0.1 [S1, unofficial].
- `far`: Far plane distance. Default 200 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point errors may cause objects exactly on the boundary to be culled if the inequality is not handled consistently [G]. The source uses strict `> 0` [S1, unofficial].
- **Zero FOV:** If FOV is 0, `tan(0)` is 0, resulting in a degenerate frustum with no volume [G].

## Subtopics

### Frustum Geometry Construction
This variant constructs geometric faces (planes) defining the view frustum for potential culling or collision checks [S1, unofficial]. It sets itself apart by emphasizing the geometric derivation of the normals via cross products of the view direction and the far-plane edges, rather than extracting planes from a projection matrix [G]. It is chosen when explicit control over plane orientation is required for custom culling logic or when the projection matrix is not readily available [G]. It links to [Frustum Culling](8463-frustum-culling.md).

## Operating characteristics
- **Time Complexity:** $O(1)$ per object [G].
- **Memory Complexity:** $O(1)$ auxiliary space for plane storage [G].
- **Performance:** Extremely fast, suitable for per-object culling in real-time engines [G].
- **Strengths:** Simple to implement, no preprocessing required [G].
- **Limitations:** Does not account for occlusion [G].
- **When to use:** As a first-pass culling step before more expensive visibility checks [G].
- **When not to use:** When occlusion is significant and needs to be resolved [G].

## Background
This method is derived from standard computer graphics techniques for view frustum culling [G]. The specific implementation details, including the plane construction via cross products and the strict inequality check, are documented in the VoxelCoreEngine source code [S1, unofficial]. It is a fundamental technique used in virtually all 3D rendering pipelines, including those for volume rendering, to reduce the number of objects processed by the GPU [G].

## Sources
[S1] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
