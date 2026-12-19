# Object Insertion and Shadow Casting

Also called: Object Insertion, Object Insertion and Shadow Casting in UrbanIR, UrbanIR Object Insertion

## Overview
Object Insertion and Shadow Casting is a hybrid rendering strategy for compositing virtual 3D objects into scenes [S1]. It solves the problem of physically plausible integration by simultaneously casting object shadows into the scene and scene shadows onto the object [S1]. Unlike similar approaches, this method is visibility-aware, enabling rendering effects when an object enters into a shadow [S1].

## How it works
The method assumes a pre-existing volume-rendered scene representation and a virtual 3D object defined by a mesh [S1].

**Inputs:**
*   Camera ray $r$ originating from the camera [S1].
*   Virtual object mesh geometry [S1].
*   Volume-rendered scene depth [S1].
*   Light source direction [S1].

**Outputs:**
*   Composited albedo $A(r)$ [S1].
*   Composited normal $N(r)$ [S1].
*   Composited depth $D(r)$ [S1].
*   Visibility factor $V(r)$ for shading [S1].

**Data Structures:**
*   Ray $r$: Origin $\mathbf{o}$, direction $\mathbf{d}$ [G].
*   Intersection result: Distance $t$, hit point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
*   Object attributes: Albedo $A_{obj}$, Normal $N_{obj}$, Depth $D_{obj}$ (distance from camera) [G].

**Steps:**
1.  Cast rays from the camera and estimate ray-mesh intersections for the inserted object [S1].
2.  Check if the ray hits the mesh and if the intersection distance is shorter than the volume rendering depth [S1].
3.  If the condition is met, replace the scene albedo $A(r)$, normal $N(r)$, and depth $D(r)$ with the object attributes [S1].
4.  Otherwise, retain the volume-rendered scene attributes [G].
5.  In the shadow pass, calculate visibility from the surface point to the light source [S1].
6.  Estimate the ray-mesh intersection for the shadow tracing rays [S1].
7.  If the shadow ray hits the mesh (indicating occlusion by the object), update the visibility $V(r) = 0$ [S1].
8.  Apply shading using the updated $A(r)$, $N(r)$, and $V(r)$ to render images with virtual objects [S1].

**Formulas:**
The attribute replacement follows a conditional depth test:
$$
\begin{aligned}
\text{if } t_{obj} < D_{vol}(r): \quad & A(r) = A_{obj}, \quad N(r) = N_{obj}, \quad D(r) = t_{obj} \\
\text{else:} \quad & A(r) = A_{vol}(r), \quad N(r) = N_{vol}(r), \quad D(r) = D_{vol}(r)
\end{aligned}
$$
Visibility is updated based on shadow ray occlusion:
$$ V(r) = \begin{cases} 0 & \text{if shadow ray hits object mesh} \\ 1 & \text{otherwise} \end{cases} $$
Visibility from surface points to the light source is calculated using the source's Eq. 5 [S1].

**Parameters:**
Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Comparing $t_{obj}$ and $D_{vol}(r)$ requires care to avoid incorrect occlusion when distances are nearly equal [G].
*   **Self-Shadowing vs Scene Shadows:** The shadow pass explicitly checks for intersections with the object mesh to handle self-shadowing and object occlusion [S1]. The method mentions casting scene shadows on the object, but the algorithmic steps only detail the object mesh intersection check for $V(r)$ [S1].
*   **Visibility Awareness:** The method updates visibility based on the object's presence, allowing it to correctly enter existing scene shadows [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def object_insertion_and_shadow_casting(camera_ray, object_mesh, volume_depth, light_direction):
    """
    Renders a virtual object into a volume-rendered scene with correct shadowing.
    """
    # Step 1: Object Insertion Pass
    # Cast rays from the camera and estimate ray-mesh intersections for the inserted object [S1]
    hit, distance, albedo_obj, normal_obj = trace_mesh(camera_ray, object_mesh)
    
    # Step 2 & 3: Depth comparison and attribute replacement [S1]
    if hit and distance < volume_depth:
        A_r = albedo_obj
        N_r = normal_obj
        D_r = distance
        surface_point = camera_ray.origin + camera_ray.direction * distance
    else:
        # Retain volume-rendered attributes [G]
        A_r = volume_albedo
        N_r = volume_normal
        D_r = volume_depth
        surface_point = camera_ray.origin + camera_ray.direction * volume_depth
        
    # Step 5 & 6: Shadow Pass - calculate visibility and estimate ray-mesh intersection [S1]
    shadow_ray = Ray(origin=surface_point, direction=light_direction)
    shadow_hit, _, _, _ = trace_mesh(shadow_ray, object_mesh)
    
    # Step 7: Update visibility if occluded by object mesh [S1]
    if shadow_hit:
        V_r = 0.0
    else:
        V_r = 1.0
        
    # Step 8: Shading - apply shading using updated attributes [S1]
    # Final color computation depends on the specific shading model [G]
    return A_r, N_r, D_r, V_r

def trace_mesh(ray, mesh):
    """Standard ray-mesh intersection test [G]"""
    # Returns (hit: bool, distance: float, albedo: vec3, normal: vec3)
    # Iterates over mesh primitives to find the closest intersection [G]
    ... # Implementation details for intersection traversal are standard [G]
```

## Subtopics

### [Differentiable Object Insertion](19344-differentiable-object-insertion.md)
Differentiable Object Insertion composites a virtual 3D object with known geometry and material into a real-world image, ensuring the object is illuminated by estimated scene lighting and casts physically plausible shadows on the background. It distinguishes itself from standard compositing by rendering both the foreground object's appearance and the background's shadow map as differentiable operations, allowing gradients from the final composited image to backpropagate to the underlying lighting parameters. This enables the joint optimization of lighting estimation and object insertion for augmented reality applications.

## Operating characteristics
*   **Time Complexity:** Depends on the cost of ray-mesh intersection tests for both the camera ray and the shadow ray per pixel [S1].
*   **Memory Complexity:** Requires storing the object mesh and the volume-rendered scene attributes (depth, albedo, normal) for each pixel [S1].
*   **Strengths:** Provides physically plausible shadows for inserted objects, including self-shadowing and interaction with scene lighting [S1]. It is visibility-aware, handling cases where objects enter existing shadows [S1].
*   **Limitations:** Relies on accurate estimation of ray-mesh intersections [S1].
*   **When to use:** Not given in the sources.

## Background
The method originates from the UrbanIR framework for large-scale urban scene inverse rendering from a single video [S1]. It was developed to enhance realism by ensuring correct shadow casting between inserted objects and the scene [S1]. The approach builds on hybrid rendering strategies and ray-mesh intersection techniques [S1].

## Sources
[S1] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
