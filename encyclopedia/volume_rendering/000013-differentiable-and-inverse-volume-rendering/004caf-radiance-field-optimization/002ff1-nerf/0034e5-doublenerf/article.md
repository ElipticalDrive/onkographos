# DoubleNeRF

Also called: Double NERF

## Overview
DoubleNeRF is a modified NeRF framework that represents a dynamic scene as a superposition of two or more neural radiance fields, specifically separating a static background scene and a moving object with a static shape [S1]. It solves the problem of synthesizing photorealistic dynamic image sequences by assuming that the surface brightness and reflections of the moving object are independent from the location of the object with respect to the background scene [S1]. Unlike [D-NeRF](dnerf.md) which uses time as an additional input and maps canonical space to a deformed scene, DoubleNeRF uses a superposition of two static fields for a static shape moving object [S1]. Unlike [NeRF++](6198-nerf.md) which separates a scene using a sphere (inside foreground, outside background), DoubleNeRF separates by semantic content (background vs dynamic object) without a spherical boundary constraint [S1].

## How it works
**Inputs:**
1. A set of oriented images $A_b$ for the background scene, which does not include images of the dynamic object [S1].
2. A set of oriented images $A_o$ for the dynamic object [S1].
3. The transformation parameters (rotation $R_{bo}$ and translation $T_{bo}$) defining the object's pose relative to the background scene coordinate system [S1].

**Outputs:**
1. A background neural radiance field $n_b$ [S1].
2. An object neural radiance field $n_o$ [S1].
3. The resulting dynamic radiance field $n_d$ [S1].

**Data Structures:**
The method uses two neural radiance fields, $n_b$ and $n_o$ [S1]. Exact network architectures, field sizes, and bit packing are not given in the sources.
* $n_b$: Takes scene coordinates $(x, y, z)$ and viewing direction $(\Theta, \phi)$ as input. Outputs color and volume density for the background [S1].
* $n_o$: Takes object coordinates $(x'_o, y'_o, z'_o)$ and viewing direction $(\Theta, \phi)$ as input. Outputs color, volume density, and an additional transparency component $\alpha$ representing the transparency of the scene at point $(x, y, z)$ [S1].

**Coordinate Systems:**
* **Background Scene Coordinate System ($O_b X_b Y_b Z_b$):**
  * Origin: Center of mass of the scene 3D model on the ground level [S1].
  * $X_b$ axis: Directed collinear to the projection of the optical axis of the first camera in the set $A_b$ [S1].
  * $Z_b$ axis: Normal to the surface of the ground [S1].
  * $Y_b$ axis: Complements the coordinate system to right-handed [S1].
* **Object Coordinate System ($O_o X_o Y_o Z_o$):**
  * Origin: Located on the projection of the center mass to the ground plane [S1].
  * $X_o$ axis: Directed toward the positive direction of the construction axis of the object (e.g., toward the forward motion of the car) [S1].
  * $Z_o$ axis: Normal to the surface of the ground [S1].
  * $Y_o$ axis: Complements the coordinate system to right-handed [S1].

**Steps:**
1. Estimate the neural radiance field of the background scene $n_b$ using the set of oriented images $A_b$ [S1].
2. Estimate the neural radiance field of the dynamic object $n_o$ using the set of oriented images $A_o$ [S1].
3. Modify the object radiance field model to predict an additional transparency component $\alpha$, representing the transparency of the scene at point $(x, y, z)$ [S1].
4. Apply a density constraint ensuring that for any point in $n_o$ not located on the object, the volume density is equal to $0$ [S1].
5. Compute the resulting dynamic radiance field $n_d$ by summing the background field and the transformed object field [S1].

**Formulas:**
The resulting dynamic radiance field $n_d$ is the sum of the background field $n_b$ and the object field $n_o$, where object coordinates are transformed from the scene coordinate system [S1]:

$$ n_d(x, y, z, \Theta, \phi) = n_b(x, y, z, \Theta, \phi) + n_o(x'_o, y'_o, z'_o, \Theta, \phi) $$

Object coordinates $X'_o$ are transformed from scene coordinates $X_o$ using a rotation matrix $R_{bo}$ and translation $T_{bo}$ [S1]:

$$ X_o = [x_o, y_o, z_o]^T $$
$$ X'_o = R_{bo} \cdot X_o + T_{bo} $$

Where:
* $X_o$ is the position vector in the background scene coordinate system [S1].
* $X'_o$ is the position vector in the object coordinate system [S1].
* $R_{bo}$ is the rotation matrix defining the transformation from the background scene coordinate system to the object coordinate system [S1].
* $T_{bo}$ is the translation vector from $O_b X_b Y_b Z_b$ to $O_o X_o Y_o Z_o$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def double_nerf_render(scene_point, view_direction, background_model, object_model, R_bo, T_bo):
    """
    Renders a point in a dynamic scene using DoubleNeRF.
    
    Args:
        scene_point: Tuple (x, y, z) in background coordinate system.
        view_direction: Tuple (theta, phi) viewing direction.
        background_model: Function n_b(x, y, z, theta, phi) returning (color, density).
        object_model: Function n_o(x', y', z', theta, phi) returning (color, density, alpha).
        R_bo: List of 3 lists representing the 3x3 rotation matrix.
        T_bo: List of 3 elements representing the translation vector.
        
    Returns:
        Tuple (total_color, total_density) for the dynamic scene at the given point.
    """
    # 1. Evaluate background field n_b
    bg_color, bg_density = background_model(scene_point, view_direction)
    
    # 2. Transform scene coordinates to object coordinates: X'_o = R_bo * X_o + T_bo
    ox = R_bo[0][0]*scene_point[0] + R_bo[0][1]*scene_point[1] + R_bo[0][2]*scene_point[2] + T_bo[0]
    oy = R_bo[1][0]*scene_point[0] + R_bo[1][1]*scene_point[1] + R_bo[1][2]*scene_point[2] + T_bo[1]
    oz = R_bo[2][0]*scene_point[0] + R_bo[2][1]*scene_point[1] + R_bo[2][2]*scene_point[2] + T_bo[2]
    object_point = (ox, oy, oz)
    
    # 3. Evaluate object field n_o
    obj_color, obj_density, obj_alpha = object_model(object_point, view_direction)
    
    # 4. Superposition: n_d = n_b + n_o
    total_color = bg_color + obj_color
    total_density = bg_density + obj_density
    
    return total_color, total_density
```

**Parameters:**
* **Training Data:** Background images $A_b$ (no dynamic object) and Object images $A_o$ [S1].
* **Implementation:** TensorFlow [S1].
* **Evaluation Metrics:** PSNR, SSIM, LPIPs, and FID [S1].

**Edge Cases and Pitfalls:**
* **Object Density Constraint:** The object field $n_o$ must enforce zero volume density for points not on the object [S1].
* **Independence Assumption:** The method assumes surface brightness and reflections of the moving object are independent of the background [S1].

## Subtopics

### Dyn-NeRF / STaR
A dual-branch NeRF architecture that segregates moving objects from a static background to prevent training conflicts and blurry outputs in predominantly static scenes [S2]. It initializes two separate branches: a static branch for non-moving topography consistent across videos, and a dynamic branch for dynamic objects [S2]. It generates masks using pre-existing semantic and motion segmentation methods to exclude dynamic pixels from the static branch training process [S2]. It applies self-supervised regularization to account for temporal variations, enabling the dynamic field to learn as necessary [S2].

## Operating characteristics
* **Time and Memory Complexity:** Not given in the sources.
* **Measured Performance:** Evaluated on the SematicVoxels dataset using city scenes as background and cars as foreground dynamic objects [S1]. The results demonstrate that DoubleNeRF achieves and surpasses the state of the art in dynamic scene synthesis [S1].
* **Scaling:** Not given in the sources.
* **Strengths:** Effective for synthesizing photorealistic dynamic image sequences and videos; separates static and dynamic components to avoid training conflicts; does not require spherical boundary constraints like NeRF++ [S1].
* **Limitations:** Assumes independence of object brightness and reflections from the background; requires separate datasets for background and object; limited to objects with static shapes [S1].
* **When to use:** When rendering dynamic scenes with static-shaped objects moving against a static background, and when separate clean images of the background and object are available [S1].
* **When not to use:** When the object undergoes non-rigid deformation (use D-NeRF instead) or when lighting interactions between object and background are significant [S1].

## Background
DoubleNeRF was proposed in a paper published in the ISPRS Archives in 2023 [S1]. It builds on the original NeRF model [S1]. The method was implemented using the TensorFlow library and evaluated on the SematicVoxels dataset [S1].

## Sources
[S1] DOUBLE NERF: REPRESENTING DYNAMIC SCENES AS NEURAL RADIANCE FIELDS, https://doi.org/10.5194/isprs-archives-xlviii-2-w3-2023-115-2023, fetched 2026-10-27
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
