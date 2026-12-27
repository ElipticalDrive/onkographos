# Uniform Update for Lighting and Camera

## Overview
This method computes and sets shader uniforms for up to 4 lights, eye position, and eye look direction in object space for volume rendering actors [S1, unofficial]. It ensures that lighting calculations and view-dependent effects (such as specular highlights or anisotropic scattering) are evaluated correctly relative to the volume's local coordinate system, regardless of the actor's world transform [S1, unofficial]. It differs from static lighting setups by dynamically updating these uniforms every frame to account for camera movement and light animation [S1, unofficial].

## How it works
**Inputs:**
- A reference to the rendering actor (`Actor* actor`) [S1, unofficial].
- A reference to the camera (`Camera* camera`) [S1, unofficial].
- A reference to the shader program (`Shader* shader`) [S1, unofficial].
- The actor's world transformation matrix [S1, unofficial].
- The camera's modeling matrix [S1, unofficial].

**Outputs:**
- Shader uniforms: `light_position` (array of 4 `fvec3`), `light_enable` (array of 4 `int`), `eye_position` (`fvec3`), and `eye_look` (`fvec3`) [S1, unofficial].

**Data Structures:**
- `inv_mat`: A 4x4 floating-point matrix (`fmat4`) storing the inverse of the actor's world matrix [S1, unofficial].
- `light_position`: An array of 4 3D vectors (`fvec3`) [S1, unofficial].
- `light_enable`: An array of 4 integers (`int`) acting as boolean flags [S1, unofficial].

**Steps:**
1.  **Compute Inverse World Matrix:**
    If the actor has a transform, compute the inverse of its world matrix:
    $$ \text{inv\_mat} = (\text{fmat4})\text{actor} \rightarrow \text{transform}() \rightarrow \text{worldMatrix}().\text{getInverse}() $$
    If no transform exists, `inv_mat` is the identity matrix [S1, unofficial].

2.  **Update Light Uniforms:**
    Check if the shader contains uniforms named `light_position` and `light_enable` [S1, unofficial].
    Initialize `light_enable` array to `{0, 0, 0, 0}` and `light_position` array [S1, unofficial].
    Iterate $i$ from 0 to 3:
    -   Retrieve the $i$-th light from the shader context: `light = shader->getLight(i)` [S1, unofficial].
    -   Set `light_enable[i] = 1` if `light` is not null, else `0` [S1, unofficial].
    -   If `light` is not null:
        -   Get the light's world position $\mathbf{p}_{world}$ [S1, unofficial].
        -   Transform to object space: $\mathbf{p}_{obj} = \text{inv\_mat} \times \mathbf{p}_{world}$ [S1, unofficial].
        -   Set `light_position[i] = p_obj` [S1, unofficial].

3.  **Update Eye Position:**
    Check if the shader contains a uniform named `eye_position` [S1, unofficial].
    -   Get the camera's eye position in world space from its modeling matrix translation: $\mathbf{e}_{world} = (\text{fvec3})\text{camera} \rightarrow \text{modelingMatrix}().\text{getT}()$ [S1, unofficial].
    -   Transform to object space:
        $$ \mathbf{e}_{obj} = \begin{cases} \text{inv\_mat} \times \mathbf{e}_{world} & \text{if actor has transform} \\ \mathbf{e}_{world} & \text{otherwise} \end{cases} $$
    -   Set `eye_position` uniform to $\mathbf{e}_{obj}$ [S1, unofficial].

4.  **Update Eye Look Direction:**
    Check if the shader contains a uniform named `eye_look` [S1, unofficial].
    -   Get the camera's local Z-axis (forward direction) from its modeling matrix: $\mathbf{z}_{cam} = (\text{fvec3})\text{camera} \rightarrow \text{modelingMatrix}().\text{getZ}()$ [S1, unofficial].
    -   The view direction is the negative of this axis: $\mathbf{v}_{world} = -\mathbf{z}_{cam}$ [S1, unofficial].
    -   Transform to object space. Note that direction vectors are transformed by the inverse-transpose of the model matrix (which is `inv_mat` if `inv_mat` is the inverse of the model matrix, but strictly speaking, for pure rotation/scaling, the inverse transpose is used. The source code explicitly uses `getInverse().getTransposed()` on the world matrix, which is equivalent to the inverse transpose of the model matrix if the world matrix is the model matrix) [S1, unofficial]:
        $$ \mathbf{v}_{obj} = \begin{cases} (\text{fmat4})\text{actor} \rightarrow \text{transform}() \rightarrow \text{worldMatrix}().\text{getInverse}().\text{getTransposed}() \times \mathbf{v}_{world} & \text{if actor has transform} \\ \mathbf{v}_{world} & \text{otherwise} \end{cases} $$
    -   Set `eye_look` uniform to $\mathbf{v}_{obj}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_uniforms(actor, camera, shader):
    # Step 1: Compute inverse world matrix
    if actor.has_transform():
        world_matrix = actor.transform().world_matrix()
        inv_mat = world_matrix.inverse()
    else:
        inv_mat = identity_matrix()

    # Step 2: Update Light Uniforms
    if shader.has_uniform("light_position") and shader.has_uniform("light_enable"):
        light_enable = [0, 0, 0, 0]
        light_position = [vec3(0, 0, 0), vec3(0, 0, 0), vec3(0, 0, 0), vec3(0, 0, 0)]
        
        for i in range(4):
            light = shader.get_light(i)
            if light is not None:
                light_enable[i] = 1
                # Transform light position to object space
                light_pos_world = light.position()
                light_position[i] = inv_mat * light_pos_world
            else:
                light_enable[i] = 0
        
        shader.set_uniform("light_enable", light_enable)
        shader.set_uniform("light_position", light_position)

    # Step 3: Update Eye Position
    if shader.has_uniform("eye_position"):
        # Get eye position from camera modeling matrix translation
        eye_world = camera.modeling_matrix().get_translation()
        
        # Transform to object space
        if actor.has_transform():
            eye_obj = inv_mat * eye_world
        else:
            eye_obj = eye_world
            
        shader.set_uniform("eye_position", eye_obj)

    # Step 4: Update Eye Look Direction
    if shader.has_uniform("eye_look"):
        # Get camera forward direction (negative Z)
        cam_z = camera.modeling_matrix().get_z_axis()
        view_dir_world = -cam_z
        
        # Transform to object space using inverse-transpose of world matrix
        if actor.has_transform():
            # Note: getInverse().getTransposed() is used for direction vectors
            rot_inv_mat = actor.transform().world_matrix().inverse().transpose()
            view_dir_obj = rot_inv_mat * view_dir_world
        else:
            view_dir_obj = view_dir_world
            
        shader.set_uniform("eye_look", view_dir_obj)
```

**Parameters:**
- Maximum number of lights: 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Transform Absence:** If the actor has no transform, the inverse matrix is effectively identity, and world-space coordinates are used directly [S1, unofficial].
-   **Direction Vector Transformation:** The eye look direction is a vector, not a point. It must be transformed by the inverse-transpose of the model matrix to preserve orthogonality under non-uniform scaling. The source code explicitly applies `.getTransposed()` to the inverse world matrix for this calculation [S1, unofficial].
-   **Light Null Check:** The `light_enable` array must be explicitly set to 0 for inactive lights to prevent the shader from using stale data [S1, unofficial].

## Subtopics

### Rotating Directional Light Setup
A technique to rotate a directional light around a center point and update its direction vector in a material [S2, unofficial]. It is used when dynamic lighting direction is required for volumetric effects like clouds [S2, unofficial].
-   **Steps:** In a fixed update loop, rotate the light's transform around a specified `centerPoint` using a `rotationAxis` and `rotationSpeed` [S2, unofficial]. Make the light look at the `centerPoint` [S2, unofficial]. Set the material's `_LightDir` vector to the light's forward direction [S2, unofficial].
-   **Parameters:** `rotationSpeed` (degrees per second), `rotationAxis` (axis of rotation), `centerPoint` (center of rotation) [S2, unofficial].
-   **When to choose:** Use when simulating dynamic lighting effects such as rotating sun rays through volumetric clouds [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** $O(1)$ per frame, as it performs a fixed number of matrix multiplications (up to 4 lights + eye position + eye look) [S1, unofficial].
-   **Memory Complexity:** $O(1)$, storing only a few vectors and matrices [S1, unofficial].
-   **Strengths:** Efficiently updates view-dependent lighting parameters for volume shaders without requiring complex ray tracing or precomputation [S1, unofficial].
-   **Limitations:** Limited to 4 lights [S1, unofficial]. Assumes a single actor transform [S1, unofficial].
-   **When to use:** When rendering volumes with dynamic lights and camera movement in a real-time engine [S1, unofficial].
-   **When not to use:** When more than 4 lights are needed or when lights are static and can be baked [S1, unofficial].

## Background
This method is implemented in the Visualization Library (VL) framework within the `RaycastVolume` class [S1, unofficial]. It is part of the volume rendering pipeline, specifically handling the communication between the CPU-side scene graph (actors, cameras, lights) and the GPU-side shader programs [S1, unofficial]. The approach of transforming light and camera data into object space is a standard technique in computer graphics to simplify shader calculations, particularly for anisotropic scattering or specular highlights in volume rendering [S1, unofficial].

## Sources
[S1] RaycastVolume.cpp, https://visualizationlibrary.org/documentation/_raycast_volume_8cpp_source.html, fetched 2026-10-27 (unofficial)
[S2] XenonJ/Volumetric_Cloud_Unity_URP, https://github.com/XenonJ/Volumetric_Cloud_Unity_URP, fetched 2026-10-31 (unofficial)
