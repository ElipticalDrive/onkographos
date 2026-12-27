# Visible Light Collection
Also called: ULightComponent Iteration and Filtering
## Overview
Visible Light Collection gathers all visible, non-directional lights affecting the world for the current frame [S1, unofficial]. It acts as a preprocessing step that filters and formats light data for downstream volumetric shading systems [G].
## How it works
**Inputs:** The set of all `ULightComponent` instances registered in the engine's world [S1, unofficial].
**Outputs:** A list of light descriptors (`OutLights`) containing position and radius for each valid light [S1, unofficial].

**Data Structures:**
*   `ULightComponent`: Engine component representing a light source.
    *   `BoundingSphere`: Struct containing `Center` (vector) and `W` (radius).
    *   Properties: `bRegistered`, `World`, `bVisible`, `LightType` [S1, unofficial].
*   `LightDescriptor`:
    *   `PositionWS`: World-space position vector.
    *   `Radius`: Bounding sphere radius [S1, unofficial].

**Steps:**
1. Initialize an empty list `OutLights`.
2. Iterate through all `ULightComponent` instances in the world using a global iterator [S1, unofficial].
3. For each light component, evaluate the following filter conditions [S1, unofficial]:
    *   The light must be registered.
    *   The light must belong to the current world [S1, unofficial].
    *   The light must affect the world.
    *   The light must be visible.
    *   The light must not be directional.
    *   The light's bounding sphere radius must be greater than or equal to `KINDA_SMALL_NUMBER` [S1, unofficial].
4. If all conditions are met, extract the world-space position from the bounding sphere center and the radius from the bounding sphere's `W` component [S1, unofficial].
5. Create a descriptor with the extracted position and radius, then append it to `OutLights` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
KINDA_SMALL_NUMBER = 1e-6  # Small epsilon for degenerate cases [G]
LIGHT_TYPE_DIRECTIONAL = 0  # Enum value for directional lights [G]

def VisibleLightCollection(world):
    out_lights = []
    for light_component in world.all_components:  # Iterate all component instances [S1, unofficial]
        if not light_component.is_registered():
            continue
        if light_component.world != world:
            continue
        if not light_component.affects_world():
            continue
        if not light_component.is_visible():
            continue
        if light_component.light_type == LIGHT_TYPE_DIRECTIONAL:
            continue
        radius = light_component.bounding_sphere.w
        if radius < KINDA_SMALL_NUMBER:
            continue
        position_ws = light_component.bounding_sphere.center
        out_lights.append({'position': position_ws, 'radius': radius})
    return out_lights
```

**Parameters:**
*   `KINDA_SMALL_NUMBER`: Threshold for bounding sphere radius. Not given in the sources [S1, unofficial].

**Edge Cases:**
*   Lights with a bounding sphere radius smaller than `KINDA_SMALL_NUMBER` are excluded to prevent degenerate cases [S1, unofficial].

## Subtopics

### [Light Director Frame Update](19314-light-director-frame-update.md)
Manages the pool of light slots by promoting static chunk emitters based on camera proximity and tracking dynamic sources. It constructs the final `PointLight` list, handling epoch tracking for shadow consistency. Choose this when managing dynamic light culling and slot allocation for voxel lighting [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Simple iteration and filtering mechanism that ensures only relevant non-directional lights are processed [S1, unofficial].
*   **Limitations:** Directional lights are explicitly excluded and require separate handling [S1, unofficial].
*   **When to use:** As a preprocessing step for voxel-based lighting systems requiring a list of point or spot lights [G].
*   **When not to use:** For global illumination requiring directional light integration [G].

## Background
This method is part of the Unreal Engine 5 Froxel lighting implementation, specifically handling the collection phase before voxelization [S1, unofficial]. It relies on the engine's component iteration system (`TObjectIterator<ULightComponent>`) [S1, unofficial].

## Sources
[S1] ArminTajik/ue5-froxel-lighting, https://github.com/ArminTajik/ue5-froxel-lighting, fetched 2026-10-27 (unofficial)
