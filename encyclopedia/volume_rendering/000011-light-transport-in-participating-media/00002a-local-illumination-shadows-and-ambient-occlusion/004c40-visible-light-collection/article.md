# Visible Light Collection
Also called: ULightComponent Iteration and Filtering

## Overview
Visible Light Collection aggregates all visible, non-directional lights affecting the world for the current frame [S1, unofficial]. It identifies relevant lights for subsequent shading passes by filtering out invisible, directional, or invalid sources [S1, unofficial]. It differs from sibling methods by focusing on light source enumeration and culling rather than geometric visibility testing or radiometric integration [S1, unofficial].

## How it works
**Inputs:**
- The current world context.
- A list of all registered `ULightComponent` instances [S1, unofficial].

**Outputs:**
- A collection (`OutLights`) of light structures containing position and radius data [S1, unofficial].

**Data Structures:**
- Light structure (denoted `Ld` in sources):
  - `PositionWS`: A 3D vector representing the light's position in World Space [S1, unofficial].
  - `Radius`: A float representing the bounding sphere radius of the light [S1, unofficial].

**Steps:**
1. Initialize an empty list `OutLights` [S1, unofficial].
2. Iterate through all `ULightComponent` instances using a global iterator [S1, unofficial].
3. For each component, evaluate filter conditions: the light must be registered, belong to the current world, affect the world, be visible, not be directional, and have a bounding sphere radius $\ge$ `KINDA_SMALL_NUMBER` [S1, unofficial].
4. If all conditions are met, extract the bounding sphere center and radius, assign them to `Ld.PositionWS` and `Ld.Radius`, and append `Ld` to `OutLights` [S1, unofficial].

**Parameters:**
- `KINDA_SMALL_NUMBER`: A minimal epsilon value used to filter out degenerate bounding spheres [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Directional Lights:** Explicitly excluded, as the method collects only non-directional lights [S1, unofficial].
- **Degenerate Spheres:** Lights with a bounding sphere radius below `KINDA_SMALL_NUMBER` are filtered out [S1, unofficial].
- **Visibility:** The method includes lights marked as visible in the component state; further spatial culling is not performed here [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def VisibleLightCollection(world, KINDA_SMALL_NUMBER):
    OutLights = []
    for light_component in world.GetLightComponents():
        if not light_component.IsRegistered():
            continue
        if not light_component.BelongsToCurrentWorld():
            continue
        if not light_component.AffectsWorld():
            continue
        if not light_component.IsVisible():
            continue
        if light_component.IsDirectional():
            continue
        bounding_sphere = light_component.GetBoundingSphere()
        if bounding_sphere.w < KINDA_SMALL_NUMBER:
            continue
        light_data = {
            "PositionWS": (bounding_sphere.center.x, bounding_sphere.center.y, bounding_sphere.center.z),
            "Radius": bounding_sphere.w
        }
        OutLights.append(light_data)
    return OutLights
```

## Subtopics

### [Light Director Frame Update](19314-light-director-frame-update.md)
Manages the lifecycle of light slots, promoting static emitters based on camera proximity and handling dynamic light tracking. It consumes the output of Visible Light Collection to construct the final render list.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]

## Background
This method is implemented in the Froxel lighting system for Unreal Engine 5 [S1, unofficial]. It serves as the foundational step for voxel-based volumetric lighting by collecting relevant lights for subsequent passes [S1, unofficial].

## Sources
[S1] ArminTajik/ue5-froxel-lighting, https://github.com/ArminTajik/ue5-froxel-lighting, fetched 2026-10-27 (unofficial)
