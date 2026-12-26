# Light Director Frame Update

Also called: Light Director, Light Management

## Overview
The Light Director Frame Update manages a fixed pool of light slots by promoting static chunk emitters based on camera proximity and tracking dynamic light sources [S1, unofficial]. It constructs the final `PointLight` list for the renderer, handling epoch tracking for shadow consistency and flicker effects [S1, unofficial].

## How it works

### Inputs and Outputs
- **Inputs**: `dt` (time delta), `camera_pos` (world position), `static_emitters` (list of chunk emitters), `dynamic_lights` (list of active dynamic lights), `slots` (persistent slot array from previous frame), `MAX_LIGHTS` (total slot capacity), `MAX_DYNAMIC` (maximum dynamic lights), `PROMOTE_RANGE` (promotion distance threshold) [S1, unofficial].
- **Outputs**: `final_lights` (list of `PointLight` structures), updated `slots` array [S1, unofficial].

### Data Structures
- **Slot**: Persistent array entry tracking block keys, epochs, positions, and emitter references [S1, unofficial].
- **PointLight**: Output structure holding position, color, intensity, epoch, shadows, and suppress values [S1, unofficial].

### Parameters
- `PROMOTE_RANGE`: Maximum distance from camera for a static emitter to be considered for promotion [S1, unofficial].
- `MAX_LIGHTS`: Total number of light slots available [S1, unofficial].
- `MAX_DYNAMIC`: Maximum number of dynamic lights allowed [S1, unofficial].
- Exact numerical values for these parameters are not given in the sources [S1, unofficial].

### Algorithm Steps
1. Advance the global clock by `dt` [S1, unofficial].
2. Collect static candidates by iterating all chunk emitters, calculating distance `d` to the camera, and adding `(Key::Block(pos), emit / (1.0 + d))` to `candidates` if `d < PROMOTE_RANGE` [S1, unofficial].
3. Calculate `n_static = MAX_LIGHTS - min(dynamic.len(), MAX_DYNAMIC)` [S1, unofficial].
4. Call `promote(slots, candidates, n_static)` to update the `slots` array [S1, unofficial].
5. Collect active keys from `slots` and `dynamic_lights` [S1, unofficial].
6. Retain `epoch` and `last_pos` entries only for active keys [S1, unofficial].
7. Iterate `slots`: for each active block key, retrieve the emitter, calculate flicker if `RGB[0] > RGB[2]` using a phase derived from block coordinates, construct a `PointLight` with `static_light()` parameters, and set `key`, `epoch`, and `shadows` [S1, unofficial].
8. Iterate `dynamic_lights`: check if moved (`distance > 0.15`), and if so increment `epoch` and update `last_pos` [S1, unofficial].
9. Construct a `PointLight` for each dynamic light using `last_pos` (or current position), applying flicker if `color.x > color.z`, and setting `suppress` to `(0.0, 1.0)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_director_frame_update(dt, camera_pos, static_emitters, dynamic_lights, slots, MAX_LIGHTS, MAX_DYNAMIC, PROMOTE_RANGE):
    global global_clock
    global_clock += dt

    # 2. Collect static candidates
    candidates = []
    for emitter in static_emitters:
        d = distance(emitter.pos, camera_pos)
        if d < PROMOTE_RANGE:
            candidates.append((emitter.key, emitter.emit / (1.0 + d)))

    # 3. Calculate n_static
    n_static = max(0, MAX_LIGHTS - min(len(dynamic_lights), MAX_DYNAMIC))

    # 4. Promote static lights
    # promote(slots, candidates, n_static) # Implementation not given in sources [S1, unofficial]

    # 5. Collect active keys
    active_keys = {slot.key for slot in slots if slot.is_active}
    active_keys.update(light.key for light in dynamic_lights)

    # 6. Retain epochs/last_pos only for active keys
    for slot in slots:
        if slot.key not in active_keys:
            slot.is_active = False

    # 7. Construct Static PointLights
    final_lights = []
    for slot in slots:
        if not slot.is_active:
            continue
        emitter = get_emitter(slot.key) # [G]
        flicker = 1.0
        if emitter.color[0] > emitter.color[2]:
            phase = deterministic_phase(slot.key.pos) # [G]
            flicker = 0.8 + 0.2 * phase
        pl = PointLight()
        pl.position = slot.key.pos
        pl.color = emitter.color * flicker
        pl.intensity = emitter.emit / (1.0 + distance(slot.key.pos, camera_pos))
        pl.epoch = slot.epoch
        pl.shadows = True
        pl.suppress = (0.0, 1.0)
        final_lights.append(pl)

    # 8. Update Dynamic Lights
    for light in dynamic_lights:
        if distance(light.pos, light.last_pos) > 0.15:
            light.epoch += 1
            light.last_pos = light.pos

    # 9. Construct Dynamic PointLights
    for light in dynamic_lights:
        pl = PointLight()
        pl.position = light.last_pos
        pl.color = light.color
        if light.color[0] > light.color[2]:
            phase = deterministic_phase(light.epoch) # [G]
            pl.color *= 0.8 + 0.2 * phase
        pl.epoch = light.epoch
        pl.shadows = True
        pl.suppress = (0.0, 1.0)
        final_lights.append(pl)

    return final_lights, slots
```

### Edge Cases and Pitfalls
- Dynamic lights are not included in the flood-fill calculation, so their `suppress` value is hardcoded to `(0.0, 1.0)` [S1, unofficial].
- Distance checks for dynamic light movement use a threshold of `0.15` [S1, unofficial].
- The `n_static` formula does not clamp to zero if `dynamic_count > MAX_LIGHTS`, which requires a guard to prevent negative slot allocation [G].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Measured Performance
Not given in the sources.

### Scaling
Not given in the sources.

### Strengths and Limitations
Not given in the sources.

### When to Use
Not given in the sources.

### When Not to Use
Not given in the sources.

## Background

### Origin
The method is described as part of the engine's per-frame update loop [S1, unofficial].

### History
Not given in the sources.

### Usage
Not given in the sources.

## Sources

[S1] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
