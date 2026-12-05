# Static Light Parameter Derivation

Also called: Emitter to Light Conversion, Light Parameter Calculation

## Overview
Static Light Parameter Derivation calculates the render parameters (position, color, intensity, range, and suppression) for a static light emitter based on its block definition and a time-varying flicker factor [S1, unofficial]. 

## How it works
**Inputs:**
- `emitter`: A block definition containing `emit` (peak light level, integer 0–15), `emitter_render_pos` (3D vector position), and `color` (RGB vector) [S1, unofficial].
- `flicker`: A float value representing the current time-varying intensity modifier [S1, unofficial].

**Outputs:**
- `PointLight`: A structure with fields `position`, `range`, `color`, `shadows`, and `suppress` [S1, unofficial].

**Data Structures:**
The `PointLight` structure layout is:
- `position`: 3D vector
- `range`: float
- `color`: RGB vector
- `shadows`: boolean
- `suppress`: tuple of (float, integer) [S1, unofficial].

**Steps:**
1. **Calculate Emit Intensity:** Convert the emitter's `emit` field to a float and clamp to a minimum of 1.0 [S1, unofficial].
   $$ e_{emit} = \max(1.0, \text{float}(\text{emit})) $$
2. **Calculate Hue-Normalized Color:** Divide each RGB channel of the emitter's color by $e_{emit}$ [S1, unofficial].
   $$ c_{norm} = \frac{c_{emitter}}{e_{emit}} $$
3. **Calculate Intensity:** Compute the final intensity using the flicker factor [S1, unofficial].
   $$ I = 1.8 \times \left( \frac{e_{emit}}{14.0} \right) \times \text{flicker} $$
4. **Calculate Suppress Scale:** Compute the suppression scale to mitigate rendering artifacts [S1, unofficial].
   $$ S = \frac{e_{emit}}{15.0 \times \max(0.01, I)} $$
5. **Construct PointLight:** Assemble the final light object with position from `emitter_render_pos`, range $e_{emit} + 2.0$, color $c_{norm} \times I$, shadows enabled, and suppress tuple $(S, e_{emit})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PointLight:
    position: tuple
    range: float
    color: tuple
    shadows: bool
    suppress: tuple

def derive_static_light(emitter, flicker):
    emit_raw = emitter.emit
    e_emit = max(1.0, float(emit_raw))
    color_norm = tuple(c / e_emit for c in emitter.color)
    intensity = 1.8 * (e_emit / 14.0) * flicker
    suppress_scale = e_emit / (15.0 * max(0.01, intensity))
    return PointLight(
        position=emitter.emitter_render_pos,
        range=e_emit + 2.0,
        color=tuple(c * intensity for c in color_norm),
        shadows=True,
        suppress=(suppress_scale, e_emit)
    )
```

**Parameters:**
- `soft_radius`: Returns the soft-shadow source size with a default value of 0.15, overridable via the environment variable `WILDFORGE_LIGHT_RADIUS` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Clamping `emit` to a minimum of 1.0 prevents division by zero in the suppression calculation [S1, unofficial].
- Using $\max(0.01, I)$ in the denominator prevents division by zero if `flicker` results in zero or negative intensity [S1, unofficial].

## Subtopics

### Flame Flicker Generation
Generates a slow two-sine flame flicker value in the range $[1-\text{amp}, 1+\text{amp}]$, phased per light key [S1, unofficial]. The formula is:
$$ \text{flicker}(t, \text{phase}, \text{amp}) = 1.0 + \text{amp} \times (0.6 \times \sin(t \times 7.3 + \text{phase}) + 0.4 \times \sin(t \times 13.7 + \text{phase} \times 2.0)) $$
Where $t$ is time, `phase` is a per-key offset, and `amp` is amplitude [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is part of the lighting system in the Wildforge engine, a Minecraft-alpha-style voxel game written in Rust [S1, unofficial]. The suppression mechanism is designed to cancel flood fill artifacts in rendering [S1, unofficial].

## Sources
[S1] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
