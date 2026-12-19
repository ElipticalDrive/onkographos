# Photon Emission and Storage
Also called: Photon Mapping with Volume Storage, emitPhotons

## Overview
Photon Emission and Storage is the preprocessing phase of Volumetric Photon Mapping that generates photon paths from light sources and records their interactions in spatial data structures. It solves the problem of approximating indirect illumination in participating media by storing photon energy in volume buffers (`vol_photons`) for volumetric scattering or direct visualization, in addition to surface storage [S1, unofficial]. This implementation extends standard photon mapping by introducing a distinct "volume photon map" that stores photon interactions within the medium rather than on surfaces, distinguishing it from surface-based methods [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Light source position (`Light`), light source radius (`light_bulb_r`), maximum bounces (`nrBounces`), reflection limit (`reflection_limit`), total photon count (`nrPhotons`), scene geometry (`objects`), and room boundaries.
- **Outputs:** Populated surface photon map (via `storePhoton`) and volume photon map (`vol_photons`).

**Data Structures:**
- `vol_photons`: An array storing volume photons. Each entry contains:
  - Position (`Vector3`): The location of the photon in the volume.
  - Direction (`Vector3`): The incoming direction of the photon.
  - Energy (`Vector3`): The spectral power or color of the photon.
- `objects`: A list of scene objects, each with type (`TYPE_SPHERE`, etc.), geometry data (`coords`), and optical properties (`getOptics`).
- `num_vol`: Counter for the number of stored volume photons.
- `numPhotons`: Array tracking the number of photons stored per object.

**Parameters:**
- `nrBounces`: Maximum number of bounces for photon tracing. Value not explicitly defined in the source snippet, but used as a threshold for invalid photons [S1, unofficial].
- `reflection_limit`: Maximum number of optical interactions (reflection/refraction) per bounce. Set to 4 [S1, unofficial].
- `light_bulb_r`: Radius of the light source. Set to 0.1 [S1, unofficial].
- `nrPhotons`: Base number of photons to emit. Set to 2000 [S1, unofficial].
- `view3D`: Boolean flag. If true, emit `nrPhotons * 3.0` photons; otherwise, emit `nrPhotons` [S1, unofficial].

**Algorithm Steps:**

1. **Initialization:**
   - Reset photon counts: `numPhotons[t] = 0` for all objects `t`, and `num_vol = 0` [S1, unofficial].
   - Set random seed for reproducibility (e.g., `srand(0)`) [S1, unofficial].

2. **Test Photon Emission (Optional):**
   - Emit 100 photons from a specific object (`objects[5]`) with fixed properties for testing [S1, unofficial].
   - For each test photon:
     - Generate random direction `ray = randDir(1.0)`.
     - Calculate start position `pnt = Light + stepout(ray, light_bulb_r) + Vector3(0.0001, 0.0001, 0.0001)` [S1, unofficial].
     - Store photon: `storePhoton(objects[5], pnt, ray, rgb)` where `rgb = Vector3(50,50,50)` [S1, unofficial].

3. **Main Photon Emission Loop:**
   - Determine total photons: `num_photon = view3D ? nrPhotons * 3.0 : nrPhotons` [S1, unofficial].
   - Iterate `i` from 0 to `num_photon - 1`:
     - Initialize `bounces = 1`, `rgb = white` (1.0, 1.0, 1.0), `ray = randDir(1.0)` [S1, unofficial].
     - Calculate starting position `from`:
       - Generate random direction and length: `len = randlen()` [S1, unofficial].
       - `from = Light + stepout(ray, light_bulb_r + len)` [S1, unofficial].
       - Validate `from`:
         - Check if inside room: `cheak_in_room(from)`. If false, skip to next photon [S1, unofficial].
         - Check if inside any sphere object: Iterate all objects. If `ob->getType() == TYPE_SPHERE` and `distance(from, center) < ob->coords[3]`, mark invalid by setting `bounces = nrBounces + 1` [S1, unofficial].
         - Check if outside room boundaries: If `fabs(from.x()) > 1.5` or `fabs(from.y()) > 1.2`, mark invalid by setting `bounces = nrBounces + 1` [S1, unofficial].
       - If invalid (`bounces > nrBounces`), skip to next photon [S1, unofficial].
     - Store initial volume photon: `storePhoton_vol(from, ray, rgb)` [S1, unofficial]. Increment `num_vol` [S1, unofficial].

4. **Photon Tracing and Storage:**
   - Trace ray from `from` with direction `ray` to find first intersection `istat` [S1, unofficial].
   - While `istat.dist < NOT_INTERSECTED` and `bounces <= nrBounces`:
     - Calculate intersection point `pnt = from + ray * istat.dist` [S1, unofficial].
     - Handle optical interactions (reflection/refraction) up to `reflection_limit` bounces [S1, unofficial].
     - Update color: `col = mulColor(rgb, istat.obj)`, then `rgb = col * (1.0 / sqrt((double)bounces))` [S1, unofficial].
     - Store photon at intersection: `storePhoton(istat.obj, pnt, ray, rgb)` [S1, unofficial].
     - Trace shadow ray: `shadowPhoton(ray, pnt)` to determine visibility and store shadow photon [S1, unofficial].
     - Reflect ray: `ray = reflect(istat.obj, pnt, ray, from)` [S1, unofficial].
     - Update `from = pnt` and trace next intersection `istat = raytrace(ray, pnt)` [S1, unofficial].
     - Increment `bounces` [S1, unofficial].

**Helper Functions:**
- `randDir(s)`: Generates a random unit vector. Samples three components from uniform distribution in `[-s, s]`, then normalizes [S1, unofficial].
- `randlen()`: Generates a random length using rejection sampling. Samples `len` from `0.0` to `3.0`, calculates `p = -2 * len + 6`, samples `q` from `0.0` to `6.0`, returns `len` if `q <= p` [S1, unofficial].
- `stepout(ray, r)`: Moves the ray origin `r` units along `ray` from the light source [S1, unofficial].
- `cheak_in_room(p)`: Checks if point `p` is within room boundaries (`fabs(p.x()) <= 1.5`, `fabs(p.y()) <= 1.5`, `p.z() >= 0`, etc.) [S1, unofficial].
- `raytrace(ray, origin)`: Finds the closest intersection between `origin` and `ray` with all objects in the scene [S1, unofficial].
- `storePhoton_vol(pnt, ray, rgb)`: Stores photon `pnt`, `ray`, `rgb` in `vol_photons` array [S1, unofficial].
- `storePhoton(obj, pnt, ray, rgb)`: Stores photon `pnt`, `ray`, `rgb` in the surface photon map for object `obj` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Photons starting inside objects or outside the room are discarded to avoid invalid intersections [S1, unofficial].
- Precision issues may arise near object boundaries; a small epsilon (`1.0e-5`) is used in intersection checks [S1, unofficial].
- The random length generation uses rejection sampling, which may be inefficient if the acceptance probability is low [S1, unofficial].

## Subtopics

### [Photon Mapping for Participating Media](5547-photon-mapping-for-participating-media.md)
Photon Mapping for Participating Media extends surface-based photon mapping to simulate light transport within volumetric media, specifically handling multiple scattering (indirect illumination).

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of photons emitted (`num_photon`) and the number of bounces per photon. Each photon requires multiple ray-object intersection tests, which scale with the number of objects [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of stored photons. The volume photon map (`vol_photons`) and surface photon maps store position, direction, and energy for each photon [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Efficient reuse of scattering data through the two-pass structure (preprocess + final gather). Allows for visualization of volumetric scattering [S1, unofficial].
- **Limitations:** Requires careful validation of photon start positions to avoid invalid intersections. Performance depends heavily on scene complexity and the number of objects [S1, unofficial].
- **When to use:** When simulating indirect illumination in participating media with spatially varying properties where analytical solutions are insufficient .
- **When not to use:** For simple homogeneous media where direct ray marching or analytical solutions are sufficient .

## Background
Photon Mapping for Participating Media extends surface-based photon mapping to simulate light transport within volumetric media, specifically handling multiple scattering (indirect illumination) [S1, unofficial]. It solves the problem of computing inscattered light in non-homogeneous or spatially varying media where analytical solutions are insufficient . It is distinguished from surface photon mapping by the introduction of a distinct "volume photon map" that stores photon interactions within the medium rather than on surfaces, and from direct ray-marching methods by its two-pass structure (particle tracing preprocess + final gather) which allows for efficient reuse of scattering data [S1, unofficial].

## Sources
[S1] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
