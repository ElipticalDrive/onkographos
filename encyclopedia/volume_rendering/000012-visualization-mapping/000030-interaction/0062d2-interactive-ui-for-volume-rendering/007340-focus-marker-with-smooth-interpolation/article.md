# Focus Marker with Smooth Interpolation

Also called: Focus Marker Animation, Smooth Focus Transition

## Overview
This method maintains a visible focus marker in 3D volume rendering and linked 2D slices, using fractional coordinates for interpolation and smooth animation between target positions [S1, unofficial]. It decouples the logical position (fractional) from the display coordinate (world mm), ensuring alignment during orbit, zoom, resize, and PNG export [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** User interaction events (mouse wheel, clicks) providing target positions; current volume dimensions [S1, unofficial].
*   **Output:** Updated `current` focus position; redrawn 3D volume and 2D slices with updated crosshairs/markers [S1, unofficial].

**Data Structures:**
The core state is held in a `FocusLocation` object [S1, unofficial]:
*   `mm`: `number[]` — World coordinates in millimeters.
*   `frac`: `number[]` — Fractional coordinates, range $[0, 1]$.
*   `visible`: `boolean` — Visibility flag for the marker.

**Parameters:**
*   `duration`: Animation duration in milliseconds. Typical value: $110$ ms [S1, unofficial].
*   `notifyInterval`: Minimum time between listener notifications in milliseconds. Typical value: $45$ ms [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Set `current` and `target` positions to $[0.5, 0.5, 0.55]$ [S1, unofficial].
2.  **Rendering Hook:** Override the core scene drawing function (e.g., `drawSceneCore`) to call `drawMarkers()` if the marker is enabled and volumes exist [S1, unofficial].
3.  **Trigger:** On a location change event, call the `moveTo` function with the desired fractional coordinates [S1, unofficial].
4.  **Cancel Previous:** Inside `moveTo`, cancel any existing animation frame to prevent queueing [S1, unofficial].
5.  **Capture Start:** Calculate the `from` position as the current `current` value [S1, unofficial].
6.  **Set Target:** Update the `target` position and clamp the input fractional coordinates to $[0, 1]$ [S1, unofficial].
7.  **Accessibility Check:** If the `reducedMotion` flag is true, set `current = target` immediately and skip animation [S1, unofficial].
8.  **Start Animation:** Otherwise, start a `requestAnimationFrame` loop with the specified `duration` [S1, unofficial].
9.  **Progress Calculation:** In each tick, calculate progress:
    $$ progress = \min\left(1, \frac{now - started}{duration}\right) $$
    where `now` is the current timestamp and `started` is the animation start time [S1, unofficial].
10. **Easing:** Apply cubic ease-out:
    $$ eased = 1 - \text{pow}(1 - progress, 3) $$
    [S1, unofficial].
11. **Interpolation:** Update `current` using linear interpolation with the eased factor:
    $$ current = from + (target - from) \times eased $$
    [S1, unofficial].
12. **Apply:** Call `apply()` to update the crosshair positions in the 3D and 2D views based on the new `current` [S1, unofficial].
13. **Notify:** Notify listeners every $45$ ms or at completion of the animation [S1, unofficial].

**Wheel Scrolling Logic:**
1.  Check for modifier keys (ctrl, meta, alt, shift) or if `deltaY` is zero; return immediately if present [S1, unofficial].
2.  Get the canvas rect and calculate pixel coordinates relative to the tile [S1, unofficial].
3.  Get the tile index and tile object [S1, unofficial].
4.  Return if the tile is null or `axCorSag > 2` [S1, unofficial].
5.  Determine the axis from `axCorSag` using the mapping `[2, 1, 0][axCorSag]` [S1, unofficial].
6.  Calculate voxel movement:
    $$ voxels = \frac{pixels}{50} $$
    Clamp the resulting movement amount to $[-4, 4]$ [S1, unofficial].
7.  **World Mode (`isSliceMM` is true):**
    *   Convert current `target` to world mm [S1, unofficial].
    *   Add `voxels` to the axis component [S1, unofficial].
    *   Convert back to fractional coordinates [S1, unofficial].
    *   Check bounds: if the new fractional position is outside $[0, 1]$ (i.e., $< 0$ or $> 1$), abort the move to prevent invalid states [S1, unofficial].
    *   Call `moveTo` with the new fractional coordinates [S1, unofficial].
8.  **Fractional Mode (`isSliceMM` is false):**
    *   Update the fractional coordinate directly [S1, unofficial].
    *   Clamp to $[0.5/dim, 1 - 0.5/dim]$ where `dim` is the dimension size [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time
import math

class FocusMarker:
    def __init__(self, volume_dims):
        self.volume_dims = volume_dims
        # FocusLocation layout: { mm: number[], frac: number[], visible: boolean }
        self.current = {"mm": [0.0, 0.0, 0.0], "frac": [0.5, 0.5, 0.55], "visible": True}
        self.target = {"mm": [0.0, 0.0, 0.0], "frac": [0.5, 0.5, 0.55], "visible": True}
        self.animation_id = None
        self.last_notify_time = 0.0
        self.duration = 110.0  # ms
        self.notify_interval = 45.0  # ms
        self.reduced_motion = False
        self.is_slice_mm = False
        self._frame_callbacks = []

    # Browser API simulation [G]
    def requestAnimationFrame(self, callback):
        self._frame_callbacks.append(callback)
        return id(callback)

    def cancelAnimationFrame(self, frame_id):
        self._frame_callbacks = [cb for cb in self._frame_callbacks if id(cb) != frame_id]

    def draw_scene_core(self, draw_markers_enabled, volumes_exist):
        if draw_markers_enabled and volumes_exist:
            self.draw_markers()

    def draw_markers(self):
        # Updates visual representation and synchronizes with peer views [G]
        pass

    def apply(self):
        # Updates visual representation and synchronizes with peer views [G]
        pass

    def notify_listeners(self, now_ms):
        if now_ms - self.last_notify_time >= self.notify_interval:
            # Trigger UI update or event dispatch [G]
            self.last_notify_time = now_ms

    def move_to(self, new_frac_coords):
        if self.animation_id is not None:
            self.cancelAnimationFrame(self.animation_id)
            self.animation_id = None

        clamped_target = [max(0.0, min(1.0, c)) for c in new_frac_coords]
        self.target["frac"] = clamped_target
        from_pos = list(self.current["frac"])

        if self.reduced_motion:
            self.current["frac"] = list(self.target["frac"])
            self.apply()
            self.notify_listeners(time.time() * 1000)
            return

        started = time.time() * 1000
        def tick(now_ms):
            progress = min(1.0, (now_ms - started) / self.duration)
            eased = 1.0 - math.pow(1.0 - progress, 3)
            self.current["frac"] = [from_pos[i] + (self.target["frac"][i] - from_pos[i]) * eased for i in range(3)]
            self.apply()
            self.notify_listeners(now_ms)
            if progress < 1.0:
                self.animation_id = self.requestAnimationFrame(tick)
            else:
                self.current["frac"] = list(self.target["frac"])
                self.apply()
                self.notify_listeners(now_ms)
                self.animation_id = None

        self.animation_id = self.requestAnimationFrame(tick)

    def handle_wheel(self, has_modifier, delta_y, ax_cor_sag, tile_exists):
        if has_modifier or delta_y == 0 or tile_exists is None or ax_cor_sag > 2:
            return

        axis_map = [2, 1, 0]
        axis = axis_map[ax_cor_sag]
        pixels = delta_y
        voxels = pixels / 50.0
        voxels = max(-4.0, min(4.0, voxels))

        if self.is_slice_mm:
            world_pos = self.fraction_to_mm(self.target["frac"])
            world_pos[axis] += voxels
            new_frac = self.mm_to_fraction(world_pos)
            if new_frac[axis] < 0 or new_frac[axis] > 1:
                return
            self.move_to(new_frac)
        else:
            dim = self.volume_dims[axis]
            min_frac = 0.5 / dim
            max_frac = 1.0 - 0.5 / dim
            new_frac_val = self.target["frac"][axis] + voxels
            new_frac_val = max(min_frac, min(max_frac, new_frac_val))
            new_frac = list(self.target["frac"])
            new_frac[axis] = new_frac_val
            self.move_to(new_frac)

    def fraction_to_mm(self, frac_coords):
        # Conversion formula not given in the sources. Standard implementation uses volume dimensions and voxel spacing [G]
        return [0.0, 0.0, 0.0]

    def mm_to_fraction(self, mm_coords):
        # Conversion formula not given in the sources. Standard implementation uses volume dimensions and voxel spacing [G]
        return [0.0, 0.0, 0.0]
```

**Subtopics:**
*   **Interactive Editing with Proxy Plane Manipulation:** Manipulates the view volume directly using proxy planes. Choose when direct view volume control is preferred over marker-based navigation. [Link](19238-interactive-editing-with-proxy-plane-manipulation.md) [G]
*   **Omniview View Volume Control:** Controls the view volume across multiple views simultaneously. Choose when synchronized multi-view volume adjustment is required. [Link](22730-omniview-view-volume-control.md) [G]

## Operating characteristics
*   **Time Complexity:** Animation is frame-rate dependent via `requestAnimationFrame`. Notification overhead is bounded by `notifyInterval` (45 ms) [S1, unofficial].
*   **Memory Complexity:** Constant space for `FocusLocation` and animation state [G].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** The use of fractional coordinates ensures that the marker remains aligned with the volume data regardless of orbit, zoom, resize, or PNG export operations [S1, unofficial].
*   **Strengths:** Smooth user experience via cubic ease-out; robust handling of accessibility (reduced motion); prevents invalid states by clamping and aborting out-of-bounds moves in world mode [S1, unofficial].
*   **Limitations:** Animation duration is fixed at 110 ms in the source implementation; world mode requires conversion between fractional and millimeter coordinates which depends on volume metadata [S1, unofficial].
*   **When to use:** When a smooth, animated focus marker is needed for both 3D and linked 2D slice views [S1, unofficial].
*   **When not:** When immediate, non-animated position changes are required, or when proxy plane manipulation is the preferred interaction model [G].

## Background
This method is implemented in the OpenMRI application, an open-source tool for viewing and comparing MRI studies [S1, unofficial]. It was developed by lev1nson and is part of the interactive UI components for volume rendering [S1, unofficial]. The system uses NiiVue for rendering and SimpleITK for registration [S1, unofficial].

## Sources
[S1] lev1nson/OpenMRI, https://github.com/lev1nson/OpenMRI, fetched 2026-10-26 (unofficial)
