# Render State Machine
## Overview
The Render State Machine is a threaded state machine that manages rendering resolution and interruption based on camera movement and user actions to maintain a target frames per second (FPS) [S1, unofficial]. It builds on [Dynamic Resolution Adaptation](2683-dynamic-resolution-adaptation.md) by explicitly using a Python trace function to raise an `IOChangeException` that discards incomplete frames during state transitions, ensuring the viewer never sees a partially rendered low-resolution image during a high-priority update [S1, unofficial]. It differs from [Dynamic Frame Rate Adaptation](8221-dynamic-frame-rate-adaptation.md) and [Time-critical level-of-detail selection](9455-time-critical-level-of-detail-selection.md) by operating at the render loop interruption level rather than adjusting frame budgets or LOD levels [S1, unofficial].
## How it works
**Inputs and Outputs:**
- **Inputs:** Camera pose, aspect ratio, current render state, user actions (`move`, `static`, `step`, `rerender`), and system load metrics for variants [S1, unofficial][S2].
- **Outputs:** Rendered image (uint8), updated render state, and resolution parameters [S1, unofficial].
**Data Structures:**
1. **Transitions Table:** A dictionary mapping current states to actions, resulting in the next state [S1, unofficial].
   - Type: `Dict[RenderStates, Dict[RenderActions, RenderStates]]` [S1, unofficial].
   - Layout: Nested dictionaries [S1, unofficial].
   - Default: Self-transition for all states and actions [S1, unofficial].
   - Specific Overrides: `low_move`/`static` $\rightarrow$ `low_static`; `low_static`/`static` $\rightarrow$ `high`; `low_static`/`step` $\rightarrow$ `high`; `low_static`/`move` $\rightarrow$ `low_move`; `high`/`move` $\rightarrow$ `low_move`; `high`/`rerender` $\rightarrow$ `low_static` [S1, unofficial].
2. **RenderStates:** Literal type defining three states: `'low_move'`, `'low_static'`, `'high'` [S1, unofficial].
3. **RenderActions:** Literal type defining actions: `'rerender'`, `'move'`, `'static'`, `'step'` [S1, unofficial].
4. **Interrupt Flag:** A boolean `interrupt_render_flag` [S1, unofficial].
5. **Exception:** `IOChangeException` raised to abort rendering [S1, unofficial].
**Parameters:**
- `target_fps`: Target frames per second for low-resolution rendering. Default: 24 [S1, unofficial].
- `vis_rays_per_sec`: Visibility rays per second budget. Default: 100,000 if not initialized or not in global buffer [S1, unofficial].
- `max_res`: Maximum resolution height from control panel [S1, unofficial].
- `Compcur`: Current system load (used in Adaptive Display Control Loop variant) [S2].
- `Compmax`: Maximum system load (used in Adaptive Display Control Loop variant) [S2].
- `Complexity`: Texture complexity of the target region (used in Adaptive Display Control Loop variant) [S2].
- $\alpha, \beta$: Control parameters for the adaptive rendering strategy (used in Adaptive Display Control Loop variant) [S2].
**Steps:**
1. **Initialize Transitions:** Create an empty dictionary for each state [S1, unofficial]. Set all actions to self-transition by default [S1, unofficial]. Override specific transitions according to the Transitions Table layout [S1, unofficial].
2. **Interrupt Logic Check:** If the current state is `'high'` and the next action is `'move'` or `'rerender'`, set `interrupt_render_flag` to `True` and trigger `render_trigger` [S1, unofficial].
3. **Interrupt Check (Trace Function):** In the Python trace function, if the event is `'line'` and `interrupt_render_flag` is `True`, reset the flag to `False` and raise `IOChangeException` [S1, unofficial].
4. **Calculate Image Resolution:** If `aspect_ratio` is 0, set it to 0.001 [S1, unofficial]. Get `max_res` from the control panel [S1, unofficial]. If current state is `'high'`, set `height` = `max_res` and `width` = `height` * `aspect_ratio`, capped at `max_res` [S1, unofficial]. If current state is `'low_move'` or `'low_static'`, calculate `num_vis_rays` = `vis_rays_per_sec` / `target_fps` [S1, unofficial]. Calculate `height` = $\sqrt{\text{num\_vis\_rays} / \text{aspect\_ratio}}$, rounded to the nearest 10, and clamp `height` between 30 and `max_res` [S1, unofficial]. Set `width` = `height` * `aspect_ratio`, capped at `max_res` [S1, unofficial].
5. **Rendering:** Update the render Axis-Aligned Bounding Box (AABB) [S1, unofficial]. Get the current camera [S1, unofficial]. Generate rays based on the calculated resolution [S1, unofficial]. If the model is `GaussianSplattingModel` or `DepthGSModel`, call `get_outputs_for_camera` [S1, unofficial]. Otherwise, call `get_outputs_for_camera_ray_bundle` with the generated rays [S1, unofficial]. If `crop_viewport` is true, set the background color and use `background_color_override_context` [S1, unofficial]. Otherwise, render without background override [S1, unofficial]. Evaluate the model and render with `torch.no_grad()` [S1, unofficial]. Set the model to train mode [S1, unofficial].
6. **Output Sending:** Get output keys [S1, unofficial]. If output keys have changed, send an output options message and update the control panel [S1, unofficial]. Get the selected output render [S1, unofficial]. Apply colormap [S1, unofficial]. If in split mode, get split output, apply colormap, concatenate selected and split outputs with a divider line at the split index [S1, unofficial]. Convert the final image to `uint8` [S1, unofficial]. Send as background image [S1, unofficial].
**Pitfalls:** If `IOChangeException` is raised during render, the output is discarded and not sent to the viewer [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
from contextlib import contextmanager
from typing import Dict, Literal, Tuple

RenderStates = Literal['low_move', 'low_static', 'high']
RenderActions = Literal['rerender', 'move', 'static', 'step']

class IOChangeException(Exception):
    pass

@contextmanager
def background_color_override_context(bg_color):
    """Context manager to temporarily override background color during rendering."""
    # Standard graphics pipeline step to apply background override
    yield

def generate_ray_bundle(camera, width, height):
    """Generate a ray bundle from camera intrinsics and resolution."""
    # Standard ray generation step
    return {"origin": camera.position, "directions": camera.generate_directions(width, height)}

class RenderStateMachine:
    def __init__(self, target_fps: float = 24.0, vis_rays_per_sec: float = 100000.0, max_res: int = 1080):
        self.target_fps = target_fps
        self.vis_rays_per_sec = vis_rays_per_sec
        self.max_res = max_res
        self.current_state: RenderStates = 'low_static'
        self.interrupt_render_flag = False
        
        # Initialize transitions: Default self-transition
        self.transitions: Dict[RenderStates, Dict[RenderActions, RenderStates]] = {
            'low_move': {'rerender': 'low_move', 'move': 'low_move', 'static': 'low_move', 'step': 'low_move'},
            'low_static': {'rerender': 'low_static', 'move': 'low_static', 'static': 'low_static', 'step': 'low_static'},
            'high': {'rerender': 'high', 'move': 'high', 'static': 'high', 'step': 'high'}
        }
        
        # Override specific transitions
        self.transitions['low_move']['static'] = 'low_static'
        self.transitions['low_static']['static'] = 'high'
        self.transitions['low_static']['step'] = 'high'
        self.transitions['low_static']['move'] = 'low_move'
        self.transitions['high']['move'] = 'low_move'
        self.transitions['high']['rerender'] = 'low_static'

    def set_action(self, action: RenderActions) -> None:
        """Process user action and update state."""
        next_state = self.transitions[self.current_state][action]
        
        # Interrupt logic: If state is 'high' and next_action is 'move' or 'rerender'
        if self.current_state == 'high' and action in ['move', 'rerender']:
            self.interrupt_render_flag = True
            # Trigger render_trigger (implementation detail of the renderer loop)
            self.render_trigger()
        
        self.current_state = next_state

    def calculate_resolution(self, aspect_ratio: float) -> Tuple[int, int]:
        """Calculate width and height based on current state."""
        if aspect_ratio == 0:
            aspect_ratio = 0.001
            
        if self.current_state == 'high':
            height = self.max_res
            width = int(height * aspect_ratio)
            width = min(width, self.max_res)
            return width, height
        
        # low_move or low_static
        num_vis_rays = self.vis_rays_per_sec / self.target_fps
        height_float = math.sqrt(num_vis_rays / aspect_ratio)
        height = int(round(height_float / 10) * 10)
        height = max(30, min(height, self.max_res))
        
        width = int(height * aspect_ratio)
        width = min(width, self.max_res)
        
        return width, height

    def render_loop(self, model, camera, crop_viewport: bool = False):
        """Main rendering loop with interrupt handling."""
        try:
            width, height = self.calculate_resolution(camera.aspect_ratio)
            
            # Update render AABB
            # (Implementation specific to the renderer's AABB structure)
            
            # Generate rays
            ray_bundle = generate_ray_bundle(camera, width, height)
            
            # Get outputs
            if isinstance(model, GaussianSplattingModel) or isinstance(model, DepthGSModel):
                outputs = model.get_outputs_for_camera(camera)
            else:
                outputs = model.get_outputs_for_camera_ray_bundle(ray_bundle)
            
            # Background override
            if crop_viewport:
                with background_color_override_context(outputs.background_color):
                    rendered_image = self._evaluate_model(model, outputs)
            else:
                rendered_image = self._evaluate_model(model, outputs)
                
            # Set model to train mode
            model.train()
            
            # Output sending
            self._send_output(rendered_image)
            
        except IOChangeException:
            # If IOChangeException is raised during render, the output is discarded
            pass

    def _evaluate_model(self, model, outputs):
        """Evaluate model with torch.no_grad()"""
        with torch.no_grad():
            return model.render(outputs)

    def _send_output(self, image):
        """Send output to viewer."""
        # Get output keys
        # If changed, send output options message and update control panel
        # Get selected output render
        # Apply colormap
        # If split mode, handle split output and concatenation
        # Convert to uint8
        # Send as background image
        pass

    def trace_function(self, frame, event, arg):
        """Python trace function for interrupt handling."""
        if event == 'line' and self.interrupt_render_flag:
            self.interrupt_render_flag = False
            raise IOChangeException("Interrupt requested")
        return self.trace_function

class GaussianSplattingModel:
    def get_outputs_for_camera(self, camera):
        pass

class DepthGSModel:
    def get_outputs_for_camera(self, camera):
        pass
```
## Subtopics

### Adaptive Display Control Loop
A system mechanism that dynamically adjusts rendering level and sampling precision based on device load, interaction velocity, and texture complexity to balance visual quality and interaction smoothness [S2]. It differs from the base Render State Machine by using a continuous feedback loop involving front-end motion vectors and back-end load/complexity metrics rather than discrete state transitions triggered solely by user actions [S2]. It is chosen when deploying NeRF models in browser-based interactive visualization systems where GPU utilization and browser memory vary significantly [S2]. The interaction state encoding is a compact state containing motion direction, velocity, and dwell time [S2]. The rendering precision $\delta_r$ is calculated as:
$$ \delta_r = \delta_{\max} \left(1 - \frac{\text{Comp}_{cur}}{\text{Comp}_{max}}\right) \left(1 + e^{-\alpha \cdot \text{Complexity} - \beta}\right) $$
where $\text{Comp}_{cur}$ is current system load, $\text{Comp}_{max}$ is maximum system load, $\text{Complexity}$ is texture complexity, and $\alpha, \beta$ are control parameters [S2].

## Operating characteristics
- **Time Complexity:** Resolution calculation is $O(1)$ [S1, unofficial]. Rendering time depends on the model complexity and resolution, which is dynamically adjusted [S1, unofficial]. The interrupt mechanism adds negligible overhead via the Python trace function [S1, unofficial].
- **Memory Complexity:** Depends on the model and resolution [S1, unofficial]. Lower resolutions in `'low_move'` and `'low_static'` states reduce memory footprint [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the `vis_rays_per_sec` budget and `target_fps` [S1, unofficial].
- **Strengths:** Maintains target FPS during interaction; prevents partial frame display; simple state management [S1, unofficial].
- **Limitations:** Relies on Python trace function for interrupts, which may have performance implications in pure Python loops; resolution changes are discrete [S1, unofficial].
- **When to use:** Interactive volume rendering or Gaussian Splatting where user interaction (move, zoom) is frequent and frame rate consistency is critical [S1, unofficial].
- **When not to use:** Offline rendering where frame rate is not a constraint; systems where Python trace overhead is unacceptable [S1, unofficial].
## Background
The Render State Machine was introduced in the Gaussian-Splatting-Toolkit repository [S1, unofficial]. It is designed to handle the high computational cost of Gaussian Splatting rendering in interactive applications by adapting resolution based on user interaction [S1, unofficial]. The Adaptive Display Control Loop variant was developed for high-fidelity 3D reconstruction and interactive visualization of public art sculptures using neural radiance fields, deployed in a browser-based system using WebGL and Three.js [S2].
## Sources
[S1] Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, https://github.com/Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, fetched 2026-10-27 (unofficial)
[S2] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26
