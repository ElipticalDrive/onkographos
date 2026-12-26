# Stable Fluids (2D)

Also called: 2D Stable Fluids (Ex1601), GPU Stable Fluids 2D, Jos Stam's Stable Fluids 2D, Stable Fluids 2D Simulation Loop

## Overview
Stable Fluids (2D) is a GPU-based implementation of Jos Stam's Stable Fluids algorithm for simulating incompressible fluid dynamics, tracking density and velocity fields in two dimensions [S2, unofficial]. It differs from its sibling [Cellular Automata Simulation](13499-cellular-automata-simulation.md) by solving the Navier-Stokes equations via a projection method rather than discrete state transitions [S2, unofficial].

## How it works
The method advances the fluid state per frame by injecting user sources, updating velocity (diffusion, projection, advection), and updating density (diffusion, advection) [S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `_resolution`: `Vector2Int` defining grid width and height [S2, unofficial].
    *   `_diffusion`: Float controlling diffusion rate [S2, unofficial].
    *   `_addVelocity`: Float magnitude of velocity added per frame [S2, unofficial].
    *   `_addVelocityRadius`: Float radius for velocity addition [S2, unofficial].
    *   `_addDensity`: Float magnitude of density added per frame [S2, unofficial].
    *   `_addDensityRadius`: Float radius for density addition [S2, unofficial].
    *   Mouse position and button state (Button 0 for velocity, Button 1 for density) [S2, unofficial].
*   **Outputs:**
    *   `_displayTexture`: 4-channel texture for visualization [S2, unofficial].
    *   Internal simulation textures (see Layout) [S2, unofficial].

### Data Structures and Layout
All textures are allocated as `RWLinearRT` (read-write linear render textures) [S2, unofficial].

| Texture Variable | Channels | Purpose |
| :--- | :--- | :--- |
| `_displayTexture` | 4 (RGBA) | Final output for rendering [S2, unofficial]. |
| `_densityInTexture` | 3 (RGB) | Input density field [S2, unofficial]. |
| `_densityOutTexture` | 3 (RGB) | Output density field [S2, unofficial]. |
| `_velocityInTexture` | 2 (RG) | Input velocity field (x, y) [S2, unofficial]. |
| `_velocityOutTexture` | 2 (RG) | Output velocity field (x, y) [S2, unofficial]. |
| `_velocityTempTexture` | 2 (RG) | Temporary velocity buffer for advection [S2, unofficial]. |
| `_pressureInTexture` | 1 (R) | Input pressure field [S2, unofficial]. |
| `_pressureOutTexture` | 1 (R) | Output pressure field [S2, unofficial]. |
| `_divergenceTexture` | 1 (R) | Divergence field [S2, unofficial]. |

### Parameters and Formulas
*   **Alpha:** $\alpha = \Delta t \cdot D \cdot (W - 2) \cdot (H - 2)$
    *   $\Delta t$: `Time.deltaTime` [S2, unofficial].
    *   $D$: `_diffusion` [S2, unofficial].
    *   $W$: `_resolution.x` [S2, unofficial].
    *   $H$: `_resolution.y` [S2, unofficial].
*   **Beta:** $\beta = \frac{1}{1 + 4\alpha}$ [S2, unofficial].
*   **Thread Group Sizes:** Determined by querying `ComputeShader.GetKernelThreadGroupSizes` for `_advectionKernel`, `_setBoundsXKernel`, and `_setBoundsYKernel` [S2, unofficial].
*   **Dispatch Counts:** Calculated as $\lceil \frac{\text{Resolution}}{\text{ThreadGroupSize}} \rceil$ using `Mathf.CeilToInt` [S2, unofficial].

### Steps
1.  **Initialize State:** Allocate all textures as defined in the Layout section, reset simulation state, and calculate thread group sizes and dispatch counts [S2, unofficial].
2.  **Process Input:** Map mouse screen coordinates to grid coordinates: `scaledMousePosition = mousePosition / ScreenResolution * _resolution` [S2, unofficial]. If Mouse Button 1 is held, add density to `_densityOutTexture` at `scaledMousePosition` with magnitude `_addDensity` and radius `_addDensityRadius` [S2, unofficial]. If Mouse Button 0 is held, add velocity to `_velocityOutTexture` at `scaledMousePosition` with magnitude `_addVelocity` and radius `_addVelocityRadius` [S2, unofficial].
3.  **Compute Diffusion Parameters:** Calculate $\alpha$ and $\beta$ using the formula above and set `_Alpha`, `_Beta`, and `_DeltaTime` in the compute shader [S2, unofficial].
4.  **Update Velocity (`UpdateVelocity`):** Call `Diffuse(_velocityInTexture, _velocityOutTexture, setBounds=True)` which performs 10 Gauss-Seidel iterations, alternating between input and output textures, and applies boundary conditions [S2, unofficial]. Call `ProjectVelocity()` which computes divergence and an initial pressure guess, sets velocity bounds, then performs 10 Gauss-Seidel iterations to solve for pressure and correct the velocity field using the pressure gradient [S1]. Copy `_velocityOutTexture` to `_velocityInTexture` [S2, unofficial]. Call `Advect(_velocityInTexture, _velocityOutTexture, setBounds=True)` which copies `_velocityInTexture` to `_velocityTempTexture` to avoid binding conflicts, advects velocity using the temp texture, and applies boundary conditions [S2, unofficial]. Call `ProjectVelocity()` again to maintain incompressibility after advection [S2, unofficial].
5.  **Update Density (`UpdateDensity`):** Call `Diffuse(_densityInTexture, _densityOutTexture)` which performs 10 Gauss-Seidel iterations with `setBounds` defaulting to false [S2, unofficial]. Copy `_densityOutTexture` to `_densityInTexture` [S2, unofficial]. Call `Advect(_densityInTexture, _densityOutTexture)` which advects density using the current velocity field [S2, unofficial].
6.  **Display:** Copy `_densityOutTexture` to `_displayTexture` [S2, unofficial]. Apply optional post-processing in the display shader to un-premultiply alpha by `clamp(dst.rgb / dst.a, 0, 1)` if needed [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def allocate_texture(width, height, channels):
    """Allocates a flat list representing a 2D texture with given channels."""
    return [0.0] * (width * height * channels)

def copy_texture(dst, src):
    """Copies all elements from src to dst."""
    dst[:] = src[:]

def set_shader_param(shader, name, value):
    """Sets a scalar/vector parameter in the shader state."""
    shader[name] = value

def dispatch_kernel(kernel_name, thread_counts):
    """Simulates dispatching a compute kernel with given thread counts."""
    pass  # Kernel execution logic is handled by the GPU driver

def add_value_to_texture(target, position, value, radius, shader, thread_counts):
    """Adds a value to the texture around a position within a radius."""
    set_shader_param(shader, "_AddRadius", radius)
    set_shader_param(shader, "_AddPosition", [position[0], position[1]])
    set_shader_param(shader, "_AddValue", value)
    shader["_XOut"] = target
    dispatch_kernel("_addValueKernel", thread_counts)

def set_bounds(in_tex, out_tex, shader, thread_counts):
    """Applies boundary conditions to the texture."""
    dispatch_kernel("_setBoundsXKernel", thread_counts)
    dispatch_kernel("_setBoundsYKernel", thread_counts)

class StableFluids2D:
    def __init__(self, resolution, diffusion, shader):
        self.resolution = resolution
        self.diffusion = diffusion
        self.shader = shader
        
        # Allocate textures
        self.display_texture = allocate_texture(resolution[0], resolution[1], 4)
        self.density_in = allocate_texture(resolution[0], resolution[1], 3)
        self.density_out = allocate_texture(resolution[0], resolution[1], 3)
        self.velocity_in = allocate_texture(resolution[0], resolution[1], 2)
        self.velocity_out = allocate_texture(resolution[0], resolution[1], 2)
        self.velocity_temp = allocate_texture(resolution[0], resolution[1], 2)
        self.pressure_in = allocate_texture(resolution[0], resolution[1], 1)
        self.pressure_out = allocate_texture(resolution[0], resolution[1], 1)
        self.divergence = allocate_texture(resolution[0], resolution[1], 1)
        
        # Calculate thread counts (simplified from ComputeShader.GetKernelThreadGroupSizes)
        self.thread_counts = [8, 8, 1]
        
        self.reset()

    def reset(self):
        """Resets all simulation textures to zero."""
        for tex in [self.density_in, self.density_out, self.velocity_in, 
                    self.velocity_out, self.velocity_temp, self.pressure_in, 
                    self.pressure_out, self.divergence]:
            tex[:] = [0.0] * len(tex)

    def update(self, dt, mouse_position, mouse_buttons):
        # 1. Input Handling
        screen_res = [1920, 1080]  # Placeholder for actual screen resolution
        scaled_mouse = [mouse_position[0] / screen_res[0] * self.resolution[0],
                        mouse_position[1] / screen_res[1] * self.resolution[1]]
        
        if mouse_buttons.button_1:
            add_value_to_texture(self.density_out, scaled_mouse, 
                                 [self.add_density, 0.0, 0.0, 0.0], 
                                 self.add_density_radius, self.shader, self.thread_counts)
        
        if mouse_buttons.button_0:
            add_value_to_texture(self.velocity_out, scaled_mouse, 
                                 [self.add_velocity, 0.0, 0.0, 0.0], 
                                 self.add_velocity_radius, self.shader, self.thread_counts)
            
        # 2. Compute Parameters
        alpha = dt * self.diffusion * (self.resolution[0] - 2) * (self.resolution[1] - 2)
        beta = 1.0 / (1.0 + 4.0 * alpha)
        
        set_shader_param(self.shader, "_Alpha", alpha)
        set_shader_param(self.shader, "_Beta", beta)
        set_shader_param(self.shader, "_DeltaTime", dt)
        
        # 3. Update Velocity
        self.update_velocity()
        
        # 4. Update Density
        self.update_density()
        
        # 5. Display
        copy_texture(self.display_texture, self.density_out)

    def update_velocity(self):
        # Diffuse velocity
        self.diffuse(self.velocity_in, self.velocity_out, set_bounds=True)
        
        # Project velocity (make divergence-free)
        self.project_velocity()
        
        # Copy output to input for next step
        copy_texture(self.velocity_in, self.velocity_out)
        
        # Advect velocity
        # Copy to temp to avoid binding conflict on Windows
        copy_texture(self.velocity_temp, self.velocity_in)
        self.advect(self.velocity_in, self.velocity_out, velocity_field=self.velocity_temp, set_bounds=True)
        
        # Project again
        self.project_velocity()

    def update_density(self):
        # Diffuse density
        self.diffuse(self.density_in, self.density_out)
        
        # Copy output to input
        copy_texture(self.density_in, self.density_out)
        
        # Advect density
        self.advect(self.density_in, self.density_out)

    def diffuse(self, in_tex, out_tex, set_bounds=False):
        for k in range(10):
            # Iteration 1
            self.shader["_XIn"] = out_tex
            self.shader["_XOut"] = in_tex
            dispatch_kernel("_diffusionKernel", self.thread_counts)
            
            # Iteration 2
            self.shader["_XIn"] = in_tex
            self.shader["_XOut"] = out_tex
            dispatch_kernel("_diffusionKernel", self.thread_counts)
            
            if set_bounds:
                set_bounds(in_tex, out_tex, self.shader, self.thread_counts)

    def project_velocity(self):
        # Part 1: Compute divergence and initial pressure
        self.shader["_PressureOut"] = self.pressure_out
        self.shader["_Divergence"] = self.divergence
        self.shader["_Velocity"] = self.velocity_out
        dispatch_kernel("_projectionPt1Kernel", self.thread_counts)
        set_bounds(self.velocity_in, self.velocity_out, self.shader, self.thread_counts)
        
        # Part 2: Gauss-Seidel for pressure
        for k in range(10):
            self.shader["_Divergence"] = self.divergence
            # Projection Pt2 kernel dispatch and texture binding details not provided in sources
            pass

    def advect(self, in_tex, out_tex, velocity_field=None, set_bounds=False):
        if velocity_field is None:
            velocity_field = self.velocity_temp
            
        self.shader["_Velocity"] = velocity_field
        self.shader["_XIn"] = in_tex
        self.shader["_XOut"] = out_tex
        dispatch_kernel("_advectionKernel", self.thread_counts)
        
        if set_bounds:
            set_bounds(in_tex, out_tex, self.shader, self.thread_counts)
```

### Edge Cases and Pitfalls
*   **Windows Binding Conflict:** On Windows machines, binding the velocity texture to both `_Velocity` and `_XIn` buffers simultaneously in the advection kernel breaks the simulation [S2, unofficial]. The implementation must copy `_velocityInTexture` to `_velocityTempTexture` and use the temp texture for the advection kernel [S2, unofficial].
*   **Precision:** The use of `RenderTexture` and floating-point formats may introduce precision errors, especially at high resolutions or with large time steps [S2, unofficial]. The sources do not specify the exact floating-point format used for the textures [S2, unofficial].
*   **Boundary Conditions:** The `SetBounds` function is called after diffusion and advection [S2, unofficial]. The specific boundary conditions (e.g., no-slip, free-slip) are not detailed in the provided snippets, but are critical for correct simulation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The diffusion and projection steps involve 10 Gauss-Seidel iterations each [S2, unofficial]. Advection is a single pass [S2, unofficial]. The total time per frame is proportional to the grid size $W \times H$ and the number of iterations (constant 10 for diffusion/projection) [S2, unofficial].
*   **Memory Complexity:** $O(W \times H)$ for storing density, velocity, pressure, and divergence fields [S2, unofficial]. Specifically, 9 textures are allocated [S2, unofficial].
*   **Performance:** The method is GPU-accelerated using Compute Shaders [S2, unofficial]. Performance scales with resolution and thread group size [S2, unofficial].
*   **Limitations:** 2D only; requires careful handling of texture bindings on certain platforms (Windows) [S2, unofficial].

## Background
The method is based on Jos Stam's Stable Fluids algorithm [G]. The specific implementation described here is a GPU-based adaptation for 2D, as seen in the repository `matthiasbroske/GPUStableFluids` [S2, unofficial]. It is included in the Chapter 16 fluid simulation demo series [S1].

## Sources
[S1] Part4 Chapter16 Fluid Simulation Demo, https://github.com/Razria93/Graphics_Study_Archive/issues/33, fetched 2026-10-26
[S2] matthiasbroske/GPUStableFluids, https://github.com/matthiasbroske/GPUStableFluids, fetched 2026-11-16 (unofficial)
