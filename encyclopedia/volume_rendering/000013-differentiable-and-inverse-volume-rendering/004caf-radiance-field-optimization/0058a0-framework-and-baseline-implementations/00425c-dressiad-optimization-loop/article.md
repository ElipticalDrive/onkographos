# DressiAD Optimization Loop

Also called: Dressi-AD Computational Graph Execution, DressiAD Training Loop, Optimization Loop

## Overview
The DressiAD Optimization Loop is a define-and-run differentiable rendering optimization procedure that constructs a computational graph, marks variables for gradient tracking, and executes forward/backward passes with Stochastic Gradient Descent (SGD) [S1]. It is distinguished from general-purpose automatic differentiation libraries by its integration with Vulkan command submission and reactive shader packing, allowing it to optimize scene parameters (such as vertex positions and normal maps) directly on the GPU [S1].

## How it works
The method operates in two phases: setup and iteration [S1]. The setup phase builds the computational graph and configures the optimizer [S1]. The iteration phase executes forward rendering, computes loss, constructs the backward pass, and updates parameters [S1].

### Inputs and Outputs
**Inputs:**
*   Scene data: Vertex positions, UVs, faces, model/view/projection matrices, environment map, albedo, metallic, roughness, normal maps, and background [S1].
*   Target image: The ground-truth image to match [S1].
*   HardSoftRas parameters: $K$ (number of peeling), $r$ (radius), $\sigma$ (blending parameter), $\delta$ (silhouette edge width) [S1].
*   Learning rate: $lr$ [S1].
*   Training schedule parameters: $E$ (total epochs), $V$ (set of sensors/views), $T$ (transformation function), $f$ (PBDR function), $L$ (loss function), $O$ (optimizer), $\pi$ (parameters), $S$ (scene), $I_v$ (target image for view $v$), $render_v$ (rendered image for view $v$) [S2, unofficial].

**Outputs:**
*   Optimized scene data (e.g., updated vertex positions and normal textures) [S1].

### Data Structures
**CpuImage:**
A simple buffer representing a 2D image used to store scene data on the CPU [S1]. It holds vertex positions, UVs, faces, matrices, environment maps, albedo, metallic, roughness, normals, and background [S1].

**Variable:**
A data structure representing inputs and outputs of functions in the computational graph [S1].
*   **Fields:**
    *   `type`: Enum indicating data type (`VEC3`, `VEC2`, `IVEC3`, `MAT4`, `FLOAT`, `VEC4`) [S1].
    *   `size`: Dimensions of the variable [S1].
    *   `requires_grad`: Boolean flag indicating if the variable is an optimization target [S1].
    *   `dirty`: Boolean flag indicating if the variable has changed [S1].

### Parameters
*   $lr$: Learning rate for the SGD optimizer. Typical value: $0.01$ [S1].
*   $K$: Number of peeling steps for HardSoftRas. Typical value: $2$ [S1].
*   $r$: Radius parameter for HardSoftRas. Typical value: $0.01$ [S1].
*   $\sigma$: Blending parameter for HardSoftRas. Calculated as $r / 7$ [S1].
*   $\delta$: Silhouette edge width for HardSoftRas. Equal to $r$ [S1].
*   $E$: Total number of epochs [S2, unofficial].
*   $V$: Set of sensors/views [S2, unofficial].
*   $T$: Transformation function applied to parameters (e.g., remeshing for geometry, clamping for materials) [S2, unofficial].
*   $f$: Physically Based Differentiable Rendering (PBDR) function [S2, unofficial].
*   $L$: Loss function [S2, unofficial].
*   $O$: Optimizer [S2, unofficial].
*   $\pi$: Parameters [S2, unofficial].
*   $S$: Scene [S2, unofficial].
*   $I_v$: Target image for sensor/view $v$ [S2, unofficial].
*   $render_v$: Rendered image for sensor/view $v$ [S2, unofficial].

### Steps
1.  **Initialize Renderer:** Create a renderer instance [S1].
2.  **Load Scene:** Load scene data from files into CPU memory as `CpuImage` buffers [S1].
3.  **Build Graph:** Call `BuildBasicRenderGraph` with scene variables and HardSoftRas parameters ($K, r, \sigma, \delta$) to construct the forward computational graph [S1].
4.  **Mark Targets:** Set the `requires_grad` flag for variables to be optimized (e.g., vertex positions, normal maps) using `setRequiresGrad` [S1].
5.  **Compute Loss:** Calculate the L1 loss between the target image and the rendered image: $L = \text{Mean}(|I_{\text{target}} - I_{\text{rendered}}|)$ [S1].
6.  **Configure Optimizer:** Set the loss variable and an SGD optimizer function to the `DressiAD` instance [S1].
7.  **Iterate:** For each iteration:
    a.  Check if any input variable has changed dirty flags. If so, reset `m_graph_static_cnt` to 0 [S1].
    b.  If `m_graph_static_cnt` equals `FAST_REBUILD_COUNT`, set `m_init_status` to `InitStatus::STAGE` [S1].
    c.  If `m_graph_static_cnt` equals `FULL_REBUILD_COUNT`, set `m_init_status` to `InitStatus::SUBSTAGE` [S1].
    d.  Execute `execStep()` to perform the forward/backward pass [S1].
    e.  Submit Vulkan commands via `VkQueueSubmit(m_vk_cmd_buf)` [S1].
    f.  Mark all input variables as clean recursively [S1].
    g.  Set `m_init_status` to `FINISHED` [S1].
8.  **Save:** Save the optimized scene data (e.g., as a GLTF file) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures
class Variable:
    def __init__(self, name, data_type, size):
        self.name = name
        self.type = data_type
        self.size = size
        self.requires_grad = False
        self.dirty = False

def build_render_graph(vtx_pos, vtx_uv, faces, model_mat, view_mat, prj_mat,
                       env_img, albedo, metallic, roughness, normal, background,
                       K, r, sigma, delta):
    # Constructs the forward computational graph using HardSoftRas parameters
    # Returns the rendered image variable
    return Variable("rendered_img", "VEC4", size=(height, width))

def compute_l1_loss(target_img, rendered_img):
    # Computes Mean(Abs(target - rendered))
    return Variable("loss", "FLOAT", size=(1, 1))

def sgd_optimizer(xs, gxs, lr):
    # Updates parameters: x_new = x - g * lr
    return [x - g * lr for x, g in zip(xs, gxs)]

def is_any_variable_dirty_changed(input_vars):
    return any(v.dirty for v in input_vars)

def submit_vulkan_commands(command_buffer):
    # Executes VkQueueSubmit(m_vk_cmd_buf)
    pass

def mark_clean_recursively(input_vars):
    for v in input_vars:
        v.dirty = False

def save_scene(renderer, filename):
    # Saves optimized data as a GLTF file
    pass

# Setup Phase
renderer = Variable("renderer", "OBJECT", size=(1, 1))
renderer.load_scene("initial_scene.gltf", "target_img.png")

# HardSoftRas parameters
K = 2
r = 0.01
sigma = r / 7.0
delta = r
lr = 0.01

# Build computational graph
vtx_pos = Variable("vtx_pos", "VEC3", size=(num_verts, 1))
vtx_uv = Variable("vtx_uv", "VEC2", size=(num_verts, 1))
faces = Variable("faces", "IVEC3", size=(num_faces, 1))
model_mat = Variable("model_mat", "MAT4", size=(1, 1))
view_mat = Variable("view_mat", "MAT4", size=(1, 1))
prj_mat = Variable("prj_mat", "MAT4", size=(1, 1))
env_img = Variable("env_img", "VEC4", size=(width, height))
albedo = Variable("albedo", "VEC4", size=(width, height))
metallic = Variable("metallic", "FLOAT", size=(width, height))
roughness = Variable("roughness", "FLOAT", size=(width, height))
normal = Variable("normal", "VEC3", size=(width, height))
background = Variable("background", "VEC4", size=(width, height))
target_img = Variable("target", "VEC4", size=(width, height))

rendered_img = build_render_graph(vtx_pos, vtx_uv, faces, model_mat, view_mat, prj_mat,
                                  env_img, albedo, metallic, roughness, normal, background,
                                  K, r, sigma, delta)

# Compute L1 Loss
loss = compute_l1_loss(target_img, rendered_img)

# Configure DressiAD
dressi_ad = Variable("dressi_ad", "OBJECT", size=(1, 1))
dressi_ad.set_loss_var(loss)
dressi_ad.set_optimizer(lambda xs, gxs: sgd_optimizer(xs, gxs, lr))

# Mark optimization targets
vtx_pos.requires_grad = True
normal.requires_grad = True

# Optimization Loop
input_vars = [vtx_pos, normal]
graph_static_cnt = 0
# FAST_REBUILD_COUNT and FULL_REBUILD_COUNT values are not given in the sources.
FAST_REBUILD_COUNT = None
FULL_REBUILD_COUNT = None
InitStatus = {"BACKWARD": 0, "STAGE": 1, "SUBSTAGE": 2, "FINISHED": 3}
init_status = InitStatus["BACKWARD"]

for iteration in range(1000):
    # Check dirty flags
    if is_any_variable_dirty_changed(input_vars):
        graph_static_cnt = 0

    # Check rebuild conditions
    if FAST_REBUILD_COUNT is not None and graph_static_cnt == FAST_REBUILD_COUNT:
        init_status = InitStatus["STAGE"]
    elif FULL_REBUILD_COUNT is not None and graph_static_cnt == FULL_REBUILD_COUNT:
        init_status = InitStatus["SUBSTAGE"]

    # Execute step
    dressi_ad.exec_step()

    # Submit Vulkan commands
    submit_vulkan_commands(command_buffer)

    # Mark clean
    mark_clean_recursively(input_vars)

    init_status = InitStatus["FINISHED"]
    graph_static_cnt += 1

# Save results
save_scene(renderer, "optimized_scene.gltf")
```

### Edge Cases and Pitfalls
*   **Dirty Flags:** The loop checks for dirty flags to determine if the graph needs rebuilding. If input variables change frequently, the graph may be rebuilt often, impacting performance [S1].
*   **Rebuild Counts:** `FAST_REBUILD_COUNT` and `FULL_REBUILD_COUNT` are thresholds for triggering graph or stage rebuilds within the `DressiAD` optimization loop [S1]. The exact values for these constants are not specified in the sources.
*   **Precision:** The sources do not specify floating-point precision requirements, but Vulkan shaders typically use `float` (32-bit) [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method uses Vulkan for command execution, which allows for efficient GPU utilization [S1].
*   **Strengths:** Define-and-run approach allows for dynamic graph construction. Integration with Vulkan enables hardware-accelerated rendering and optimization [S1].
*   **Limitations:** The method is specific to the Dressi renderer and its HardSoftRas implementation [S1].
*   **When to use:** When optimizing vertex positions and normal maps using differentiable rendering with HardSoftRas [S1].
*   **When not to use:** Not given in the sources.

## Background
The DressiAD Optimization Loop is part of the Dressi system, a hardware-agnostic differentiable renderer [S1]. It was introduced in the paper "Dressi: A Hardware‐Agnostic Differentiable Renderer with Reactive Shader Packing and Soft Rasterization" [S1]. The system uses a define-and-run approach similar to PyTorch and TensorFlow but is specialized for differentiable rendering [S1].

## Sources
[S1] Dressi: A Hardware‐Agnostic Differentiable Renderer with Reactive Shader Packing and Soft Rasterization, https://doi.org/10.1111/cgf.14455, fetched 2026-10-29
[S2] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
