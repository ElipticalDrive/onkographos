# DressiAD Optimization Loop

Also called: Dressi-AD Computational Graph Execution, DressiAD Training Loop, Optimization Loop

## Overview
The DressiAD Optimization Loop is a define-and-run differentiable rendering optimization procedure that constructs a computational graph, marks variables for gradient tracking, and executes forward and backward passes with Stochastic Gradient Descent (SGD) [S1]. It builds on the fundamental execution model defined in [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md) [G]. Unlike general-purpose automatic differentiation libraries, DressiAD packs the computational graph into Vulkan stages for efficient hardware execution [S1]. It differs from the [Training & Optimization Protocol](12939-training-optimization-protocol.md) by tightly coupling rendering graph construction, backward pass generation, and GPU command submission into a single loop optimized for reactive shader packing [S1].

## How it works
### Inputs and Outputs
Inputs include scene data files (e.g., `.gltf`, `.png`) containing vertex positions, UVs, faces, matrices, environment map, albedo, metallic, roughness, normal, and background [S1]. The loop also requires a target image for loss comparison [S1]. HardSoftRas parameters are provided: $K$ (number of peeling), $r$ (radius), $\sigma$ (blending, $\sigma = r/7$), and $\delta$ (silhouette edge width, $\delta = r$) [S1]. The learning rate $lr$ is typically $0.01$ [S1]. The output is the optimized scene data saved as a GLTF file [S1].

### Data Structures
`CpuImage` is a simple buffer representing a 2D image used to store scene data [S1]. `Variable` is a data structure representing inputs and outputs of functions in the computational graph [S1]. It contains a `type` field (`VEC3`, `VEC2`, `IVEC3`, `MAT4`, `FLOAT`, `VEC4`), a `size` field, a `requires_grad` flag, a `dirty` flag, and a `creator` reference [S1]. The `DressiAD` instance manages optimization state with members `m_loss_var`, `m_optimizer`, `m_input_vars`, `m_graph_static_cnt`, `m_init_status`, and `m_vk_cmd_buf` [S1].

### Parameters
$lr$ is the learning rate for SGD, typically $0.01$ [S1]. $K$ is the number of peeling for HardSoftRas, typically $2$ [S1]. $r$ is the radius parameter for HardSoftRas, typically $0.01$ [S1]. $\sigma$ is the blending parameter for HardSoftRas, defined as $\sigma = r / 7$ [S1]. $\delta$ is the silhouette edge width for HardSoftRas, defined as $\delta = r$ [S1]. Additional parameters from baseline experiments include $T$ (transformation function, e.g., remeshing or clamping), $f$ (PBDR function), $L$ (loss function), $O$ (optimizer), $\pi$ (parameters), $V$ (set of sensors/views), and $E$ (total epochs) [S2, unofficial].

### Steps
1. Create a renderer instance and load scene data from files into CPU memory as `CpuImage` objects [S1].
2. Build a computational graph by calling `BuildBasicRenderGraph` with scene variables and HardSoftRas parameters [S1].
3. Mark vertex positions and normal textures as optimization targets using `requires_grad` flags [S1].
4. Compute L1 loss between the target image and rendered image [S1].
5. Set the loss variable and an SGD optimizer to the DressiAD instance [S1].
6. Execute optimization iterations: check if any input variable has dirty flags, and if so, reset `m_graph_static_cnt` to 0 [S1].
7. If `m_graph_static_cnt` equals `FAST_REBUILD_COUNT`, set `m_init_status` to `STAGE` [S1].
8. If `m_graph_static_cnt` equals `FULL_REBUILD_COUNT`, set `m_init_status` to `SUBSTAGE` [S1].
9. Call `execStep()` to perform forward/backward pass, traverse the graph, pack it into Vulkan stages, and execute commands [S1].
10. Mark all input variables as clean recursively and set `m_init_status` to `FINISHED` [S1].
11. Save the optimized results as a GLTF file [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class DressiBasicRenderer:
    def __init__(self):
        self.dressi_ad = DressiAD()
        self.var_map = {}
        self.img_map = {}
        self.is_sent = False

    def load_scene(self, scene_file, target_img_file):
        self.img_map["vtx_pos"] = CpuImage.from_file(scene_file, "vtx_pos")
        self.img_map["normal"] = CpuImage.from_file(scene_file, "normal")
        self.img_map["target"] = CpuImage.from_file(target_img_file)
        for name, img in self.img_map.items():
            self.var_map[name] = Variable(type=img.get_type(), size=img.get_size())

    def build_graph(self, K, r, sigma, delta, lr):
        rendered_img = BuildBasicRenderGraph(
            self.var_map["vtx_pos"], self.var_map["vtx_uv"], self.var_map["faces"],
            self.var_map["model_mat"], self.var_map["view_mat"],
            self.var_map["prj_mat"], self.var_map["env_img"],
            self.var_map["albedo"], self.var_map["metallic"],
            self.var_map["roughness"], self.var_map["normal"],
            self.var_map["background"], K, r, sigma, delta
        )
        loss = F.mean(F.abs(self.var_map["target"] - rendered_img))
        self.dressi_ad.set_loss_var(loss)
        self.dressi_ad.set_optimizer(lambda xs, gxs: [x - g * lr for x, g in zip(xs, gxs)])

    def set_requires_grad(self, name):
        self.var_map[name].set_requires_grad_recursively()

    def exec_step(self):
        if not self.is_sent:
            for name, var in self.var_map.items():
                if name in self.img_map:
                    self.send_img(var, self.img_map[name])
            self.is_sent = True
        if is_any_variable_dirty_changed(self.dressi_ad.input_vars):
            self.dressi_ad.graph_static_cnt = 0
        if self.dressi_ad.graph_static_cnt == FAST_REBUILD_COUNT:
            self.dressi_ad.init_status = InitStatus.STAGE
        elif self.dressi_ad.graph_static_cnt == FULL_REBUILD_COUNT:
            self.dressi_ad.init_status = InitStatus.SUBSTAGE
        self.dressi_ad.exec_step()
        for v in self.dressi_ad.input_vars:
            v.set_dirty_recursively(False)
        self.dressi_ad.init_status = InitStatus.FINISHED
        self.dressi_ad.graph_static_cnt += 1

    def save_scene(self, output_file):
        pass

class DressiAD:
    def __init__(self):
        self.loss_var = None
        self.optimizer = None
        self.input_vars = []
        self.graph_static_cnt = 0
        self.init_status = InitStatus.BACKWARD
        self.vk_cmd_buf = None

    def set_loss_var(self, loss_var):
        self.loss_var = loss_var
        self.init_status = InitStatus.BACKWARD

    def set_optimizer(self, optimizer_func):
        self.optimizer = optimizer_func

    def exec_step(self):
        input_vars, input_grad_vars = self.build_backward(self.loss_var)
        updated_vars = self.optimizer(input_vars, input_grad_vars)
        VkQueueSubmit(self.vk_cmd_buf)

    def build_backward(self, loss_var):
        fwd_bwds_map = {}
        func_queue = [loss_var.get_creator()]
        fwd_bwds_map[loss_var] = [F.float(1.0)]
        while func_queue:
            func = func_queue.pop()
            inputs, grads = func.build_bwd(fwd_bwds_map[func.output])
            for x, gx in zip(inputs, grads):
                if x not in fwd_bwds_map:
                    fwd_bwds_map[x] = []
                fwd_bwds_map[x].append(gx)
                if x.get_creator():
                    func_queue.append(x.get_creator())
        input_vars = []
        input_grad_vars = []
        for x, gxs in fwd_bwds_map.items():
            input_vars.append(x)
            input_grad_vars.append(F.sum_pixel_wise(gxs))
        return input_vars, input_grad_vars

class F:
    @staticmethod
    def mean(x): return x
    @staticmethod
    def abs(x): return x
    @staticmethod
    def float(v): return v
    @staticmethod
    def sum_pixel_wise(gxs): return gxs[0] if gxs else 0
```

### Edge Cases and Pitfalls
Dirty flags trigger graph rebuilds when input variables change [S1]. Floating-point precision in GPU shaders may affect gradient accuracy [G]. HardSoftRas parameters ($K, r, \sigma, \delta$) are defined by the system but specific tuning guidelines are not provided in the sources [S1].

## Operating characteristics
Time complexity is not given in the sources. Memory complexity is not given in the sources. The method is used in Dressi for differentiable rendering optimization of vertex positions and normal maps [S1].

## Background
The DressiAD Optimization Loop was introduced in the Dressi system, a hardware-agnostic differentiable renderer with reactive shader packing and soft rasterization [S1]. It was developed to provide a PyTorch-like interface for differentiable rendering while leveraging GPU hardware for efficiency [S1]. The system uses a define-and-run approach, similar to PyTorch and TensorFlow, but is specialized for differentiable rendering tasks [S1].

## Sources
[S1] Dressi: A Hardware‐Agnostic Differentiable Renderer with Reactive Shader Packing and Soft Rasterization, https://doi.org/10.1111/cgf.14455, fetched 2026-10-29
[S2] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
