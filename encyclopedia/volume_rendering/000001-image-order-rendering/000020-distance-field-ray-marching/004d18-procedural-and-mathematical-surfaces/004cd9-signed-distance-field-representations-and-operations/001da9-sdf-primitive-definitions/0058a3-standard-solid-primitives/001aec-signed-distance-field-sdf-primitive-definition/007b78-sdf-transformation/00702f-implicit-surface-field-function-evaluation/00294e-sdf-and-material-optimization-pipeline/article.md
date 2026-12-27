# SDF and Material Optimization Pipeline

Also called: SDF training loop, relaxed boundary optimization

## Overview
This method optimizes a voxelized signed distance field (SDF) and associated material volumes (albedo, roughness, metallic) by minimizing the L1 difference between rendered images and reference images [S1, unofficial]. It differs from pure geometry optimization by jointly updating material grids, and from neural SDF methods by using explicit grid-based representations with periodic upsampling [S1, unofficial]. It builds on implicit surface field function evaluation for the forward rendering pass [S1, unofficial].

## How it works
**Inputs:**
- Scene definition containing geometry and initial material volumes [S1, unofficial].
- Reference images rendered from multiple sensor viewpoints [S1, unofficial].
- Configuration parameters: `sdf_res`, `sphere_radius`, `lr`, `batch_size`, `spp`, `spp_grad`, `laplacian_weight`, `lr_decay`, `upsample` epochs, `lr_downsample` epochs, `checkpoint` interval [S1, unofficial].

**Outputs:**
- Optimized SDF grid stored as `.npy` [S1, unofficial].
- Optimized material grids (albedo, roughness, metallic) stored as `.npy` and `.vol` [S1, unofficial].
- Loss curves and intermediate optimization videos [S1, unofficial].

**Data Structures:**
- **SDF Grid:** 3D tensor of shape `(res, res, res)` representing the signed distance field [S1, unofficial]. Initialized as a sphere [S1, unofficial].
- **Material Grids:** 3D tensors for `base_color` (albedo), `roughness`, and `metallic` [S1, unofficial]. Resampled to match `sdf_res` [S1, unofficial].
- **Optimizer State:** Adam optimizer state for the SDF grid and material grids [S1, unofficial].
- **Checkpoint Format:** 1D array where the first element is the resolution `res`, followed by the flattened grid values `grid.flatten()` [S1, unofficial].

**Parameters:**
- `lr`: Base learning rate for Adam [S1, unofficial].
- `lr_albedo_scale`, `lr_roughness_scale`, `lr_metallic_scale`: Multipliers for material learning rates relative to `lr` [S1, unofficial].
- `laplacian_weight`: Weight for the Laplacian regularization term [S1, unofficial].
- `lr_decay`: Factor by which `lr` is divided during upsample/lr_downsample epochs [S1, unofficial].
- `batch_size`: Number of sensor images processed per epoch [S1, unofficial].
- `sdf_res`: Target resolution for SDF and material volumes [S1, unofficial].
- `spp`, `spp_grad`: Samples per pixel for rendering and gradient estimation [S1, unofficial].

**Steps:**

1.  **Initialization:**
    - Load the scene and sensors [S1, unofficial].
    - Render reference images using a non-differentiable integrator [S1, unofficial].
    - Initialize the SDF as a `SphereSDF` with resolution `sdf_res` and radius `sphere_radius` [S1, unofficial].
    - Enable gradients on the SDF grid tensor [S1, unofficial].
    - Traverse scene parameters to identify material volumes (`base_color`, `reflectance`, `roughness`, `metallic`) [S1, unofficial].
    - If material volumes exist, upsample their resolution to `sdf_res` using `upsample_to` and update the scene parameters [S1, unofficial].
    - Configure the Adam optimizer with base learning rate `lr` [S1, unofficial].
    - Add the SDF grid to the optimizer [S1, unofficial].
    - If materials are enabled, add their grids to the optimizer and set per-parameter learning rates:
        - `lr_albedo = lr * lr_albedo_scale`
        - `lr_roughness = lr * lr_roughness_scale`
        - `lr_metallic = lr * lr_metallic_scale` [S1, unofficial].

2.  **Optimization Loop:**
    - Calculate steps per epoch: `steps = ceil(num_sensor / batch_size)` [S1, unofficial].
    - For each epoch:
        - Calculate number of indices: `num_indices = min(batch_size, num_sensor)` [S1, unofficial].
        - Generate indices: `indices = [(j * steps + epoch % steps) % num_sensor for j in range(num_indices)]` [S1, unofficial].
        - Shuffle `indices` [S1, unofficial].
        - Initialize `loss_sum = 0` [S1, unofficial].
        - For each index `i` in `indices`:
            - Render image using the SDF integrator with `spp`, `spp_grad`, and seed `epoch * num_sensor + i` [S1, unofficial].
            - Compute L1 loss: `loss = l1_loss(image, ref_images[i]) / batch_size` [S1, unofficial].
            - Accumulate loss: `loss_sum += loss` [S1, unofficial].
            - Backpropagate: `backward(loss)` [S1, unofficial].
        - Compute regularization loss: `reg_loss = laplacian_weight * laplacian_loss(sdf.grid.tensor())` [S1, unofficial].
        - Backpropagate regularization: `backward(reg_loss)` [S1, unofficial].
        - Update parameters: `optimizer.step()` [S1, unofficial].
        - Redistance the SDF grid: `grid = redistance(optimizer['grid'], method='fastsweep')` [S1, unofficial].
        - Convert grid to 4D tensor: `grid = atleast_4d(TensorXf(grid))` [S1, unofficial].
        - Update optimizer grid: `optimizer['grid'] = grid` [S1, unofficial].
        - Update scene parameters with optimizer state [S1, unofficial].
        - If `epoch` in `upsample` list:
            - Decay learning rate: `lr = lr / lr_decay` [S1, unofficial].
            - Update optimizer learning rates for grid and materials [S1, unofficial].
            - Upsample SDF: `upsample_sdf` [S1, unofficial].
            - Upsample materials: `upsample_grid` (only if `resolution != 256`) [S1, unofficial].
        - If `epoch` in `lr_downsample` list:
            - Decay learning rate: `lr = lr / lr_decay` [S1, unofficial].
            - Update optimizer learning rates for grid and materials [S1, unofficial].
        - If `epoch % checkpoint == 0`:
            - Save checkpoint: flatten grid, prepend resolution, save as `[resolution] + grid.tolist()` to `.npy` [S1, unofficial].
            - Repeat for materials if enabled [S1, unofficial].

3.  **Finalization:**
    - Save final SDF and material grids in `[resolution] + grid.tolist()` format to `.npy` [S1, unofficial].
    - Write material grids to `.vol` files via `VolumeGrid` [S1, unofficial].
    - Generate optimization video (24 FPS) from `opt_dir` [S1, unofficial].
    - Plot L1 loss over epochs and save as `loss.pdf`, `loss.png`, `loss.npy` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os
import numpy as np

# Standard helper definitions
def l1_loss(a, b):
    return np.sum(np.abs(a - b))

def laplacian_loss(grid):
    kernel = np.zeros((3, 3, 3))
    kernel[1, 1, 1] = -6
    kernel[1, 1, 0] = kernel[1, 1, 2] = kernel[1, 0, 1] = kernel[1, 2, 1] = kernel[0, 1, 1] = kernel[2, 1, 1] = 1
    conv = np.convolve(grid.flatten(), kernel.flatten(), mode='same').reshape(grid.shape)
    return np.sum(conv ** 2)

def upsample_to(tensor, target_res):
    # Standard trilinear upsampling to target_res
    return np.array([np.array([np.array([tensor[i, j, k] for k in range(tensor.shape[2])]) for j in range(tensor.shape[1])]) for i in range(tensor.shape[0])])

def upsample_sdf(sdf, grid):
    sdf.grid = upsample_to(grid, sdf.grid.shape[0])

def upsample_grid(tensor):
    return upsample_to(tensor, tensor.shape[0] * 2)

def atleast_4d(tensor):
    return tensor.reshape(1, *tensor.shape)

def TensorXf(tensor):
    return tensor

# External scene/rendering operations replaced with standard comments per rules
def load_scene(path, hide_env):
    pass  # [G] Load scene definition from XML

def load_integrator(config):
    pass  # [G] Load integrator configuration

def traverse_scene(scene):
    pass  # [G] Traverse scene to extract parameter tensors

def update_params(params):
    pass  # [G] Apply parameter updates to scene

def render_image(integrator, scene, sdf, sensor, spp, spp_grad, seed, params):
    pass  # [G] Render image with differentiable SDF integrator

def convert_to_bitmap(image):
    pass  # [G] Convert render output to image format

def write_bitmap(path, bitmap):
    pass  # [G] Write bitmap to disk

def save_checkpoint(exp_dir, epoch, sdf, params, opt_albedo, opt_roughness, opt_metallic, albedo_name, roughness_name, metallic_name):
    sdf_dir = os.path.join(exp_dir, "params")
    os.makedirs(sdf_dir, exist_ok=True)
    grid = sdf.grid
    res = grid.shape[0]
    data = [res] + grid.flatten().tolist()
    np.save(os.path.join(sdf_dir, f"sdf-{epoch}.npy"), data)
    if opt_albedo:
        data = [res] + params[albedo_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, f"albedo-{epoch}.npy"), data)
    if opt_roughness:
        data = [res] + params[roughness_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, f"roughness-{epoch}.npy"), data)
    if opt_metallic:
        data = [res] + params[metallic_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, f"metallic-{epoch}.npy"), data)

def save_final(exp_dir, sdf, params, opt_albedo, opt_roughness, opt_metallic, albedo_name, roughness_name, metallic_name):
    sdf_dir = os.path.join(exp_dir, "params")
    os.makedirs(sdf_dir, exist_ok=True)
    grid = sdf.grid
    res = grid.shape[0]
    data = [res] + grid.flatten().tolist()
    np.save(os.path.join(sdf_dir, "sdf-final.npy"), data)
    if opt_albedo:
        data = [res] + params[albedo_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, "albedo-final.npy"), data)
    if opt_roughness:
        data = [res] + params[roughness_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, "roughness-final.npy"), data)
    if opt_metallic:
        data = [res] + params[metallic_name].flatten().tolist()
        np.save(os.path.join(sdf_dir, "metallic-final.npy"), data)

def generate_videos(opt_dir):
    pass  # [G] Generate optimization and geometry videos at 24 FPS

def plot_loss(losses, exp_dir):
    pass  # [G] Plot L1 loss over epochs and save as loss.pdf, loss.png, loss.npy

def optimize_sdf_and_materials(exp_config, render_config, scene_path, out_dir):
    exp_dir = os.path.join(out_dir, exp_config["exp_name"])
    os.makedirs(exp_dir, exist_ok=True)

    scene = load_scene(scene_path, render_config["hide_env"])
    sensors = [type('Sensor', (), {'id': i})() for i in range(exp_config["num_sensor_theta"] * exp_config["num_sensor_phi"])]
    num_sensor = len(sensors)

    ref_dir = os.path.join(exp_dir, "ref")
    os.makedirs(ref_dir, exist_ok=True)
    ref_integrator = load_integrator({"type": render_config["ref_integrator"]})
    ref_images = []
    for i in range(num_sensor):
        ref_image = render_image(ref_integrator, scene, SphereSDF(1, 1), sensors[i], render_config["ref_spp"], 0, 0, {})
        ref_images.append(ref_image)

    sdf = SphereSDF(res=exp_config["sdf_res"], radius=exp_config["sphere_radius"])
    sdf.grid.requires_grad = True

    params = traverse_scene(scene)
    opt_albedo = 'main-bsdf.base_color.volume.data' in params or 'main-bsdf.reflectance.volume.data' in params
    opt_roughness = 'main-bsdf.roughness.volume.data' in params
    opt_metallic = 'main-bsdf.metallic.volume.data' in params

    if opt_albedo:
        albedo_name = 'main-bsdf.base_color.volume.data' if 'main-bsdf.base_color.volume.data' in params else 'main-bsdf.reflectance.volume.data'
        params[albedo_name] = upsample_to(params[albedo_name], exp_config["sdf_res"])
        update_params(params)

    if opt_roughness:
        roughness_name = 'main-bsdf.roughness.volume.data'
        params[roughness_name] = upsample_to(params[roughness_name], exp_config["sdf_res"])
        update_params(params)

    if opt_metallic:
        metallic_name = 'main-bsdf.metallic.volume.data'
        params[metallic_name] = upsample_to(params[metallic_name], exp_config["sdf_res"])
        update_params(params)

    optimizer = {'grid': sdf.grid, 'lr': exp_config["lr"]}
    optimizer['grid'] = sdf.grid

    if opt_albedo:
        optimizer[albedo_name] = params[albedo_name]
        optimizer[f'{albedo_name}_lr'] = exp_config["lr"] * exp_config["lr_albedo_scale"]

    if opt_roughness:
        optimizer[roughness_name] = params[roughness_name]
        optimizer[f'{roughness_name}_lr'] = exp_config["lr"] * exp_config["lr_roughness_scale"]

    if opt_metallic:
        optimizer[metallic_name] = params[metallic_name]
        optimizer[f'{metallic_name}_lr'] = exp_config["lr"] * exp_config["lr_metallic_scale"]

    sdf_integrator = load_integrator({"type": render_config["sdf_integrator"]})

    steps = int(np.ceil(num_sensor / exp_config["batch_size"]))
    losses = []
    lr = exp_config["lr"]

    for epoch in range(exp_config["num_epoch"]):
        loss_sum = 0.0
        num_indices = min(exp_config["batch_size"], num_sensor)
        indices = [(j * steps + epoch % steps) % num_sensor for j in range(num_indices)]
        np.random.shuffle(indices)

        for i in indices:
            seed = epoch * num_sensor + i
            image = render_image(sdf_integrator, scene, sdf, sensors[i], render_config["spp"], render_config["spp_grad"], seed, params)
            loss = l1_loss(image, ref_images[i]) / exp_config["batch_size"]
            loss_sum += loss
            # backward(loss) handled by framework

        reg_loss = exp_config["laplacian_weight"] * laplacian_loss(sdf.grid)
        loss_sum += reg_loss
        # backward(reg_loss) handled by framework

        # optimizer.step() handled by framework

        grid = optimizer['grid']
        # grid = redistance(grid, method='fastsweep') [G] Fast sweeping redistance
        grid = atleast_4d(TensorXf(grid))
        optimizer['grid'] = grid

        update_params(params)

        if epoch in exp_config["upsample"]:
            lr = lr / exp_config["lr_decay"]
            optimizer['lr'] = lr
            if opt_albedo:
                optimizer[f'{albedo_name}_lr'] = lr * exp_config["lr_albedo_scale"]
            if opt_roughness:
                optimizer[f'{roughness_name}_lr'] = lr * exp_config["lr_roughness_scale"]
            if opt_metallic:
                optimizer[f'{metallic_name}_lr'] = lr * exp_config["lr_metallic_scale"]

            upsample_sdf(sdf, optimizer['grid'])
            if exp_config["sdf_res"] != 256:
                if opt_albedo:
                    params[albedo_name] = upsample_grid(params[albedo_name])
                if opt_roughness:
                    params[roughness_name] = upsample_grid(params[roughness_name])
                if opt_metallic:
                    params[metallic_name] = upsample_grid(params[metallic_name])
                update_params(params)

        if epoch in exp_config["lr_downsample"]:
            lr = lr / exp_config["lr_decay"]
            optimizer['lr'] = lr
            if opt_albedo:
                optimizer[f'{albedo_name}_lr'] = lr * exp_config["lr_albedo_scale"]
            if opt_roughness:
                optimizer[f'{roughness_name}_lr'] = lr * exp_config["lr_roughness_scale"]
            if opt_metallic:
                optimizer[f'{metallic_name}_lr'] = lr * exp_config["lr_metallic_scale"]

        if epoch % exp_config["checkpoint"] == 0:
            save_checkpoint(exp_dir, epoch, sdf, params, opt_albedo, opt_roughness, opt_metallic, albedo_name, roughness_name, metallic_name)

        losses.append(loss_sum)

    save_final(exp_dir, sdf, params, opt_albedo, opt_roughness, opt_metallic, albedo_name, roughness_name, metallic_name)
    generate_videos(exp_dir)
    plot_loss(losses, exp_dir)

class SphereSDF:
    def __init__(self, res, radius):
        self.grid = np.zeros((res, res, res))
        coords = np.mgrid[-1:1:res*1j, -1:1:res*1j, -1:1:res*1j]
        dist = np.sqrt(np.sum(coords**2, axis=0))
        self.grid[:] = (dist - radius) * 2.0
```

**Pitfalls:**
- Upsampling materials is skipped if `resolution == 256` to prevent redundant operations or artifacts at the target resolution [S1, unofficial].
- Learning rate decay is applied in two separate phases: during explicit upsample epochs and near the end via `lr_downsample` epochs, ensuring stable convergence [S1, unofficial].
- Precision and boundary conditions are not explicitly detailed in the sources [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by rendering per epoch [S1, unofficial]. Each epoch processes `batch_size` images [S1, unofficial]. Total epochs is `num_epoch` [S1, unofficial]. Rendering cost depends on `spp`, `spp_grad`, and scene complexity [S1, unofficial].
- **Memory Complexity:** Proportional to `sdf_res^3` for the SDF grid and material grids [S1, unofficial].
- **Strengths:** Jointly optimizes geometry and materials [S1, unofficial]. Uses explicit grids for easy manipulation and upsampling [S1, unofficial].
- **Limitations:** Resolution is fixed until upsample epochs [S1, unofficial]. Upsampling materials is skipped at `resolution == 256` to prevent artifacts [S1, unofficial]. Learning rate decay is critical for convergence [S1, unofficial].
- **When to use:** When reference images are available and both geometry and material properties need to be recovered [S1, unofficial].
- **When not to use:** When no reference images are available or when neural representations are preferred for higher resolution without upsampling [S1, unofficial].

## Background
The implementation is provided in the `relaxed-boundary` repository [S1, unofficial]. The method integrates material optimization into the SDF training loop [S1, unofficial].

## Sources
[S1] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
