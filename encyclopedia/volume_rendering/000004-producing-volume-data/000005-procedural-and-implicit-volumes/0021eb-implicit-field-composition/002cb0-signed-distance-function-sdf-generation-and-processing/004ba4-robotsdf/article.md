# RobotSDF
Also called: Robot Model to SDF
## Overview
RobotSDF generates a Signed Distance Field (SDF) representation of a multi-link robot model conditioned on a specific joint configuration [S1, unofficial]. It solves the problem of creating differentiable, batched geometric representations for robotic arms to enable gradient-based planning and collision checking [S1, unofficial]. It differs from static SDF methods by dynamically composing link-level SDFs via forward kinematics transforms, allowing the volume to change shape as joint angles vary [S1, unofficial].
## How it works
**Inputs:**
- `chain`: A robot description object where each link must be of mesh type; non-mesh geometries are ignored [S1, unofficial].
- `default_joint_config`: Optional initial joint values, where `None` defaults to zeros [S1, unofficial].
- `path_prefix`: Directory path for resolving relative mesh file paths in the robot description [S1, unofficial].
- `link_sdf_cls`: Factory class for individual link SDFs, defaulting to `MeshSDF` [S1, unofficial].
- `points_in_object_frame`: Query points $\mathbf{P} \in \mathbb{R}^{N \times 3}$ in the robot's base frame [S1, unofficial].
- `compute_grad`: Boolean flag to enable or disable gradient computation [S1, unofficial].

**Outputs:**
- `distance`: SDF values $d(\mathbf{x})$ for each query point [S1, unofficial].
- `gradient`: Surface normals $\nabla d(\mathbf{x})$ if `compute_grad` is True [S1, unofficial].

**Data Structures:**
- `ComposedSDF`: Holds a list of link SDFs and their corresponding object-to-link transformation matrices [S1, unofficial].
- `MeshObjectFactory`: Factory class instantiated per link to create the link's SDF object [S1, unofficial].

**Steps:**
1. **Initialization**: Iterate over frame names in the `chain` [S1, unofficial]. For each visual geometry of type 'mesh', instantiate a `MeshObjectFactory` and create a link SDF using `link_sdf_cls` [S1, unofficial]. Store offsets and link names [S1, unofficial]. Stack offset transforms and create a `ComposedSDF` from the list of link SDFs and object-to-link frames [S1, unofficial]. If `link_sdf_cls` is `CachedSDF` or `TSDF`, call `s.compile()` on each link SDF to optimize the `_forward_no_grad` method [S1, unofficial].
2. **Set Joint Configuration**: If `joint_config` has multiple batch dimensions, save them in `configuration_batch` and reshape to $(-1, M)$ where $M$ is the number of joints [S1, unofficial]. Compute forward kinematics using `SerialChain` with `end_only=False` (or default for other chain types) [S1, unofficial]. Extract transformation matrices for each link name [S1, unofficial]. Inverse offset transforms and compose with link transforms to get `object_to_link_frames` [S1, unofficial]. If `configuration_batch` exists, expand offset transform matrix dimensions and repeat to match batch size before reshaping [S1, unofficial].
3. **Query (SDF Evaluation)**: Pass `points_in_object_frame` and `compute_grad` flag to the underlying `ComposedSDF` [S1, unofficial]. The `ComposedSDF` handles frame transformations and per-link evaluation [S1, unofficial]. Aggregate results from all links [S1, unofficial].

**Formulas:**
- Local point transformation: $\mathbf{x}_{local} = \mathbf{R}^{-1}(\mathbf{x} - \mathbf{t})$, where $\mathbf{R}$ and $\mathbf{t}$ are the rotation and translation components of the object-to-link frame matrix [G].
- SDF gradient via raycasting: $\nabla d(\mathbf{x}) = \frac{\mathbf{p}_{closest} - \mathbf{x}}{\|\mathbf{p}_{closest} - \mathbf{x}\|}$, where $\mathbf{p}_{closest}$ is the closest point on the mesh surface [S1, unofficial].
- Interior sign flip: $d(\mathbf{x}) \leftarrow -d(\mathbf{x})$ and $\nabla d(\mathbf{x}) \leftarrow -\nabla d(\mathbf{x})$ if the ray from $\mathbf{x}$ to the bounding box exterior intersects the mesh an odd number of times [S1, unofficial].
- Surface gradient correction: If $|d(\mathbf{x})| < 10^{-3}$, replace $\nabla d(\mathbf{x})$ with the precomputed face normal at $\mathbf{p}_{closest}$ [S1, unofficial].

**Parameters:**
- `resolution`: Grid resolution for `CachedSDF`/`TSDF`. Default: 0.02 [S1, unofficial].
- `truncation_distance`: Truncation distance for `TSDF`. Default: 0.1 [S1, unofficial].

**Edge Cases and Pitfalls:**
- Non-mesh geometries in the URDF are ignored [S1, unofficial].
- Points very close to the surface ($|d| < 10^{-3}$) may have noisy gradients from closest-point raycasting; these are corrected using surface normals [S1, unofficial].
- Gradient direction is flipped for interior points to ensure $\nabla d$ points outward [S1, unofficial].
- Ray destinations for intersection tests are extended outside the bounding box with small random noise to reduce artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class RobotSDF:
    def __init__(self, chain, default_joint_config=None, path_prefix='', link_sdf_cls=None):
        self.chain = chain
        self.link_sdfs = []
        self.object_to_link_frames = []
        self.offset_transforms = [torch.eye(4) for _ in chain.frame_names]
        self.link_names = []
        for frame_name in chain.frame_names:
            factory = ObjectFactory(path_prefix)
            link_sdf = link_sdf_cls(factory) if link_sdf_cls else MeshSDF(factory)
            self.link_sdfs.append(link_sdf)
            self.link_names.append(frame_name)
        self.composed_sdf = ComposedSDF(self.link_sdfs, self.object_to_link_frames)
        for s in self.link_sdfs:
            if isinstance(s, CachedSDF):
                s.compile()

    def set_joint_configuration(self, joint_config):
        if len(joint_config.shape) > 1:
            self.configuration_batch = joint_config
            joint_config = joint_config.reshape(-1, joint_config.shape[-1])
        else:
            joint_config = joint_config.unsqueeze(0)
        fk_matrices = self.chain.forward_kinematics(joint_config, end_only=False)
        self.object_to_link_frames = []
        for i, name in enumerate(self.link_names):
            link_transform = fk_matrices[i]
            offset_inv = torch.inverse(self.offset_transforms[i])
            self.object_to_link_frames.append(torch.matmul(offset_inv, link_transform))
        if hasattr(self, 'configuration_batch'):
            batch_size = self.configuration_batch.shape[0]
            self.object_to_link_frames = [
                frame.repeat_interleave(batch_size, dim=0) for frame in self.object_to_link_frames
            ]

    def __call__(self, points_in_object_frame, compute_grad=False):
        return self.composed_sdf(points_in_object_frame, self.object_to_link_frames, compute_grad)

class ComposedSDF:
    def __init__(self, link_sdfs, object_to_link_frames):
        self.link_sdfs = link_sdfs
        self.object_to_link_frames = object_to_link_frames

    def __call__(self, points, frames, compute_grad):
        distances = []
        for sdf_obj, frame in zip(self.link_sdfs, frames):
            local_points = (frame[:, :3, :3].transpose(-2, -1) @ points.unsqueeze(-1)).squeeze(-1) + frame[:, :3, 3]
            d, _ = sdf_obj(local_points, compute_grad=False)
            distances.append(d)
        # Aggregation operator not specified in sources [G]
        return torch.stack(distances).min(dim=0).values, None

class ObjectFactory:
    def __init__(self, path_prefix): self.path_prefix = path_prefix
class MeshSDF:
    def __init__(self, factory): pass
    def __call__(self, points, compute_grad): return torch.zeros(points.shape[:-1]), None
class CachedSDF:
    def compile(self): pass
```
## Subtopics

### [TetraSDF Skeleton Generation](14203-tetrasdf-skeleton-generation.md)
Extracts topological skeletons from the SDF volume produced by RobotSDF. Choose this when centerlines are needed for path planning.

## Operating characteristics
- **Time Complexity**: Execution time scales with the number of links, query points, and the underlying link SDF implementation [S1, unofficial]. MeshSDF is slower due to per-point raycasting; CachedSDF/TSDF are faster due to grid lookups [S1, unofficial].
- **Memory Complexity**: Proportional to the number of links and the resolution of cached grids [S1, unofficial].
- **Performance**: Using `CachedSDF` or `TSDF` with `torch.compile()` provides approximately a 2x speedup on GPU for no-gradient queries [S1, unofficial].
- **Strengths**: Differentiable, batched, supports arbitrary joint configurations [S1, unofficial].
- **Limitations**: Only supports mesh geometries; performance degrades with high-resolution grids or many links if not cached [S1, unofficial].
## Background
RobotSDF is implemented in the `pytorch_volumetric` repository [S1, unofficial]. It enables the use of implicit representations for robotic kinematics and collision detection in deep learning pipelines [S1, unofficial].
## Sources
[S1] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
