# Synthetic Dataset Generation

Also called: Comparison Experiment Setup, RealEstate10K stratification, Stratified Scene Dataset Generation, Synthetic Scene and Ground Truth Generation, Synthetic stratified dataset creation, Training Data Generation, Training dataset generation for DEH

## Overview
Synthetic Dataset Generation creates labeled training data by rendering 3D scenes with controlled variations in lighting, camera poses, material properties, and geometric deformations [S4, S5, S10]. It distinguishes itself from general ray generation methods by explicitly managing scene composition (e.g., nested structures [S1], object classes [S7, unofficial]) and the statistical distribution of rendering parameters [S4].

## How it works
The method varies significantly by domain (volume visualization, neural rendering, inverse rendering, X-ray simulation). The following steps synthesize the common procedural logic found in the sources.

### Inputs and Outputs
**Inputs:**
*   **Scene Geometry:** Meshes, volumes, or parametric objects (e.g., spheres, indoor room layouts) [S1, S3][S7, S13, unofficial].
*   **Material/Lighting Parameters:** Reflection coefficients, light intensities, environment maps [S4, S10].
*   **Camera Configuration:** Trajectory definitions (hemispheres, splines, spirals), resolution, field of view [S1, S2][S7, unofficial][S10].
*   **Deformation Fields:** Cage definitions or parametric deformation equations [S3][S13, unofficial].

**Outputs:**
*   **Images:** RGB, depth, semantic, instance, or normal maps [S2][S7, unofficial][S10].
*   **Metadata:** Camera poses, transformation matrices, dataset splits [S1][S9, S13, unofficial].
*   **Ground Truth:** Deformation fields, albedo maps, surface normals [S3, S10].

### Data Structures
*   **Scene Hierarchy:** Nested levels (e.g., exterior, interior, object) for stratified scenes [S1].
*   **Object Collection:** YAML or JSON structure defining objects with `center`, `radius`, `rho`, and `type` [S13, unofficial].
*   **Dataset Layout:** Directory containing `transforms_train.json`, `transforms_test.json`, point clouds (`.ply`), and `metadata.json` [S9, unofficial].
*   **Material Table:** Lookup table for scattering parameters ($\ell, g, \alpha$) [S8].

### Numbered Steps

1.  **Scene Composition:**
    *   Define the geometric structure. For stratified scenes, create nested levels (Level 0: exterior, Level 1: interior, Level 2: object) [S1].
    *   For indoor scenes, compose rooms using object classes (chair, desk, etc.) from libraries (e.g., free3d.com) [S7, unofficial].
    *   For parametric tests, define initial object coordinates (e.g., spheres at $(\pm0.5, \pm0.5, \pm0.5)$) [S13, unofficial].

2.  **Parameter Sampling:**
    *   **Lighting:** Randomly sample light colors, orientations, and intensities. Restrict maximum intensity to prevent overexposure (clipping), which violates energy conservation [S5].
    *   **Materials:** Sample Phong reflection coefficients: Ambient fixed at 1.0; Diffuse uniform $[0.25, 0.75]$; Specular uniform $[0.5, 1.0]$; Shininess uniform $[20, 100]$ [S4].
    *   **Scattering (Media):** For participating media, sample scattering order $\ell=1$, asymmetry factor $g \in \{0.0, \dots, 0.99\}$, and absorption coefficient $\alpha \in \{0.01, \dots, 0.995\}$ [S8].

3.  **Camera Trajectory Generation:**
    *   **Hemispherical Sampling:** Sample poses from curved hemispheres centered on focal objects [S1].
    *   **Spline Interpolation:** Define trajectories using Catmull-Rom splines on control points [S2] or Bézier curves [S6, unofficial].
    *   **Spiral/Uniform:** Use smooth spiral trajectories for testing views [S7, unofficial] or equispaced projections for X-ray simulations [S13, unofficial].
    *   **Constraints:** Ensure camera-to-object distance is significantly larger than inter-object distance to achieve symmetric blur [S5].

4.  **Deformation (Optional):**
    *   Define a coarse cage or deformation field.
    *   Compute intermediate states (e.g., 34%, 67% deformation) [S3].
    *   Apply parametric deformation fields:
        $$
        \begin{aligned}
        x_1 &= X_1 + 0.5 \cdot \max(0, X_1) \cdot t \\
        x_2 &= X_2 + \max(0, X_3) \cdot X_2 \cdot t \\
        x_3 &= X_3 + X_1 \cdot X_2 \cdot X_3 \cdot t
        \end{aligned}
        $$
        where $t$ is the time parameter [S13, unofficial].

5.  **Rendering:**
    *   Render images using a path tracer (e.g., Blender Cycles, Mitsuba) or volume renderer [S3, S10].
    *   Generate auxiliary channels: depth, normals, albedo, instance masks [S7, unofficial][S10].
    *   Apply noise to depth maps to simulate sensor noise [S2].
    *   For X-ray, render projections at specific polar/azimuthal angles [S13, unofficial].

6.  **Post-Processing and Serialization:**
    *   Split data into Training/Validation/Test sets (e.g., 30/15/15 or 30/10/10 images per level) [S1].
    *   Serialize outputs into standard formats: `transforms_train.json`, `transforms_test.json`, `points3d.ply`, and `metadata.json` [S9, unofficial].
    *   For inverse rendering, align predicted images to ground truth via channel-wise median scaling to handle scale ambiguity:
        $$
        s_r = \text{Median}\left(\frac{I_r}{\hat{I}_r}\right)
        $$
        [S10].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
import json

def generate_synthetic_dataset(scene_config, camera_config, render_config):
    train_images = []
    test_images = []
    
    # 1. Scene Setup
    scene = create_scene(scene_config.objects)
    
    # 2. Camera Trajectory
    poses = sample_camera_poses(camera_config.trajectory_type, camera_config.params)
    
    # 3. Parameter Sampling
    lighting = sample_lighting(scene_config.lighting_params)
    materials = sample_phong_materials(scene_config.material_params)
    
    # 4. Iteration over poses
    for i, pose in enumerate(poses):
        # Apply deformation if applicable
        if scene_config.deformation_field is not None:
            t = i / len(poses)
            apply_deformation(scene, t, scene_config.deformation_field)
            
        # Render
        color, depth, normal, albedo = render_scene(
            scene=scene,
            pose=pose,
            lighting=lighting,
            materials=materials,
            resolution=render_config.resolution
        )
        
        # 5. Split Data
        if i < render_config.train_count:
            train_images.append({
                "color": color,
                "depth": depth,
                "pose": pose,
                "id": f"train_{i}"
            })
        else:
            test_images.append({
                "color": color,
                "depth": depth,
                "pose": pose,
                "id": f"test_{i - render_config.train_count}"
            })
            
    # 6. Serialization
    save_dataset_to_disk(train_images, test_images, render_config.output_dir)
    
    return train_images, test_images

def create_scene(objects):
    return {"meshes": objects, "coordinate_system": "blender_default"}

def sample_camera_poses(trajectory_type, params):
    poses = []
    if trajectory_type == "hemisphere":
        for _ in range(params.waypoint_count):
            poses.append(sample_hemisphere_pose(params.max_radius))
    elif trajectory_type == "spline":
        poses = interpolate_spline(params.control_points)
    elif trajectory_type == "spiral":
        poses = generate_spiral_trajectory(params.fov, params.resolution)
    return poses

def sample_lighting(params):
    intensity = random.uniform(params.min_intensity, params.max_intensity)
    while intensity > params.safe_max:
        intensity = random.uniform(params.min_intensity, params.max_intensity)
    return {"intensity": intensity, "color": [random.random(), random.random(), random.random()]}

def sample_phong_materials(params):
    return {
        "ambient": 1.0,
        "diffuse": random.uniform(params.diffuse_min, params.diffuse_max),
        "specular": random.uniform(params.specular_min, params.specular_max),
        "shininess": random.uniform(params.shininess_min, params.shininess_max)
    }

def apply_deformation(scene, t, deformation_field):
    for obj in scene["meshes"]:
        if deformation_field.type == "parametric":
            obj.vertices = deform_parametric(obj.vertices, t, deformation_field.equations)
        elif deformation_field.type == "cage":
            obj.vertices = deform_cage(obj.vertices, t, deformation_field.cage)

def render_scene(scene, pose, lighting, materials, resolution):
    color = path_trace(scene, pose, lighting, materials, resolution)
    depth = compute_depth(scene, pose, resolution)
    normal = compute_normals(scene, pose, resolution)
    albedo = compute_albedo(scene, pose, resolution)
    return color, depth, normal, albedo

def save_dataset_to_disk(train_images, test_images, output_dir):
    write_json(f"{output_dir}/transforms_train.json", train_images)
    write_json(f"{output_dir}/transforms_test.json", test_images)
    write_ply(f"{output_dir}/points3d.ply", [])
    write_json(f"{output_dir}/metadata.json", {"version": "1.0", "frame_count": len(train_images) + len(test_images)})

def sample_hemisphere_pose(max_radius):
    theta = random.uniform(0, math.pi / 2)
    phi = random.uniform(0, 2 * math.pi)
    r = random.uniform(0, max_radius)
    return {"x": r * math.sin(theta) * math.cos(phi), 
            "y": r * math.sin(theta) * math.sin(phi), 
            "z": r * math.cos(theta)}

def interpolate_spline(control_points):
    poses = []
    for i in range(len(control_points) - 3):
        p0, p1, p2, p3 = control_points[i], control_points[i+1], control_points[i+2], control_points[i+3]
        t = 0.5
        pos = [0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t**2 + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t**3) for j in range(len(p1))]
        poses.append({"position": pos})
    return poses

def generate_spiral_trajectory(fov, resolution):
    poses = []
    for angle in range(0, 360, 10):
        poses.append({"fov": fov, "angle": angle})
    return poses

def deform_parametric(vertices, t, equations):
    new_vertices = []
    for v in vertices:
        x1, x2, x3 = v
        new_x1 = x1 + 0.5 * max(0, x1) * t
        new_x2 = x2 + max(0, x3) * x2 * t
        new_x3 = x3 + x1 * x2 * x3 * t
        new_vertices.append([new_x1, new_x2, new_x3])
    return new_vertices

def deform_cage(vertices, t, cage):
    # Apply cage deformation weights based on distance to cage vertices [G]
    return vertices

def path_trace(scene, pose, lighting, materials, resolution):
    return [[0.0] * 3 for _ in range(resolution * resolution)]

def compute_depth(scene, pose, resolution):
    return [[0.0] * resolution for _ in range(resolution)]

def compute_normals(scene, pose, resolution):
    return [[0.0, 0.0, 1.0] for _ in range(resolution * resolution)]

def compute_albedo(scene, pose, resolution):
    return [[0.5, 0.5, 0.5] for _ in range(resolution * resolution)]

def write_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def write_ply(path, points):
    with open(path, 'w') as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
```

### Parameters and Typical Values
*   **Resolution:** Typical resolutions vary by method: $800 \times 800$ [S3, S14], $400 \times 400$ [S7, unofficial], and $256 \times 256$ [S4].
*   **Viewpoints:** 2,352 [S4]; 100 train / 200 test [S14]; 100 train / 100 test [S10].
*   **Lighting:** Max intensity restricted to prevent clipping [S5]; Strength limited to 1000W [S7, unofficial].
*   **Field of View:** 50 degrees [S7, unofficial].

### Edge Cases and Pitfalls
*   **Overexposure:** Clipping intensity sums violates energy conservation, preventing construction with a single wave field [S5].
*   **Depth Overfitting:** Pixel-wise depth distribution must be almost uniform (except background) to prevent overfitting to specific depths [S5].
*   **Coordinate Systems:** Ensure alignment to a common coordinate system; remove clips with dynamic motion in real-scene extraction [S1].
*   **Sensor Noise:** Depth maps should have noise applied to simulate real sensors [S2].

## Subtopics

### [Novel View Synthesis Rendering](6402-novel-view-synthesis-rendering.md)
Generates continuous video sequences from trained implicit representations (NeRF). It automates the pipeline from trajectory generation to volume rendering, tailored for NVS videos.

### [Multi-timestep Sampling for Scene Generation](7996-multi-timestep-sampling-for-scene-generation.md)
Synthesizes environments, ground, and objects simultaneously via joint synthesis, avoiding complex object composition.

### [Replica Dataset Preparation](12080-replica-dataset-preparation.md)
Filters and corrects the synthetic Replica indoor scan dataset for neural rendering, addressing unrealistic poses and label ambiguity.

### [Training Scene Setup](16561-training-scene-setup.md)
Defines lighting and viewing angle configurations to ensure material properties (albedo) generalize across settings.

### [Dataset Generation Pipeline](16831-dataset-generation-pipeline.md)
Constructs HDR deblurring and NVS datasets by synthesizing LDR blurry images paired with event data, modeling motion blur physics.

### [Dataset Build Pipeline](17805-dataset-build-pipeline.md)
Orchestrates the creation of 3D Gaussian Splatting datasets, managing point sampling and sequential rendering from mesh data.

### [Sparse View Selection and Dataset Configuration](18846-sparse-view-selection-and-dataset-configuration.md)
Selects minimal input image subsets for training when full multi-view coverage is prohibitive.

### [Data Augmentation](20546-data-augmentation.md)
Applies geometric and semantic transformations (rotation, insertion) to increase diversity and prevent overfitting.

### Synthetic-NeRF View Space and Sampling
Defines view space as a hemisphere (radius 4) or 3D bounding box, using spherical coordinates or 6DoF se3 for viewpoint representation, sampling 100 waypoints from Bézier trajectories [S6, unofficial].

### DM-SR Dataset Generation
Creates synthetic indoor rooms (~12x12x3m) with 13 object classes, rendering training views from the upper hemisphere and test views from a spiral trajectory [S7, unofficial].

### Monte Carlo Simulation for Training Data
Shoots 500 million photons per material (156 combinations of $g$ and $\alpha$) to collect scatter events for neural network training [S8].

### 3DGS Dataset Output Serialization
Outputs exactly four files: `transforms_train.json`, `transforms_test.json`, `points3d.ply`, and `metadata.json`, with specific error handling for empty point states [S9, unofficial].

### Synthetic Dataset Generation for Inverse Rendering Evaluation
Uses Mitsuba to render objects with Ward BRDF, distributing test images in a 70-degree cone around the north pole for extrapolation testing [S10].

### Synthetic Multi-illumination Data Generation
Uses LLMs to generate lighting-editing prompts and video editing models to relight DL3DV sequences, creating 5 lighting conditions per video [S11].

### Artifact Simulation for Robustness Testing
Simulates scatter (blur kernel), metal (attenuation), and motion (spatial shift) artifacts to test reconstruction robustness [S12].

### Synthetic X-ray Projection Generation
Generates projections for deforming spheres using parametric deformation fields, rendering 16 equispaced projections at $t=0,1$ and 2 projections at intermediate timesteps [S13, unofficial].

### Synthetic Dataset Preparation
Prepares datasets (ficus, lego, hotdog, armadillo) with 100 training and 200 test views rendered at $800 \times 800$ using high-res environment maps [S14].

## Operating characteristics
*   **Time Complexity:** Rendering time depends on scene complexity and samples per pixel. Training times vary by method and hardware: NeRFshop takes ~3 min 32 s on an Nvidia A6000 [S3], while Strata-NeRF takes 6 h 20 m on an NVIDIA RTX 3090 [S1].
*   **Memory Complexity:** Depends on grid resolution (e.g., $128^3$ to $640^3$ for Deforming-NeRF) [S3].
*   **Performance:** Synthetic data allows for precise control over ground truth, enabling quantitative evaluation of metrics like PSNR, SSIM, and LPIPS [S10].
*   **Strengths:** Provides exact ground truth for quantitative evaluation (PSNR, SSIM, LPIPS) [S10].
*   **Limitations:** Not given in the sources.

## Background
Synthetic dataset generation originated from the need for labeled data in computer vision and graphics research. Early methods focused on volume visualization for medical imaging, using varied transfer functions and lighting to train viewpoint estimation networks [S4]. The advent of Neural Radiance Fields (NeRF) and 3D Gaussian Splatting accelerated the development of synthetic datasets for novel view synthesis, inverse rendering, and geometry manipulation [S1, S3][S7, unofficial][S10]. Modern pipelines increasingly integrate LLMs for prompt-based scene description and lighting editing [S11], and utilize specialized renderers (Mitsuba, Blender) for physically accurate simulations [S10][S13, unofficial].

## Sources
[S1] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S2] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S3] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S4] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
[S5] Diffraction-engineered holography: Beyond the depth representation limit of holographic displays, https://www.nature.com/articles/s41467-022-33728-5, fetched 2026-10-29
[S6] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
[S7] DM-NeRF: 3D Scene Geometry Decomposition and Manipulation from 2D Images, https://arxiv.org/abs/2208.07227v2, fetched 2026-10-26 (unofficial)
[S8] Interactive Simulation of Scattering Effects in Participating Media Using a Neural Network Model, https://doi.org/10.1109/TVCG.2019.2963015, fetched 2026-10-26
[S9] yumehiko/3dgs-dataset-builder, https://github.com/yumehiko/3dgs-dataset-builder, fetched 2026-10-27 (unofficial)
[S10] PhySG: Inverse Rendering with Spherical Gaussians for Physics-based Material Editing and Relighting, https://doi.org/10.1109/cvpr46437.2021.00541, fetched 2026-10-26
[S11] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
[S12] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S13] igrega348/neural_xray, https://github.com/igrega348/neural_xray, fetched 2026-10-27 (unofficial)
[S14] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
