# Training Data Sampling Strategy

Also called: GS-LRM Training and Data Sampling, Input/Supervision View Selection

## Overview
This method defines the protocol for selecting input and supervision views during the training of large-scale 3D reconstruction models, specifically within the context of Gaussian Large Reconstruction Models (GS-LRM) [S1]. It differs from standard NeRF training by explicitly decoupling the selection of input views (conditioning) from supervision views (loss calculation) in object-level tasks, and by enforcing specific view spacing constraints in scene-level tasks [S1].

## How it works
The strategy is divided into two distinct modes: Object-level training and Scene-level training. Both modes share a common infrastructure for data loading, optimization, and loss calculation, but differ in view selection logic and resolution scheduling.

### Inputs and Outputs
*   **Inputs**:
    *   **Object-level**: A dataset of 3D objects (e.g., Objaverse) with pre-rendered multi-view images [S1].
    *   **Scene-level**: A dataset of video clips with known camera poses (e.g., RealEstate10K) [S1].
    *   **Hyperparameters**: Learning rate, batch sizes, resolution schedules, and view counts [S1][S2, unofficial].
*   **Outputs**:
    *   Optimized model weights (GS-LRM parameters) [S2, unofficial].
    *   Rendered test images for evaluation [S2, unofficial].

### Data Structures
*   **Object Dataset**:
    *   Centered and scaled to a bounding box of $[-1, 1]^3$ [S1].
    *   32 pre-rendered views per object, placed randomly around the object at a distance in the range $[1.5, 2.8]$ [S1].
    *   Resolution: $512 \times 512$ [S1].
    *   Total objects: 730K [S1].
*   **Scene Dataset**:
    *   Frames extracted from video clips with camera poses estimated by Structure-from-Motion (SfM) [S1].
    *   Total clips: 80K from 10K YouTube videos [S1].

### Numbered Steps

#### 1. Initialization
1.  Initialize the model architecture (shared between object and scene levels) [S1].
2.  Initialize the optimizer (Adam) with learning rate `cfg.training.lr` [S2, unofficial].
3.  Initialize dataset loaders [S2, unofficial].

#### 2. View Selection (Per Batch)
The selection logic depends on the training mode:

**A. Object-level Training**
1.  Sample a set of 8 images from the 32 available renderings for the current object [S1].
2.  Randomly select 4 views from these 8 to serve as **Input Views** (conditioning) [S1].
3.  Randomly select 4 views from these 8 to serve as **Supervision Views** (loss targets) [S1].
4.  The selection of input and supervision views is independent [S1].
5.  *Rationale*: This strategy encourages more overlap between input and rendering views than sampling directly from all 32, aiding convergence [S1].

**B. Scene-level Training**
1.  Select 2 random views as **Input Views** [S1].
2.  Randomly sample 6 views from the frames between the two input views to serve as **Supervision Views** [S1].
3.  Normalize camera poses for input images following standard forward-facing reconstruction practices [S1].

#### 3. Forward Pass
1.  Generate ray bundles from the selected input and supervision views [S2, unofficial].
2.  Run the model forward pass on these ray bundles to predict features [S2, unofficial].
3.  For scene-level, ensure the model processes tokens corresponding to the selected resolution [S1].

#### 4. Loss Calculation
1.  Calculate the Mean Squared Error (MSE) between the ground truth RGB values sampled at the pixel coordinates of the supervision views and the model's predicted features [S2, unofficial].

#### 5. Optimization Step
1.  Perform backpropagation [S2, unofficial].
2.  Update model parameters using the optimizer step [S2, unofficial].
3.  Apply learning rate scheduling using a step function with gamma and step size parameters [S2, unofficial].

#### 6. Resolution Scheduling
1.  **Pre-training**: Train the model at a resolution of $256 \times 256$ [S1].
2.  **Fine-tuning**: After pre-training, fine-tune the model at a resolution of $512 \times 512$ [S1].
3.  The fine-tuning phase shares the same architecture and initializes with pre-trained weights but processes more tokens due to the higher resolution [S1].

#### 7. Checkpointing and Evaluation
1.  Save checkpoints every `cfg.training.checkpoint_interval` epochs if `checkpoint_path` is specified and `epoch > 0` [S2, unofficial].
2.  Render test images every `cfg.training.render_interval` epochs using surround cameras [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_gs_lrm(dataset_type, dataset_loader, config):
    model = initialize_model(config)
    optimizer = Adam(model.parameters(), lr=config.training.lr)
    lr_lambda = lambda epoch: config.gamma ** (epoch // config.step_size)
    
    for epoch in range(config.epochs):
        for batch in dataset_loader:
            if dataset_type == 'object':
                views = batch.views
                selected_indices = random.sample(range(32), 8)
                selected_views = [views[i] for i in selected_indices]
                input_indices = random.sample(range(8), 4)
                supervision_indices = random.sample(range(8), 4)
                input_views = [selected_views[i] for i in input_indices]
                supervision_views = [selected_views[i] for i in supervision_indices]
                input_rays = generate_rays(input_views, config.resolution)
                supervision_rays = generate_rays(supervision_views, config.resolution)
            elif dataset_type == 'scene':
                frames = batch.frames
                poses = batch.poses
                input_indices = random.sample(range(len(frames)), 2)
                input_views = [frames[i] for i in input_indices]
                input_poses = [poses[i] for i in input_indices]
                min_idx, max_idx = min(input_indices), max(input_indices)
                possible_supervision_indices = list(range(min_idx + 1, max_idx))
                if len(possible_supervision_indices) >= 6:
                    supervision_indices = random.sample(possible_supervision_indices, 6)
                else:
                    supervision_indices = random.sample(range(len(frames)), 6)
                supervision_views = [frames[i] for i in supervision_indices]
                supervision_poses = [poses[i] for i in supervision_indices]
                input_poses = normalize_poses(input_poses)
                input_rays = generate_rays(input_views, input_poses, config.resolution)
                supervision_rays = generate_rays(supervision_views, supervision_poses, config.resolution)

            predicted_features = model(input_rays)
            gt_features = supervision_views
            loss = mean((predicted_features - gt_features) ** 2)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_lambda(epoch)

        if epoch > 0 and epoch % config.checkpoint_interval == 0:
            save_checkpoint(model, config.checkpoint_path, epoch)
        if epoch % config.render_interval == 0:
            render_test_images(model, config.surround_cameras)

def initialize_model(config): return NeuralNetwork(config)
def generate_rays(views, poses=None, resolution=None): return [Ray(view, poses[i] if poses else None) for i, view in enumerate(views)]
def normalize_poses(poses): return [normalize_pose(p) for p in poses]
def normalize_pose(p): return p / max(abs(p))
def save_checkpoint(model, path, epoch): pass
def render_test_images(model, cameras): pass
```

### Parameters
*   **Object-level Input Views**: 4 [S1].
*   **Object-level Supervision Views**: 4 [S1].
*   **Scene-level Input Views**: 2 [S1].
*   **Scene-level Supervision Views**: 6 [S1].
*   **Pre-training Resolution**: $256 \times 256$ [S1].
*   **Fine-tuning Resolution**: $512 \times 512$ [S1].
*   **Learning Rate**: `cfg.training.lr` [S2, unofficial].
*   **Optimizer**: Adam [S2, unofficial].
*   **Scheduler**: LambdaLR [S2, unofficial].

### Pitfalls
*   **Memory Constraints**: Training on large datasets requires significant GPU memory. Use FlashAttention-v2 in xFormers, gradient checkpointing, mixed-precision training with BF16, and deferred backpropagation for rendering Gaussians to save GPU memory [S1].
*   **View Overlap**: For object-level training, failing to sample supervision views from the same subset of 8 as input views may reduce the overlap necessary for convergence [S1].
*   **Scene Pose Normalization**: Scene-level input images require normalized camera poses following standard forward-facing reconstruction practices to ensure consistent training [S1].

## Operating characteristics
*   **Hardware**: 64 A100 (40G VRAM) GPUs [S1].
*   **Training Time**: Pre-training at $256 \times 256$ takes 2 days; fine-tuning at $512 \times 512$ takes an additional 1 day [S1].
*   **Scalability**: The method scales to large datasets (730K objects, 80K video clips) by leveraging efficient attention mechanisms and mixed precision [S1].
*   **Strengths**: Encourages convergence through controlled view overlap (object-level) and leverages temporal continuity (scene-level) [S1].
*   **Limitations**: Requires pre-rendered views for object-level training, which can be costly to generate [S1].

## Background
The method originates from the GS-LRM (Large Reconstruction Model for 3D Gaussian Splatting) paper [S1]. It was developed to handle the training of large-scale 3D reconstruction models on massive datasets like Objaverse and RealEstate10K [S1]. The view selection strategy was designed to improve convergence and efficiency compared to previous methods like LGM and pixelSplat [S1].

## Sources
[S1] GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72670-5_1, fetched 2026-10-26
[S2] VKSingh03/Volume-Rendering-and-NeRF, https://github.com/VKSingh03/Volume-Rendering-and-NeRF, fetched 2026-11-02 (unofficial)
