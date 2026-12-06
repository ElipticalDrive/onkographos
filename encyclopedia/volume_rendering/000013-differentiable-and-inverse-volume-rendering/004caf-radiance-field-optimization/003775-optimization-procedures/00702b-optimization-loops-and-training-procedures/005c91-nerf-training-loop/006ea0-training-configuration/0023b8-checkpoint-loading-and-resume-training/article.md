# Checkpoint Loading and Resume Training

Also called: Checkpoint Loading, NeRF Checkpointing

## Overview
Checkpoint loading and resume training is the procedure for restoring a model's internal state from disk to continue optimization from a previous point or to evaluate a trained model [S1, S2, unofficial]. It solves the problem of long training durations and potential interruptions by allowing the optimizer, model parameters, and auxiliary states to be reloaded exactly as they were, ensuring deterministic continuation of the training loop [S1, S2, unofficial].

## How it works
The procedure involves loading model weights, optimizer states, and potentially gradient scaler states from a checkpoint directory, then determining the correct starting iteration to resume the training loop [S1, S2, unofficial].

### Inputs and Outputs
- **Inputs**:
  - `checkpoint_dir`: Path to the directory containing checkpoint files [S2, unofficial].
  - `model`: The neural network instance (e.g., MLP for NeRF or Gaussian Splatting representation) [S1, S2, unofficial].
  - `optimizer`: The optimizer instance (e.g., Adam) [S1, unofficial].
  - `configs`: Configuration dictionary containing training parameters, specifically `checkpoint_dir` and `save_interval` [S1, S2, unofficial].
- **Outputs**:
  - `start_iteration`: The integer iteration number from which to resume training [S1, S2, unofficial].
  - Updated `model` and `optimizer` states loaded from disk [S1, S2, unofficial].

### Data Structures and File Layout
Checkpoints are typically stored in a directory structure where each checkpoint is a subdirectory named by iteration (e.g., `iteration_10000`) [S2, unofficial]. Inside each checkpoint directory, the following files are expected:
1.  **Model Weights**: A PyTorch state dictionary file, typically named `weights.pth` or `chkpnt{iteration}.pth` [S2, S3, unofficial].
2.  **Geometry/Parameters**:
    - For NeRF: Often embedded in `weights.pth` [S2, unofficial].
    - For 3D Gaussian Splatting: A PLY file named `point_cloud.ply` containing uncompressed Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients) [S2, unofficial].
3.  **Optimizer State**: A PyTorch state dictionary file containing the optimizer's internal state [S1, unofficial].

### Numbered Steps
1.  **Check Configuration**: If `checkpoint_dir` is not present in the training configuration, return `start_iteration = 0` [S2, unofficial].
2.  **Parse Start Iteration**: Extract the last numeric suffix from the `checkpoint_dir` path by splitting the directory name, then set `start_iteration` to the parsed integer plus one to begin training at the next step [S2, unofficial].
3.  **Construct Paths**: Define `checkpoint_path` for the PLY file and `weight_path` for the weights file inside the `checkpoint_dir` [S2, unofficial].
4.  **Load Model State**: Load the PyTorch state dictionary from the weight file and apply it to the model [S1, unofficial]. Load uncompressed parameters from the PLY file into the Gaussian representation structure [S2, unofficial].
5.  **Load Optimizer State**: Load the optimizer state dictionary from the corresponding file and apply it to the optimizer [S1, unofficial].
6.  **Load Auxiliary States**: If mixed precision training is used, load the gradient scaler state from the checkpoint [S1, unofficial].
7.  **Log and Return**: Log the loaded iteration and checkpoint path, then return `start_iteration` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os
import torch

def load_checkpoint(model, optimizer, configs, scaler=None):
    """
    Load model and optimizer states from a checkpoint to resume training.
    
    Args:
        model: The neural network or Gaussian representation object.
        optimizer: The optimizer object.
        configs: Dictionary containing 'training' -> 'checkpoint_dir'.
        scaler: Optional GradientScaler for mixed precision.
        
    Returns:
        start_iteration: The iteration number to start training from.
    """
    # Step 1: Check if checkpoint directory is configured
    if 'checkpoint_dir' not in configs['training']:
        return 0
    
    checkpoint_dir = configs['training']['checkpoint_dir']
    
    # Step 2: Parse start iteration from directory name [S2, unofficial]
    # Extract last component, remove extension, split by '_', take last part
    dir_name = os.path.split(checkpoint_dir)[-1]
    base_name = os.path.splitext(dir_name)[0]
    last_iteration_str = base_name.split('_')[-1]
    last_iteration = int(last_iteration_str)
    start_iteration = last_iteration + 1
    
    # Step 3: Construct paths [S2, unofficial]
    weight_path = os.path.join(checkpoint_dir, 'weights.pth')
    ply_path = os.path.join(checkpoint_dir, 'point_cloud.ply')
    optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pth')
    scaler_path = os.path.join(checkpoint_dir, 'scaler.pth')
    
    # Step 4: Load Model State [S1, S2, unofficial]
    if os.path.exists(weight_path):
        state_dict = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(state_dict)
        
    if os.path.exists(ply_path):
        # Load uncompressed parameters from PLY into Gaussian structure [S2, unofficial]
        # Implementation detail: Parse PLY header and vertices into model fields [G]
        model.load_uncompressed_params(ply_path)
        
    # Step 5: Load Optimizer State [S1, unofficial]
    if os.path.exists(optimizer_path):
        optimizer_state_dict = torch.load(optimizer_path, map_location='cpu')
        optimizer.load_state_dict(optimizer_state_dict)
        
    # Step 6: Load Gradient Scaler State if applicable [S1, unofficial]
    if scaler is not None and os.path.exists(scaler_path):
        scaler_state = torch.load(scaler_path, map_location='cpu')
        scaler.load_state_dict(scaler_state)
        
    # Step 7: Log and Return [S2, unofficial]
    print(f"Resuming training from iteration {last_iteration} (next: {start_iteration})")
    
    return start_iteration
```

### Parameters and Edge Cases
- **`checkpoint_dir`**: Must point to a valid directory containing checkpoint subfolders [S2, unofficial].
- **Precision**: Ensure `map_location='cpu'` or appropriate device mapping when loading tensors to avoid CUDA memory errors if the checkpoint was saved on a different GPU configuration [G].
- **Optimizer Compatibility**: The optimizer state dictionary structure must match the current optimizer type and hyperparameters [G].
- **Gaussian PLY Format**: The PLY file must contain the exact same fields (position, scale, rotation, opacity, SH coefficients) as expected by the representation structure [S2, unofficial].

## Subtopics

### Checkpoint Serialization
A variant focusing on the saving mechanism [S2, S3, unofficial]. It saves the model state at specific iteration intervals defined by `checkpoint_iterations` or `save_interval` [S2, S3, unofficial]. For Gaussian models, it explicitly saves uncompressed parameters to a `point_cloud.ply` file and weights to a `.pth` file [S2, unofficial]. For other methods, it may serialize the entire model state into a single `.pth` file at iterations specified in a list `checkpoint_iterations` [S3, unofficial]. The serialization step is triggered if `iteration == 0` or `iteration % save_interval == 0` [S2, unofficial].

### Temporal NeRF Initialization
A technique for dynamic NeRF sequences to reduce temporal flickering [S4, unofficial]. Instead of training each timestep independently, the network weights from the previous timestep (saved after approximately 500 steps) are loaded as the initialization for the current timestep's training [S4, unofficial]. This leverages the checkpoint loading mechanism to transfer learned features across time, improving continuity [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Loading is $O(N)$ where $N$ is the number of parameters, dominated by disk I/O and tensor deserialization [G].
- **Memory Complexity**: $O(N)$ to hold the model and optimizer states in memory during load [G].
- **Strengths**: Enables long-running training without data loss; allows fine-tuning on new data; facilitates distributed training restarts [G].
- **Limitations**: Checkpoint files can be large (GBs for high-res NeRFs or dense Gaussians); resuming requires exact code and configuration compatibility; optimizer state mismatches can cause instability [G].
- **When to use**: When training takes hours/days; when interrupted by hardware failures; when fine-tuning a pre-trained model [G].

## Background
Checkpointing is a standard practice in deep learning, originating from the need to manage long training times in early neural network research [S1, unofficial]. The specific practice of saving PLY files for Gaussian parameters emerged with the popularity of 3D Gaussian Splatting [S2, unofficial]. Temporal checkpoint initialization for dynamic scenes was developed to address flickering artifacts in animated NeRF sequences [S4, unofficial].

## Sources
[S1] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S2] LiuXiangrui/CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
[S3] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S4] Slow Motion "Bullet Time" with NeRFs, https://labs.laan.com/blogs/slow-motion-bullet-time-with-nerf-neural-radiance-fields, fetched 2026-10-29 (unofficial)
