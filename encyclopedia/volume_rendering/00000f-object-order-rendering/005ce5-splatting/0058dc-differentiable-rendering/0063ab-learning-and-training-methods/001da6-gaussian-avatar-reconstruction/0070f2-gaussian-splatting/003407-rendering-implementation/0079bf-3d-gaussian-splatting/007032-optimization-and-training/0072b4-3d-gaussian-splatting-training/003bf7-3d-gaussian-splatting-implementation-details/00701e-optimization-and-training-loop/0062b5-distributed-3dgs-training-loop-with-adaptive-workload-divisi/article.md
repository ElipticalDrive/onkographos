# Distributed 3DGS Training Loop with Adaptive Workload Division

Also called: Batched Distributed 3DGS Training, Grendel-GS Training Pipeline

## Overview
This method implements a distributed training workflow for 3D Gaussian Splatting (3DGS) that batches camera selection, divides rendering workloads across multiple GPUs using an adaptive strategy history, synchronizes losses, and schedules densification and spherical harmonics (SH) degree updates [S1, unofficial]. It differs from standard gradient accumulation by optionally scaling gradients by batch size to avoid explicit accumulation buffers, and it addresses the load imbalance inherent in splatting by dynamically assigning camera batches to GPUs based on historical rendering costs [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `train_dataset`: A dataset object providing camera poses and images.
- `gaussians`: The current state of 3D Gaussian primitives (positions, covariances, opacities, SH coefficients).
- `opt_args`: Configuration object containing `iterations`, `bsz` (batch size), `lambda_dssim`, `lr_scale_mode`, `local_sampling`, `backend`, `save_iterations`, `checkpoint_iterations`, `testing_iterations`, and `save_strategy_history`.
- `start_from_this_iteration`: Integer indicating the starting iteration number.
- `utils`: Utility module providing `WORLD_SIZE`, `DEFAULT_GROUP`, and helper functions like `check_update_at_this_iter`.

**Outputs:**
- Updated `gaussians` state.
- Strategy history saved to JSON if enabled.
- Checkpoint files (`.pth`) saved at specified iterations.

### Data Structures
- `batched_screenspace_pkg`: Dictionary containing `"batched_cuda_args"`. Each element in the list is a CUDA argument structure containing a `"stats_collector"` field.
- `batched_losses`: Tensor of shape `(N, 2)` where $N$ is the batch size. Index 0 holds the first loss component ($L_0$), and index 1 holds the second loss component ($L_1$).
- `strategy_history`: List of dictionaries or objects recording past workload assignments and their associated costs (implied by `start_strategy_final` and `finish_strategy_final`).
- `batched_strategies`: List of strategies assigned to each camera in the current batch.
- `gpuid2tasks`: Mapping of GPU IDs to the list of tasks (camera indices) assigned to them.

### Parameters
- `args.bsz`: Batch size per iteration step. Controls the loop range and gradient scaling divisor [S1, unofficial].
- `args.lambda_dssim`: Weight for the DSSIM loss component. Default value not specified in sources [S1, unofficial].
- `args.lr_scale_mode`: String controlling gradient scaling. If not equal to `"accumu"`, gradients are explicitly divided by batch size before the optimizer step [S1, unofficial].
- `args.local_sampling`: Boolean flag. If true, enables distributed camera index gathering across GPUs using `all_gather_into_tensor` [S1, unofficial].
- `args.save_iterations`: List of iteration numbers triggering Gaussian saves [S1, unofficial].
- `args.checkpoint_iterations`: List of iteration numbers triggering full checkpoint saves [S1, unofficial].
- `args.testing_iterations`: List of iteration numbers triggering evaluation [S1, unofficial].
- `args.save_strategy_history`: Boolean flag. If true, saves the strategy history to JSON [S1, unofficial].

### Numbered Steps
1. **Initialization**: Initialize the training loop from `start_from_this_iteration` to `opt_args.iterations` with a step size of `args.bsz`. Update the progress bar every `args.bsz` iterations.
2. **Logging**: Log the Exponential Moving Average (EMA) loss to the progress bar every 30 batches (checked via `iteration // args.bsz % 30 == 0`).
3. **State Update**: Update the learning rate and increment the trained batch counter. Clear timers. Start NVTX range if profiling is enabled.
4. **SH Degree Update**: Upscale the spherical harmonics (SH) degree by one level every 1000 iterations using `utils.check_update_at_this_iter(iteration, args.bsz, 1000, 0)` [S1, unofficial].
5. **Camera Selection**:
   - If `args.local_sampling` is true:
     - Assert that `args.bsz` is divisible by `utils.WORLD_SIZE` [S1, unofficial].
     - Gather local camera indices across all GPUs using `torch.distributed.all_gather_into_tensor`.
     - Convert gathered indices to numpy and fetch camera objects.
   - Otherwise:
     - Fetch camera objects directly via `train_dataset.get_batched_cameras(args.bsz)` [S1, unofficial].
6. **Workload Division Initialization**: Initialize the workload division strategy by calling `start_strategy_final(batched_cameras, strategy_history)` to obtain `batched_strategies` and `gpuid2tasks` [S1, unofficial].
7. **Data Loading**: Load camera data from CPU to all GPUs using `load_camera_from_cpu_to_all_gpu(batched_cameras, batched_strategies, gpuid2tasks)` [S1, unofficial].
8. **Preprocessing**: Preprocess 3D Gaussians and perform all-to-all communication.
   - If `args.backend == "gsplat"`, call `gsplat_distributed_preprocess3dgs_and_all2all_final`.
   - Otherwise, call `distributed_preprocess3dgs_and_all2all_final` [S1, unofficial].
9. **Rendering**: Render images and extract compute locations.
   - Call `gsplat_render_final` or `render_final` with `batched_screenspace_pkg` and `batched_strategies`.
   - Extract `batch_statistic_collector` from `batched_screenspace_pkg["batched_cuda_args"]` [S1, unofficial].
10. **Loss Computation**: Compute the loss by calling `batched_loss_computation` with rendered images, cameras, compute locations, strategies, and statistic collectors [S1, unofficial].
11. **Backward Pass**: Execute the backward pass by calling `loss_sum.backward()` [S1, unofficial].
12. **Workload Division Finalization**: Update the workload division strategy by calling `finish_strategy_final(batched_cameras, strategy_history, batched_strategies, batch_statistic_collector)` [S1, unofficial].
13. **Loss Synchronization**: Synchronize losses across GPUs using `dist.all_reduce(batched_losses, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)` [S1, unofficial].
14. **EMA Update**: Update the EMA loss for logging:
    - If `ema_loss_for_log` is None, set it to the mean of `batched_loss_cpu`.
    - Otherwise, update using the formula: $EMA = 0.6 \cdot EMA + 0.4 \cdot \text{mean}(batched\_loss\_cpu)$ [S1, unofficial].
15. **Evaluation**: Trigger evaluation if the current iteration matches `testing_iterations`. Log validation configurations for test and train sets [S1, unofficial].
16. **Densification**: Perform densification by calling `gsplat_densification` or `densification` with the current iteration, scene, gaussians, and screenspace package [S1, unofficial].
17. **Saving**:
    - Save Gaussians if the iteration falls within `args.save_iterations`.
    - Write strategy history to JSON if `args.save_strategy_history` is true [S1, unofficial].
    - Save checkpoints if the iteration falls within `args.checkpoint_iterations`. Create the directory, synchronize ranks via `torch.distributed.barrier`, and save `gaussians.capture()` and the iteration to a `.pth` file [S1, unofficial].

### Formulas
**Combined Batch Loss:**
The total loss for a batch is computed as:
$$L_{batch} = (1 - \lambda_{dssim}) \cdot L_{0} + \lambda_{dssim} \cdot (1 - L_{1})$$
Where:
- $L_{0}$ is the first loss component (typically L1 photometric loss).
- $L_{1}$ is the second loss component (typically DSSIM).
- $\lambda_{dssim}$ is `args.lambda_dssim` [S1, unofficial].

**EMA Loss Update:**
$$EMA_{new} = 0.6 \cdot EMA_{old} + 0.4 \cdot \text{mean}(batched\_loss\_cpu)$$
Where $EMA_{old}$ is the previous EMA value, and $\text{mean}(batched\_loss\_cpu)$ is the mean of the synchronized loss tensor across GPUs [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distributed_3dgs_training_loop(
    train_dataset,
    gaussians,
    opt_args,
    start_from_this_iteration,
    utils,
    dist,
    torch
):
    """
    Distributed training loop for 3D Gaussian Splatting with adaptive workload division.
    """
    # Initialize state
    ema_loss_for_log = None
    strategy_history = []
    
    # Determine total iterations
    total_iterations = opt_args.iterations
    bsz = opt_args.bsz
    
    # Main loop
    for iteration in range(start_from_this_iteration, total_iterations + 1, bsz):
        # Step 1: Progress bar update
        # (Implementation detail: update progress bar every bsz iterations)
        
        # Step 2: Log EMA loss every 30 batches
        if (iteration // bsz) % 30 == 0:
            if ema_loss_for_log is not None:
                print(f"[ITER {iteration}] EMA Loss: {ema_loss_for_log}")
        
        # Step 3: Update learning rate and timers
        update_learning_rate(opt_args)
        increment_trained_batch_counter()
        clear_timers()
        if profiling_enabled:
            start_nvtx_range()
        
        # Step 4: SH Degree Update
        if utils.check_update_at_this_iter(iteration, bsz, 1000, 0):
            upscale_sh_degree(gaussians, level=1)
        
        # Step 5: Camera Selection
        if opt_args.local_sampling:
            assert bsz % utils.WORLD_SIZE == 0, "Batch size must be divisible by WORLD_SIZE"
            local_indices = get_local_camera_indices(bsz)
            gathered_indices = torch.zeros(bsz, dtype=torch.long)
            dist.all_gather_into_tensor(gathered_indices, local_indices)
            batched_cameras = [train_dataset.get_camera(idx.item()) for idx in gathered_indices.numpy()]
        else:
            batched_cameras = train_dataset.get_batched_cameras(bsz)
        
        # Step 6: Workload Division Initialization
        batched_strategies, gpuid2tasks = start_strategy_final(batched_cameras, strategy_history)
        
        # Step 7: Load Camera Data
        load_camera_from_cpu_to_all_gpu(batched_cameras, batched_strategies, gpuid2tasks)
        
        # Step 8: Preprocessing and All-to-All
        if opt_args.backend == "gsplat":
            batched_screenspace_pkg = gsplat_distributed_preprocess3dgs_and_all2all_final(gaussians, batched_cameras, batched_strategies)
        else:
            batched_screenspace_pkg = distributed_preprocess3dgs_and_all2all_final(gaussians, batched_cameras, batched_strategies)
        
        # Step 9: Rendering
        if opt_args.backend == "gsplat":
            gsplat_render_final(batched_screenspace_pkg, batched_strategies)
        else:
            render_final(batched_screenspace_pkg, batched_strategies)
        
        # Extract statistic collector
        batch_statistic_collector = batched_screenspace_pkg["batched_cuda_args"][0]["stats_collector"]
        
        # Step 10: Loss Computation
        batched_losses = batched_loss_computation(
            rendered_images=batched_screenspace_pkg["rendered_images"],
            cameras=batched_cameras,
            compute_locations=batched_screenspace_pkg["compute_locations"],
            strategies=batched_strategies,
            statistic_collectors=batched_screenspace_pkg["batched_cuda_args"]
        )
        
        # Step 11: Backward Pass
        # Compute combined loss for each sample in the batch
        lambda_dssim = opt_args.lambda_dssim
        # batched_losses shape: (N, 2), where N is bsz
        # L0 is at index 0, L1 is at index 1
        loss_sum = torch.sum((1 - lambda_dssim) * batched_losses[:, 0] + lambda_dssim * (1 - batched_losses[:, 1]))
        loss_sum.backward()
        
        # Step 12: Workload Division Finalization
        finish_strategy_final(batched_cameras, strategy_history, batched_strategies, batch_statistic_collector)
        
        # Step 13: Loss Synchronization
        dist.all_reduce(batched_losses, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)
        
        # Step 14: EMA Update
        batched_loss_cpu = batched_losses.detach().cpu()
        mean_loss = torch.mean(batched_loss_cpu)
        if ema_loss_for_log is None:
            ema_loss_for_log = mean_loss.item()
        else:
            ema_loss_for_log = 0.6 * ema_loss_for_log + 0.4 * mean_loss.item()
        
        # Step 15: Evaluation
        if iteration in opt_args.testing_iterations:
            evaluate_and_log(gaussians, train_dataset, iteration)
        
        # Step 16: Densification
        if opt_args.backend == "gsplat":
            gsplat_densification(iteration, gaussians, batched_screenspace_pkg)
        else:
            densification(iteration, gaussians, batched_screenspace_pkg)
        
        # Step 17: Saving
        if iteration in opt_args.save_iterations:
            save_gaussians(gaussians, iteration)
        
        if opt_args.save_strategy_history:
            save_strategy_history_to_json(strategy_history, iteration)
        
        if iteration in opt_args.checkpoint_iterations:
            save_checkpoint(gaussians, iteration, opt_args)
        
        # End of iteration
        if profiling_enabled:
            stop_nvtx_range()

def save_checkpoint(gaussians, iteration, opt_args):
    """
    Save checkpoint with rank synchronization.
    """
    # Rank 0 creates the directory
    if dist.get_rank() == 0:
        checkpoint_dir = os.path.join(opt_args.output_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Synchronize all ranks
    dist.barrier(group=utils.DEFAULT_GROUP)
    
    # Save data
    checkpoint_path = os.path.join(opt_args.output_dir, f"checkpoint_{iteration}.pth")
    torch.save({
        'gaussians': gaussians.capture(),
        'iteration': iteration
    }, checkpoint_path)
```

### Edge Cases and Pitfalls
- **Local Sampling Constraint**: When `args.local_sampling` is enabled, `args.bsz` must be divisible by `utils.WORLD_SIZE`. The code asserts this condition (`assert args.bsz % utils.WORLD_SIZE == 0`) [S1, unofficial].
- **Checkpoint Race Condition**: Checkpoint saving requires rank synchronization to prevent race conditions on directory creation. Rank 0 creates the folder, and all ranks call `torch.distributed.barrier` before saving [S1, unofficial].
- **Gradient Scaling**: If `args.lr_scale_mode` is not equal to `"accumu"`, gradients are explicitly divided by the batch size before the optimizer step to avoid explicit accumulation buffers [S1, unofficial].

## Operating characteristics
- **Time Complexity**: The complexity is dominated by the rendering and all-to-all communication steps. The adaptive workload division aims to balance the rendering time across GPUs, reducing the idle time of faster GPUs [S1, unofficial].
- **Memory Complexity**: Memory usage scales with the number of Gaussians and the batch size. The distributed approach allows for larger batch sizes or more Gaussians than a single GPU could handle [S1, unofficial].
- **Measured Performance**: The method was evaluated on 16 GPUs for scenes like "rubble" and "bicycle", and on 4 GPUs for Mip-NeRF 360 scenes [S1, unofficial]. Specific throughput numbers (e.g., 36.40 it/s for rubble) are reported in logs [S1, unofficial].
- **Scaling**: The method scales with the number of GPUs, provided the batch size is divisible by the world size when using local sampling [S1, unofficial].
- **Strengths**: Adaptive workload division handles load imbalance; distributed rendering allows for large-scale scenes; optional gradient scaling simplifies implementation compared to explicit accumulation [S1, unofficial].
- **Limitations**: Requires careful configuration of batch size and sampling mode; overhead from all-to-all communication and strategy updates [S1, unofficial].
- **When to Use**: Large-scale 3DGS training where a single GPU cannot handle the memory or compute requirements, and load imbalance is a concern [S1, unofficial].
- **When Not to Use**: Small-scale scenes where the overhead of distributed communication outweighs the benefits, or when strict reproducibility with single-GPU training is required [S1, unofficial].

## Background
The method originates from the Grendel-GS project, an unofficial implementation of distributed 3D Gaussian Splatting training [S1, unofficial]. It was developed to address the scalability issues of 3DGS training on large datasets and scenes, leveraging distributed computing principles to parallelize the rendering and optimization steps [S1, unofficial].

## Sources
[S1] nyu-systems/Grendel-GS, https://github.com/nyu-systems/Grendel-GS, fetched 2026-10-27 (unofficial)
