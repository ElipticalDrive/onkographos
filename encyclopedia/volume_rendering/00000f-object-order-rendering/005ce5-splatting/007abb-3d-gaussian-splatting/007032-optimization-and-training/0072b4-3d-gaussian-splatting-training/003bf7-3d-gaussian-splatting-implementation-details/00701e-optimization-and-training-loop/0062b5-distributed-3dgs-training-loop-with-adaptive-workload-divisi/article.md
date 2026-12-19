# Distributed 3DGS Training Loop with Adaptive Workload Division

Also called: Batched Distributed 3DGS Training, Grendel-GS Training Pipeline

## Overview
This method implements a distributed training workflow for 3D Gaussian Splatting that batches camera selection, divides rendering workloads across multiple GPUs using an adaptive strategy history, synchronizes losses, and schedules densification and spherical harmonics (SH) degree updates [S1, unofficial]. It differs from standard gradient accumulation by optionally scaling gradients by batch size to avoid explicit accumulation buffers [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `train_dataset`: Dataset providing camera poses and images [S1, unofficial].
- `gaussians`: Current state of 3D Gaussian primitives [S1, unofficial].
- `opt_args`: Configuration object containing `iterations`, `bsz`, `lambda_dssim`, `lr_scale_mode`, `local_sampling`, `backend`, `save_iterations`, `checkpoint_iterations`, `testing_iterations`, and `save_strategy_history` [S1, unofficial].
- `start_from_this_iteration`: Starting iteration number [S1, unofficial].
- `utils`: Utility module providing `WORLD_SIZE`, `DEFAULT_GROUP`, and `check_update_at_this_iter` [S1, unofficial].

**Outputs:**
- Updated `gaussians` state [S1, unofficial].
- Strategy history saved to JSON if `args.save_strategy_history` is true [S1, unofficial].
- Checkpoint files (`.pth`) saved at specified iterations [S1, unofficial].

### Data Structures
- `batched_screenspace_pkg`: Dictionary containing `"batched_cuda_args"`, a list of CUDA argument structures each containing a `"stats_collector"` field [S1, unofficial].
- `batched_losses`: Tensor of shape `(N, 2)` where $N$ is the batch size. Index 0 holds the first loss component ($L_0$), and index 1 holds the second loss component ($L_1$) [S1, unofficial].
- `strategy_history`: List recording past workload assignments [S1, unofficial].
- `batched_strategies`: List of strategies assigned to each camera in the current batch [S1, unofficial].
- `gpuid2tasks`: Mapping of GPU IDs to the list of tasks (camera indices) assigned to them [S1, unofficial].

### Parameters
- `args.bsz`: Batch size per iteration step. Controls loop range and gradient scaling divisor [S1, unofficial].
- `args.lambda_dssim`: Weight for DSSIM loss component. Default value not specified in sources [S1, unofficial].
- `args.lr_scale_mode`: Controls gradient scaling behavior. If not equal to `"accumu"`, gradients are explicitly divided by batch size before optimizer step [S1, unofficial].
- `args.local_sampling`: Boolean flag. If true, enables distributed camera index gathering across GPUs using `all_gather_into_tensor` [S1, unofficial].
- `args.save_iterations` / `args.checkpoint_iterations`: Lists of iteration numbers triggering Gaussian saves or full checkpoint saves respectively [S1, unofficial].
- `args.testing_iterations`: List of iteration numbers triggering evaluation [S1, unofficial].
- `args.save_strategy_history`: Boolean flag. If true, saves strategy history to JSON [S1, unofficial].

### Numbered Steps
1. Initialize training loop from `start_from_this_iteration` to `opt_args.iterations` with step size `args.bsz`. Update progress bar every `args.bsz` iterations [S1, unofficial].
2. Log EMA loss to progress bar every 30 batches: `iteration // args.bsz % 30 == 0` [S1, unofficial].
3. Update learning rate and increment trained batch counter. Clear timers. Start NVTX range if profiling [S1, unofficial].
4. Upscale spherical harmonics (SH) degree by one level every 1000 iterations using `utils.check_update_at_this_iter(iteration, args.bsz, 1000, 0)` [S1, unofficial].
5. Select cameras for the batch. If `args.local_sampling` is true, assert `args.bsz % utils.WORLD_SIZE == 0`, gather local indices across GPUs via `torch.distributed.all_gather_into_tensor`, convert to numpy, and fetch camera objects. Otherwise, fetch directly via `train_dataset.get_batched_cameras(args.bsz)` [S1, unofficial].
6. Initialize workload division strategy by calling `start_strategy_final(batched_cameras, strategy_history)` to get `batched_strategies` and `gpuid2tasks` [S1, unofficial].
7. Load camera data from CPU to all GPUs using `load_camera_from_cpu_to_all_gpu(batched_cameras, batched_strategies, gpuid2tasks)` [S1, unofficial].
8. Preprocess 3DGS and perform all-to-all communication. If `args.backend == "gsplat"`, call `gsplat_distributed_preprocess3dgs_and_all2all_final`; otherwise call `distributed_preprocess3dgs_and_all2all_final` [S1, unofficial].
9. Render images and extract compute locations. Call `gsplat_render_final` or `render_final` with `batched_screenspace_pkg` and `batched_strategies`. Extract `batch_statistic_collector` from `batched_screenspace_pkg["batched_cuda_args"]` [S1, unofficial].
10. Compute loss by calling `batched_loss_computation` with rendered images, cameras, compute locations, strategies, and statistic collectors [S1, unofficial].
11. Execute backward pass: `loss_sum.backward()` [S1, unofficial].
12. Update workload division strategy by calling `finish_strategy_final(batched_cameras, strategy_history, batched_strategies, batch_statistic_collector)` [S1, unofficial].
13. Synchronize losses across GPUs using `dist.all_reduce(batched_losses, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)` [S1, unofficial].
14. Update EMA loss for logging: if `ema_loss_for_log` is None, set to mean of `batched_loss_cpu`; otherwise, $EMA = 0.6 \cdot EMA + 0.4 \cdot \text{mean}(batched\_loss\_cpu)$ [S1, unofficial].
15. Trigger evaluation if current iteration matches `testing_iterations`. Log validation configs for test and train sets [S1, unofficial].
16. Perform densification by calling `gsplat_densification` or `densification` with current iteration, scene, gaussians, and screenspace package [S1, unofficial].
17. Save Gaussians if iteration falls within `args.save_iterations`. Write strategy history to JSON if `args.save_strategy_history` is true. Save checkpoints if iteration falls within `args.checkpoint_iterations`. Create directory, synchronize ranks via `torch.distributed.barrier`, and save `gaussians.capture()` and iteration to `.pth` file [S1, unofficial].

### Formulas
**Combined Batch Loss:**
The total loss for a batch is computed as:
$$L_{batch} = (1 - \lambda_{dssim}) \cdot L_{0} + \lambda_{dssim} \cdot (1 - L_{1})$$
Where:
- $L_{0}$ is the first loss component [S1, unofficial].
- $L_{1}$ is the second loss component [S1, unofficial].
- $\lambda_{dssim}$ is `args.lambda_dssim` [S1, unofficial].

**EMA Loss Update:**
$$EMA_{new} = 0.6 \cdot EMA_{old} + 0.4 \cdot \text{mean}(batched\_loss\_cpu)$$
Where $EMA_{old}$ is the previous EMA value, and $\text{mean}(batched\_loss\_cpu)$ is the mean of the synchronized loss tensor across GPUs [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distributed_3dgs_training_loop(
    train_dataset, gaussians, opt_args, start_from_this_iteration, utils, dist, torch, os
):
    ema_loss_for_log = None
    strategy_history = []
    total_iterations = opt_args.iterations
    bsz = opt_args.bsz
    lambda_dssim = opt_args.lambda_dssim
    
    for iteration in range(start_from_this_iteration, total_iterations + 1, bsz):
        # Step 1: Progress bar update every bsz iterations
        # (Implementation detail omitted)
        
        # Step 2: Log EMA loss every 30 batches
        if (iteration // bsz) % 30 == 0:
            if ema_loss_for_log is not None:
                print(f"[ITER {iteration}] EMA Loss: {ema_loss_for_log}")
                
        # Step 3: State update
        # Source does not provide implementation for update_learning_rate, increment_trained_batch_counter, clear_timers, start_nvtx_range
        # update_learning_rate(opt_args)
        # increment_trained_batch_counter()
        # clear_timers()
        # if profiling_enabled: start_nvtx_range()
        
        # Step 4: SH Degree Update
        if utils.check_update_at_this_iter(iteration, bsz, 1000, 0):
            # Source does not provide implementation for upscale_sh_degree
            pass
                
        # Step 5: Camera Selection
        if opt_args.local_sampling:
            assert bsz % utils.WORLD_SIZE == 0, "Batch size must be divisible by WORLD_SIZE"
            local_indices = torch.arange(bsz // utils.WORLD_SIZE, device="cuda")
            gathered_indices = torch.zeros(bsz, dtype=torch.long, device="cuda")
            dist.all_gather_into_tensor(gathered_indices, local_indices)
            batched_cameras = [train_dataset.get_camera(idx.item()) for idx in gathered_indices.cpu().numpy()]
        else:
            batched_cameras = train_dataset.get_batched_cameras(bsz)
                
        # Step 6: Workload Division Initialization
        # Source does not provide implementation for start_strategy_final
        batched_strategies, gpuid2tasks = [], {}
            
        # Step 7: Load Camera Data
        # Source does not provide implementation for load_camera_from_cpu_to_all_gpu
        pass
            
        # Step 8: Preprocessing and All-to-All
        if opt_args.backend == "gsplat":
            # Source does not provide implementation for gsplat_distributed_preprocess3dgs_and_all2all_final
            batched_screenspace_pkg = {}
        else:
            # Source does not provide implementation for distributed_preprocess3dgs_and_all2all_final
            batched_screenspace_pkg = {}
                
        # Step 9: Rendering
        # Source does not provide implementation for gsplat_render_final or render_final
        pass
            
        # Extract statistic collector
        batch_statistic_collector = batched_screenspace_pkg.get("batched_cuda_args", [{}])[0].get("stats_collector", None)
            
        # Step 10: Loss Computation
        # Source does not provide implementation for batched_loss_computation
        # batched_losses shape: (N, 2)
        batched_losses = torch.zeros(bsz, 2)
            
        # Step 11: Backward Pass
        loss_sum = torch.sum((1 - lambda_dssim) * batched_losses[:, 0] + lambda_dssim * (1 - batched_losses[:, 1]))
        loss_sum.backward()
            
        # Step 12: Workload Division Finalization
        # Source does not provide implementation for finish_strategy_final
        pass
            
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
            # Source does not provide implementation for evaluate_and_log
            pass
                
        # Step 16: Densification
        if opt_args.backend == "gsplat":
            # Source does not provide implementation for gsplat_densification
            pass
        else:
            # Source does not provide implementation for densification
            pass
                
        # Step 17: Saving
        if iteration in opt_args.save_iterations:
            # Source does not provide implementation for save_gaussians
            pass
                
        if opt_args.save_strategy_history:
            # Source does not provide implementation for save_strategy_history_to_json
            pass
                
        if iteration in opt_args.checkpoint_iterations:
            # Rank 0 creates directory
            if dist.get_rank() == 0:
                checkpoint_dir = os.path.join(opt_args.output_dir, f"checkpoint_{iteration}")
                os.makedirs(checkpoint_dir, exist_ok=True)
            # Synchronize ranks
            dist.barrier(group=utils.DEFAULT_GROUP)
            # Save checkpoint
            checkpoint_path = os.path.join(opt_args.output_dir, f"checkpoint_{iteration}.pth")
            torch.save({'gaussians': gaussians.capture(), 'iteration': iteration}, checkpoint_path)
                
        # Optimizer Step with Gradient Scaling
        if opt_args.lr_scale_mode != "accumu":
            for param in gaussians.parameters():
                if param.grad is not None:
                    param.grad /= bsz
        # optimizer.step() # Source does not provide implementation
```

### Edge Cases and Pitfalls
- **Local Sampling Constraint**: When `args.local_sampling` is enabled, `args.bsz` must be divisible by `utils.WORLD_SIZE`. The code asserts this condition (`assert args.bsz % utils.WORLD_SIZE == 0`) [S1, unofficial].
- **Checkpoint Race Condition**: Checkpoint saving requires rank synchronization to prevent race conditions on directory creation. Rank 0 creates the folder, and all ranks call `torch.distributed.barrier` before saving [S1, unofficial].
- **Gradient Scaling**: If `args.lr_scale_mode` is not equal to `"accumu"`, gradients are explicitly divided by the batch size before the optimizer step to avoid explicit accumulation buffers [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Dominated by rendering and all-to-all communication steps [S1, unofficial].
- **Memory Complexity**: Scales with the number of Gaussians and batch size; distributed approach allows larger batches or more Gaussians than a single GPU [S1, unofficial].
- **Scaling**: Scales with the number of GPUs, provided the batch size is divisible by the world size when using local sampling [S1, unofficial].
- **Strengths**: Adaptive workload division handles load imbalance; distributed rendering allows for large-scale scenes; optional gradient scaling simplifies implementation compared to explicit accumulation [S1, unofficial].
- **Limitations**: Requires careful configuration of batch size and sampling mode; overhead from all-to-all communication and strategy updates [S1, unofficial].

## Background
The method implements a distributed training workflow for 3D Gaussian Splatting [S1, unofficial]. It was developed to parallelize rendering and optimization steps across multiple GPUs [S1, unofficial].

## Sources
[S1] nyu-systems/Grendel-GS, https://github.com/nyu-systems/Grendel-GS, fetched 2026-10-27 (unofficial)
