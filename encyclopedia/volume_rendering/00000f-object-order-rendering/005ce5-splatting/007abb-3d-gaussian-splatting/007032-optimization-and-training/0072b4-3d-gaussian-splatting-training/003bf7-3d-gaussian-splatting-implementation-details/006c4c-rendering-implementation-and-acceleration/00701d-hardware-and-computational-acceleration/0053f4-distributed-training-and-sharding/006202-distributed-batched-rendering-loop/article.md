# Distributed Batched Rendering Loop

Also called: Distributed 3DGS Rendering Loop

## Overview
A distributed rendering pipeline that processes camera views in batches, divides workload across multiple GPUs, preprocesses 3D Gaussian Splatting data, performs all-to-all communication, renders, and aggregates results across ranks [S1, unofficial]. It sets itself apart from single-GPU rendering by enabling high-resolution and large-scale 3D reconstruction tasks that exceed single GPU memory capacity, and from non-batched distributed systems by supporting batched training using multiple views to improve GPU utilization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A dataset of camera poses and intrinsics; a set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ (as defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md)); pipeline parameters; background color [S1, unofficial].
*   **Outputs:** Rendered images for the batched cameras, aggregated across distributed ranks [S1, unofficial].

**Data Structures:**
*   `batched_cameras`: List of camera parameters for the current batch [S1, unofficial].
*   `batched_strategies`: Strategy object defining how tasks are divided among GPUs [S1, unofficial].
*   `gpuid2tasks`: Mapping structure assigning rendering tasks to specific GPU IDs [S1, unofficial].
*   `batched_screenspace_pkg`: Data structure holding preprocessed 3DGS data and screenspace packages for distributed rendering, passed to `render_final` [S1, unofficial].
*   `compute_locally[i][j]`: 2D boolean array indicating whether the pixel block at $i$-th row and $j$-th column should be computed by the local GPU (used in Pixel Block Scheduling) [S2].

**Parameters:**
*   `args.bsz`: Batch size for camera processing, controls how many views are processed per iteration [S1, unofficial].
*   `args.sample_freq`: Sampling frequency for saving renders. If `!= -1`, only saves every `args.sample_freq`-th image [S1, unofficial].
*   `args.generate_num`: Maximum number of images to generate before breaking the loop [S1, unofficial].
*   Block size: 16x16 pixels (for Pixel Block Scheduling) [S2].

**Steps:**
1.  Iterate over cameras in batches of size `args.bsz` [S1, unofficial].
2.  Determine the number of cameras to load in the current batch [S1, unofficial].
3.  Fetch the next batch of cameras [S1, unofficial].
4.  Compute workload division and GPU-to-task mapping [S1, unofficial].
5.  Transfer camera data from CPU to all GPUs according to the division strategy [S1, unofficial].
6.  Preprocess 3DGS data and execute all-to-all communication across GPUs [S1, unofficial].
7.  Render the batched images [S1, unofficial].
8.  Aggregate rendered images across distributed ranks using sum reduction [S1, unofficial].
9.  Clamp pixel values to valid range and save [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
for idx in range(1, num_cameras + 1, args.bsz):
    num_camera_to_load = min(args.bsz, num_cameras - idx + 1)
    batched_cameras = dataset.get_batched_cameras(num_camera_to_load)
    batched_strategies, gpuid2tasks = start_strategy_final(batched_cameras, strategy_history)
    load_camera_from_cpu_to_all_gpu_for_eval(batched_cameras, batched_strategies, gpuid2tasks)
    batched_screenspace_pkg = distributed_preprocess3dgs_and_all2all_final(
        batched_cameras, gaussians, pipeline, background,
        batched_strategies=batched_strategies, mode="test"
    )
    batched_image, _ = render_final(batched_screenspace_pkg, batched_strategies)
    if utils.DEFAULT_GROUP.size() > 1:
        torch.distributed.all_reduce(batched_image, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)
    batched_image = torch.clamp(batched_image, 0.0, 1.0)
    torchvision.utils.save_image(batched_image, save_path)  # save_path not specified in sources [G]
```

**Edge Cases and Pitfalls:**
*   **Memory Limits:** Single GPU memory capacity limits the number of Gaussians that can be processed, necessitating distribution for high-resolution/large-scale scenes [S1, unofficial].
*   **Scheduler Overhead:** Fine-grained pixel-level scheduling can incur significant overhead; block-based scheduling (e.g., 16x16 pixels) trades off scheduler overhead against uneven workloads [S2].
*   **Communication Volume:** Distributing pixels to balance runtime does not necessarily balance the number of Gaussians each GPU touches; minimizing total communication volume may require GPUs to store varying quantities of Gaussians [S2].

## Subtopics

### Pixel Block Scheduling
A load balancing strategy for distributed 3D Gaussian Splatting training that groups pixels into 16x16 blocks to reduce scheduler overhead while maintaining workload balance across GPUs [S2]. It organizes all pixels from all images in a batch into a single row, divides the row into 16x16 pixel blocks, and allocates these blocks to GPUs instead of individual pixels [S2]. After scheduling, it generates a 2D boolean array `compute_locally[i][j]` indicating whether the pixel block at $i$-th row and $j$-th column should be computed by the local GPU, and renders only the pixels within the blocks where `compute_locally` is true [S2]. The block size is 16x16 pixels [S2].

## Operating characteristics
*   **Time and Memory Complexity:** Enables processing of large-scale scenes (e.g., 40.4 million Gaussians) that exceed single GPU memory limits by distributing parameters and computation across multiple GPUs [S1, unofficial].
*   **Measured Performance:** On the "Rubble" dataset, distributing 40.4 million Gaussians across 16 GPUs achieves a test PSNR of 27.28, compared to 26.28 PSNR with 11.2 million Gaussians on a single GPU [S1, unofficial].
*   **Scaling:** Supports batched training using multiple views to improve GPU utilization [S1, unofficial].
*   **Strengths:** Handles high-resolution and large-scale 3D reconstruction tasks; improves rendering quality by scaling up 3DGS quantity using multiple GPUs [S1, unofficial].
*   **Limitations:** Requires complex distributed communication (all-to-all) and load balancing strategies [S1, unofficial][S2].
*   **When to Use:** When single GPU memory is insufficient for the desired scene resolution or Gaussian count [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Originated with the Grendel system, which partitions 3DGS' parameters and parallelizes computation across multiple GPUs [S1, unofficial]. It relies on sparse all-to-all communication to transfer each required Gaussian to a pixel partition and performs dynamic load balancing [S1, unofficial]. Unlike existing 3DGS systems that train using one camera view image at a time, Grendel supports batched training using multiple views [S1, unofficial]. The simple sqrt(batch size) scaling rule for learning rates was identified as highly effective [S1, unofficial].

## Sources
[S1] nyu-systems/Grendel-GS, https://github.com/nyu-systems/Grendel-GS, fetched 2026-10-27 (unofficial)
[S2] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
