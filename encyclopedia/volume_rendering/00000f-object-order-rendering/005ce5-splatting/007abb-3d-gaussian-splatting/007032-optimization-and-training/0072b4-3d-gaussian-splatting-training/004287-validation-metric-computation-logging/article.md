# Validation Metric Computation & Logging

Also called: Testing Loop Evaluation, Validation Metrics

## Overview
This method computes quantitative validation metrics, primarily PSNR and L1 loss, on rendered novel views during training and logs detailed performance statistics to disk [S1, unofficial][S2, unofficial][S3, unofficial]. It builds on [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by providing the evaluation loop that runs at specified intervals [G].

## How it works
**Inputs:**
- Neural rendering model (weights and scene representation) [S1, unofficial].
- Scene data and camera lists [S1, unofficial][S2, unofficial].
- Configuration parameters: `testing_iterations` (list of iteration numbers to run validation), `show_idx` (index for saving a visual example), `show_path` (directory for saving JPEGs) [S1, unofficial][S2, unofficial].

**Outputs:**
- Mean PSNR score (float) [S1, unofficial].
- Optional saved JPEG image of a novel view [S1, unofficial].
- CSV log file with timing and resource usage [S3, unofficial].

**Data Structures:**
- `psnr_list`: List of floats storing PSNR values for each view [S1, unofficial].
- `validation_configs`: Dictionary mapping configuration names to camera lists [S2, unofficial].
  - `'test'`: Full test set cameras.
  - `'train'`: 5 evenly spaced cameras from the training set (indices 5 to 30 step 5) [S2, unofficial].

**Steps:**
1. **Initialization:** Clear CUDA cache with `torch.cuda.empty_cache()` [S1, unofficial]. Initialize `psnr_list = []` [S1, unofficial]. Select one random index for visualization [S1, unofficial].
2. **Trigger Check:** If current iteration is not in `testing_iterations`, skip validation [S2, unofficial].
3. **Camera Selection:** Define `validation_configs` with `'test'` using the full test set and `'train'` using the sampled training cameras [S2, unofficial].
4. **Evaluation Loop:** For each camera in each config: fetch data, run model forward pass with `is_train=False`, render novel view [S1, unofficial]. Clamp rendered image and ground truth to $[0.0, 1.0]$ [S2, unofficial]. Compute L1 loss and PSNR, accumulate them [S2, unofficial]. If current index equals `show_idx`: detach tensor, multiply by 255, permute to HWC, convert to numpy, save as JPEG [S1, unofficial].
5. **Aggregation:** Compute mean PSNR and mean L1 by dividing accumulated sums by the number of cameras [S2, unofficial]. Round mean PSNR to 4 decimal places [G]. If $\text{mean\_psnr} < 10$, print error message and exit [S1, unofficial]. Log PSNR to logger [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
import torch

def compute_validation_metrics(model, scene, iteration, testing_iterations, show_path):
    if iteration not in testing_iterations:
        return None

    torch.cuda.empty_cache()
    psnr_list = []
    show_idx = random.randint(0, 100)  # Select one random index for visualization [S1, unofficial]

    # Camera selection based on validation_configs [S2, unofficial]
    test_cameras = scene.getTestCameras()
    train_cameras = scene.getTrainCameras()
    train_indices = list(range(5, 31, 5))
    train_indices = [i for i in train_indices if i < len(train_cameras)]
    train_cameras_sampled = [train_cameras[i] for i in train_indices]

    validation_configs = {
        'test': test_cameras,
        'train': train_cameras_sampled
    }

    for config_name, cameras in validation_configs.items():
        for idx, camera in enumerate(cameras):
            # Fetch data for validation phase [S1, unofficial]
            data = fetch_data(phase='val')  # Not given in the sources.

            with torch.no_grad():
                data, _, _ = model(data, is_train=False)
                data = pts2render(data, bg_color=0.0)  # Not given in the sources.

                render_img = data['novel_view']['img_pred'][0]
                gt_img = data['novel_view']['img_gt'][0]

                render_img = torch.clamp(render_img, 0.0, 1.0)
                gt_img = torch.clamp(gt_img, 0.0, 1.0)

                # Compute metrics [S2, unofficial]
                mse = torch.mean((render_img - gt_img) ** 2)
                psnr_val = 10 * math.log10(1.0 / mse) if mse > 0 else float('inf')
                l1_val = torch.mean(torch.abs(render_img - gt_img))

                psnr_list.append(psnr_val)

                # Save visualization if index matches [S1, unofficial]
                if idx == show_idx:
                    tmp_novel = render_img.detach() * 255
                    tmp_novel = tmp_novel.permute(1, 2, 0).cpu().numpy()
                    img_name = f"{show_path}/{config_name}_{idx}.jpg"
                    # Standard JPEG save operation [G]
                    pass

    # Aggregation [S2, unofficial]
    mean_psnr = sum(psnr_list) / len(psnr_list)
    mean_psnr = round(mean_psnr, 4)

    if mean_psnr < 10:
        print(f"Error: PSNR {mean_psnr} < 10")
        exit()

    print(f"Logged PSNR: {mean_psnr}")
    return mean_psnr
```

## Subtopics

### Training Performance Logging
Logs training performance metrics to a CSV file, including steps, timing, GPU samples, splats, VRAM, RSS, and pause state, with automatic session directory management [S3, unofficial]. It uses the environment variable `TRAIN_PERF` to enable logging: `'1'` logs to `run_dir`, other values log to a specified path, and empty/disabled values log nothing [S3, unofficial]. The CSV header includes: `unix_ms,step,steps,interval_s,step_s,data_wait_s,gpu_sampled_s,gpu_sampled_steps,save_s,divisor,splats,vram_bytes,rss_bytes,paused` [S3, unofficial]. On initialization, it checks `TRAIN_PERF`; if enabled, it creates the session directory and opens `train_perf.csv` with the header [S3, unofficial]. During training, it records step timing, GPU sampling time, save time, splat count, VRAM, RSS, and pause state at each tick [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Proportional to the number of validation cameras and the cost of a forward pass [G]. Validation runs at sparse intervals (`testing_iterations`), so it does not dominate training time if intervals are large [G].
- **Memory Complexity:** Requires memory for rendering all validation views. `torch.cuda.empty_cache()` is called before validation to free unused memory [S1, unofficial].
- **Strengths:** Provides objective quality metrics (PSNR/L1) and visual checks (JPEGs) to monitor convergence [S1, unofficial][S2, unofficial].
- **Limitations:** PSNR/L1 may not correlate perfectly with perceptual quality [G]. Computation can be slow for large test sets [G].
- **When to use:** During training to monitor model quality and detect overfitting or divergence [G].
- **When not to use:** For real-time inference or when computational resources are extremely limited [G].

## Background
Originated from standard evaluation practices in differentiable rendering pipelines, where held-out camera poses are rendered and compared against ground truth to track reconstruction fidelity [G]. This evaluation procedure follows standard practices in neural rendering frameworks, where validation loops are integrated into the training schedule to provide periodic quality assessments [G].

## Sources
[S1] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S2] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S3] harry7557558/spirula-studio, https://github.com/harry7557558/spirula-studio, fetched 2026-10-27 (unofficial)
