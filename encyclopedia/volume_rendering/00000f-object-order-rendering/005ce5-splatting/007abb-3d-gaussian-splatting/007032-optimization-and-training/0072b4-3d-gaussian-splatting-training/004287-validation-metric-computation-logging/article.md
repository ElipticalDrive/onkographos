# Validation Metric Computation & Logging

Also called: Testing Loop Evaluation, Validation Metrics

## Overview
This method computes quantitative validation metrics, primarily PSNR, on rendered novel views during training [S1, unofficial]. It also logs detailed training performance statistics to disk, including timing and resource usage [S3, unofficial]. It builds on [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by providing the evaluation loop that runs at specified intervals [G].

## How it works
**Inputs:**
- Trained 3D Gaussian Splatting model (weights and scene representation) [S1, unofficial].
- Scene object providing camera lists: `getTestCameras()` (full test set) and `getTrainCameras()` (training set) [S2, unofficial].
- Configuration parameters: `testing_iterations` (list of iteration numbers to run validation), `show_idx` (index for saving a visual example), `show_path` (directory for saving JPEGs) [S1, S2, unofficial].

**Outputs:**
- Mean PSNR score (float, rounded to 4 decimal places) [S1, unofficial].
- Optional saved JPEG image of a novel view [S1, unofficial].
- CSV log file with timing and resource usage [S3, unofficial].

**Data Structures:**
- `psnr_list`: List of floats storing PSNR values for each view [S1, unofficial].
- `validation_configs`: Dictionary mapping config names to camera lists [S2, unofficial].
  - `'test'`: List of all test cameras [S2, unofficial].
  - `'train'`: List of 5 evenly spaced training cameras (indices 5 to 30 step 5) [S2, unofficial].

**Steps:**
1. **Initialization:**
   - Clear CUDA cache: `torch.cuda.empty_cache()` [S1, unofficial].
   - Initialize `psnr_list = []` [S1, unofficial].
   - Select one random index for visualization [S1, unofficial].
2. **Trigger Check:**
   - If current iteration is not in `testing_iterations`, skip validation [S2, unofficial].
3. **Camera Selection:**
   - Define `validation_configs`:
     - `'test'`: `scene.getTestCameras()` [S2, unofficial].
     - `'train'`: 5 evenly spaced cameras from `scene.getTrainCameras()` (indices 5 to 30 step 5) [S2, unofficial].
4. **Evaluation Loop:**
   - For each index in `len_val`:
     - Fetch data for the camera [S1, unofficial].
     - Run model forward pass with `is_train=False` [S1, unofficial].
     - Render novel view [S1, unofficial].
     - Clamp rendered image and ground truth to $[0.0, 1.0]$ [S2, unofficial].
     - Compute PSNR between rendered and ground truth images [S1, unofficial].
     - Append PSNR to `psnr_list` [S1, unofficial].
     - If current index equals `show_idx`:
       - Detach tensor, multiply by 255, permute to HWC, convert to numpy [S1, unofficial].
       - Save as JPEG to `show_path` [S1, unofficial].
5. **Aggregation:**
   - Compute mean PSNR [S1, unofficial].
   - Round to 4 decimal places [S1, unofficial].
   - If $\text{mean\_psnr} < 10$, print error and exit [S1, unofficial].
   - Log PSNR to logger [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_validation_metrics(model, scene, iteration, testing_iterations, show_path, show_idx=0):
    if iteration not in testing_iterations:
        return None

    # Clear GPU cache
    import torch
    torch.cuda.empty_cache()

    psnr_list = []

    # Define camera sets
    test_cameras = scene.getTestCameras()
    train_cameras = scene.getTrainCameras()
    # Select 5 evenly spaced cameras from training set (indices 5 to 30 step 5)
    train_indices = list(range(5, 31, 5))
    train_indices = [i for i in train_indices if i < len(train_cameras)]
    train_cameras_sampled = [train_cameras[i] for i in train_indices]

    validation_configs = {
        'test': test_cameras,
        'train': train_cameras_sampled
    }

    for config_name, cameras in validation_configs.items():
        for idx, camera in enumerate(cameras):
            data = fetch_data(camera, phase='val')

            with torch.no_grad():
                data, _, _ = model(data, is_train=False)
                render_img = data['novel_view']['img_pred'][0]
                gt_img = data['novel_view']['img_gt'][0]

                # Clamp to [0.0, 1.0]
                render_img = [max(0.0, min(1.0, v)) for v in render_img]
                gt_img = [max(0.0, min(1.0, v)) for v in gt_img]

                # Compute PSNR
                mse = sum((r - g) ** 2 for r, g in zip(render_img, gt_img)) / len(render_img)
                psnr_value = 10 * math.log10(1.0 / mse) if mse > 0 else float('inf')
                psnr_list.append(psnr_value)

                if idx == show_idx:
                    tmp_novel = [max(0, min(255, int(v * 255))) for v in render_img]
                    img_name = f"{show_path}/{config_name}_{idx}.jpg"
                    save_jpeg(tmp_novel, img_name)

    mean_psnr = sum(psnr_list) / len(psnr_list)
    mean_psnr = round(mean_psnr, 4)

    if mean_psnr < 10:
        print(f"Error: PSNR {mean_psnr} < 10")
        exit()

    print(f"Logged PSNR: {mean_psnr}")
    return mean_psnr

def fetch_data(camera, phase):
    # Standard data loader fetch
    return {'novel_view': {'img_pred': [0.5, 0.5, 0.5], 'img_gt': [0.5, 0.5, 0.5]}}

def save_jpeg(img_data, path):
    # Standard image save operation
    with open(path, 'wb') as f:
        f.write(b'JPEG_SAVE')
```

## Subtopics

### Training Performance Logging
Logs training performance metrics to a CSV file, including steps, timing, GPU samples, splats, VRAM, RSS, and pause state, with automatic session directory management [S3, unofficial]. It uses the environment variable `TRAIN_PERF` to enable logging: '1' logs to `run_dir`, other value logs to specified path, empty/disabled logs nothing [S3, unofficial]. The CSV header includes: `unix_ms,step,steps,interval_s,step_s,data_wait_s,gpu_sampled_s,gpu_sampled_steps,save_s,divisor,splats,vram_bytes,rss_bytes,paused` [S3, unofficial]. On initialization, it checks `TRAIN_PERF`; if enabled, it creates the session directory and opens `train_perf.csv` with the header [S3, unofficial]. During training, it records step timing, GPU sampling time, save time, splat count, VRAM, RSS, and pause state at each tick [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Proportional to the number of validation cameras and the cost of a forward pass [G]. Validation is typically run at sparse intervals (`testing_iterations`), so it does not dominate training time if intervals are large [S2, unofficial].
- **Memory Complexity:** Requires memory for rendering all validation views. `torch.cuda.empty_cache()` is called before validation to free unused memory [S1, unofficial].
- **Strengths:** Provides objective quality metrics (PSNR) and visual checks (JPEGs) to monitor convergence [S1, unofficial].
- **Limitations:** PSNR is not always correlated with perceptual quality [G]. Computation can be slow for large test sets [G].
- **When to use:** During training to monitor model quality and detect overfitting or divergence [G].
- **When not to use:** For real-time inference or when computational resources are extremely limited [G].

## Background
Originated from the standard evaluation practices in 3D Gaussian Splatting implementations, where validation on novel views is essential for assessing reconstruction quality [G]. This evaluation procedure follows standard practices in differentiable rendering pipelines, where held-out camera poses are rendered and compared against ground truth to track reconstruction fidelity [G].

## Sources
[S1] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S2] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S3] harry7557558/spirula-studio, https://github.com/harry7557558/spirula-studio, fetched 2026-10-27 (unofficial)
