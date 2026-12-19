# PSNR and Time Metrics Calculation

## Overview
This method computes quantitative evaluation metrics for volume rendering, specifically Peak Signal-to-Noise Ratio (PSNR) for image quality and rendering time for computational performance [S1, unofficial][S2]. It parses training and rendering logs to identify specific frames and views, calculates per-pixel error against ground truth images, and aggregates these into mean scores [S1, unofficial]. It is distinct from general metric computation by explicitly linking evaluation to specific training epochs and rendering configurations logged during the NeRF training loop [S1, unofficial].

## How it works
**Inputs:**
- `train_log_file`: Path to the training log file containing timestamps and frame indices [S1, unofficial].
- `render_log_file`: Path to the rendering log file containing experiment IDs and view indices [S1, unofficial].
- `images_base_dir`: Root directory containing the rendered and ground truth images [S1, unofficial].
- `view_start_idx`: Starting index of the views to evaluate [S1, unofficial].
- `num_of_views`: Number of views to evaluate [S1, unofficial].
- `frame_start`: Starting frame index for evaluation [S1, unofficial].
- `frame_end`: Ending frame index for evaluation [S1, unofficial].
- `test_set_views`: List of view indices included in the test set [S1, unofficial].
- `train_exp_id`: Extracted training experiment identifier [S1, unofficial].
- `render_exp_id`: Extracted rendering experiment identifier [S1, unofficial].

**Outputs:**
- A CSV file containing per-view average PSNR and total rendering time statistics [S1, unofficial].

**Data Structures:**
- `view_psnrs`: A dictionary mapping `view_id` to a list of PSNR values [S1, unofficial].

**Steps:**
1. **Parse Configuration:** Read `train_log_file` to extract `train_exp_id`, `images_base_dir`, `view_start_idx`, and `num_of_views`. Read `render_log_file` to extract `render_exp_id`, `frame_start`, `frame_end`, and `test_set_views` [S1, unofficial].
2. **Initialize Metrics Storage:** Create an empty dictionary `view_psnrs` mapping `view_id` to a list of PSNR values [S1, unofficial].
3. **Iterate Over Frames and Views:** For each `frame_idx` in `range(frame_start, frame_end + 1)` and each `view_id` in `test_set_views`: construct `orig_path` (rendered image) and `target_path` (ground truth image) [S1, unofficial]. Read `orig_img` and `target_img` using `cv2.imread` [S1, unofficial]. Calculate `psnr` using `cv2.PSNR(orig_img, target_img)` [S1, unofficial]. Append `psnr` to `view_psnrs[view_id]` [S1, unofficial].
4. **Calculate Rendering Time (Optional):** If rendering time is to be measured, parse `train_log_file` for timestamps associated with specific frames using regex patterns: `pattern_start_training = re.compile(r'\[(.*?)\] - Start training frame(\d+)')` and `pattern_end_training = re.compile(r'\[(.*?)\] - End training frame(\d+)')` [S1, unofficial].
5. **Aggregate Results:** For each `view_id` in `view_psnrs`, calculate `avg_psnr` = `sum(view_psnrs[view_id]) / (frame_end - frame_start + 1)` [S1, unofficial]. Store `view_id` and `avg_psnr` in `datas` [S1, unofficial].
6. **Save Results:** Write `datas` to a CSV file with columns `view_id` and `avg_psnr` [S1, unofficial].

**Formulas:**
- PSNR: $$ \text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right) $$
  Where $\text{MAX}_I$ is the maximum possible pixel value (e.g., 255 for 8-bit images) and $\text{MSE}$ is the Mean Squared Error between the rendered and ground truth images [G].
- Average PSNR per View: $$ \text{AvgPSNR}_v = \frac{1}{N} \sum_{i=1}^{N} \text{PSNR}_{v,i} $$
  Where $N$ is the number of frames evaluated for view $v$, calculated as `frame_end - frame_start + 1` [S1, unofficial].

**Parameters:**
- `cv2.PSNR`: Uses default parameters for 8-bit images [G].
- Image format: Typically `.jpg` or `.png` [G].

**Edge Cases and Pitfalls:**
- **Missing Images:** If a rendered or ground truth image is missing, `cv2.imread` returns `None`. The implementation must handle this to avoid crashes [G].
- **Dimension Mismatch:** Ensure rendered and ground truth images have identical dimensions [G].
- **Log Parsing Errors:** Regex patterns for log parsing may fail if log format changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import cv2
import re
import csv
import os

def calculate_psnr_time_metrics(train_log_file, render_log_file, images_base_dir, view_start_idx, num_of_views, frame_start, frame_end, test_set_views, train_exp_id, render_exp_id):
    # Step 1: Parse logs (assumes extraction of train_exp_id, render_exp_id, etc. per [S1, unofficial])
    # Step 2: Initialize storage
    view_psnrs = {view_id: [] for view_id in test_set_views}

    # Step 3: Iterate frames and views
    for frame_idx in range(frame_start, frame_end + 1):
        for view_id in test_set_views:
            orig_path = os.path.join(images_base_dir, f"{render_exp_id}", f"{view_id}", f"{frame_idx:04d}.jpg")
            target_path = os.path.join(images_base_dir, f"{train_exp_id}", f"{view_id}", f"{frame_idx:04d}.jpg")
            orig_img = cv2.imread(orig_path)
            target_img = cv2.imread(target_path)
            if orig_img is None or target_img is None:
                continue
            psnr = cv2.PSNR(orig_img, target_img)
            view_psnrs[view_id].append(psnr)

    # Step 4: Aggregate results
    datas = []
    for view_id, psnr_list in view_psnrs.items():
        if len(psnr_list) > 0:
            avg_psnr = sum(psnr_list) / (frame_end - frame_start + 1)
            datas.append({'view_id': view_id, 'avg_psnr': avg_psnr})

    # Step 5: Save to CSV
    with open('metrics.csv', 'w', newline='') as csvfile:
        fieldnames = ['view_id', 'avg_psnr']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in datas:
            writer.writerow(row)

    return datas
```

## Subtopics

### Performance Measurement
Measures the computational cost of rendering, typically in seconds per image [S2]. Rendering a single 800x800 image takes 25.59 seconds for Vanilla NeRF and 32.35 seconds for PL-NeRF on the Lego scene [S2]. Total rendering time varies with sample counts: (64+64) samples take 19.20 seconds, (64+128) take 25.85 seconds, and (128+64) take 32.35 seconds for PL-NeRF [S2].

### Comparison
Compares the efficiency and quality trade-offs between different NeRF variants [S2]. PL-NeRF converges to a higher training PSNR than Vanilla NeRF under different numbers of samples, despite requiring more FLOPS and being slightly slower due to importance sampling computations [S2].

## Operating characteristics
- **Time Complexity:** The PSNR calculation is $O(P)$ per image pair, where $P$ is the number of pixels [G]. The total time is proportional to the number of frames and views evaluated [G].
- **Memory Complexity:** $O(V \cdot F)$ to store PSNR values, where $V$ is the number of views and $F$ is the number of frames [G]. Images are loaded and discarded, so peak memory is $O(P)$ [G].
- **Measured Performance:** On an Nvidia V100 GPU, training times were 17.78 hours for Vanilla NeRF and 21.43 hours for PL-NeRF [S2]. Rendering times for 800x800 images range from 19.20 to 32.35 seconds depending on the method and sample count [S2].
- **Strengths:** Provides a standard, quantitative measure of rendering quality (PSNR) and computational cost [G].
- **Limitations:** PSNR is not always correlated with perceptual quality [G]. Rendering time measurements are hardware-dependent [G].
- **When to Use:** Standard evaluation of NeRF training progress and final model quality [G].
- **When Not to Use:** When perceptual metrics (e.g., LPIPS) are more relevant, or when real-time performance is the primary concern [G].

## Background
The method is derived from evaluation scripts used in NeRF research [S1, unofficial][S2]. The use of PSNR as a primary metric is standard in the field [G]. The specific log parsing and aggregation logic is detailed in the Dynamic-NGPs repository [S1, unofficial]. Performance comparisons between Vanilla NeRF and PL-NeRF are documented in the PL-NeRF paper [S2].

## Sources
[S1] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)
[S2] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
