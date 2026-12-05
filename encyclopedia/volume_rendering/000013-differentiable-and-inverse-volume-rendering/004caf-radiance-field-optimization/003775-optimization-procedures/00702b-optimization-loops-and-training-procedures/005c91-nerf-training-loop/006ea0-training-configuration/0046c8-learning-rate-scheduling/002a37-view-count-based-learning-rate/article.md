# View-count-based Learning Rate
## Overview
This method adjusts learning rates based on a view-count prior [S1]. Without this prior, peak signal-to-noise ratio (PSNR) can degrade by up to -1.22 in the worst case [S1].

## How it works
The method adjusts learning rates based on a view-count prior [S1].

**Inputs:** Not given in the sources [S1].
**Outputs:** Not given in the sources [S1].
**Data Structures:** Not given in the sources [S1].

**Steps:**
1. Not given in the sources [S1].
2. Not given in the sources [S1].
3. Not given in the sources [S1].
4. Not given in the sources [S1].

**Parameters:** Not given in the sources [S1].

**Edge Cases and Pitfalls:** Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_view_count_learning_rate(base_lr, num_training_views, current_iteration):
    # The exact formula and implementation details are not given in the sources.
    return base_lr
```

## Subtopics

### Adaptive Training Control
A training schedule mechanism that periodically triggers an adaptive control function based on iteration count and training views, while periodically clearing CUDA cache to manage memory [S2, unofficial]. It enables adaptive control when: iteration > control_start_base_interval * num_training_views AND iteration < stop_iteration AND iteration % (control_base_interval * num_training_views) == 0 [S2, unofficial]. If enabled, it calls `self.adaptive_control_function.control()`; otherwise, it skips [S2, unofficial]. Every 1000 iterations, it executes `torch.cuda.empty_cache()` to free unused GPU memory [S2, unofficial].

## Operating characteristics
- **Measured Performance:** Without the view-count prior, PSNR can degrade by up to -1.22 in the worst case [S1].
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Not given in the sources [S1].
- **Limitations:** Not given in the sources [S1].
- **When to Use:** Not given in the sources [S1].
- **When Not to Use:** Not given in the sources [S1].

## Background
The view-count-based learning rate was introduced in the context of Direct Voxel Grid Optimization [S1].

## Sources
[S1] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S2] LiuXiangrui/CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
