# Random Camera Sampling

Also called: Camera Sampling

## Overview
Random Camera Sampling is a method that randomly samples a fixed number of cameras from a pre-existing viewpoint stack [S1, unofficial]. It differs from its sibling [Random Pose Selection](8187-random-pose-selection.md) by drawing from a discrete set of known viewpoints rather than generating continuous poses within a bounding volume [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- `my_viewpoint_stack`: The list of viewpoint cameras to sample from [S1, unofficial].
- `num_cams`: The number of cameras to sample [S1, unofficial].

**Outputs:**
- `camlist`: A list of sampled camera objects [S1, unofficial].

**Data Structures:**
- `my_viewpoint_stack`: A dynamic list (array) of camera structures.
- `camlist`: A dynamic list (array) of camera structures.

**Parameters:**
- `num_cams`: The number of cameras to generate. In the reference implementation, this is fixed at 10 [S1, unofficial].

**Steps:**
1. Initialize `num_cams` to 10 and `camlist` to an empty list [S1, unofficial].
2. Loop `num_cams` times:
    a. Generate a random index `loc = randint(0, len(my_viewpoint_stack) - 1)` [S1, unofficial].
    b. Pop the camera at `loc` from `my_viewpoint_stack` and append it to `camlist` [S1, unofficial].
3. Return `camlist` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def random_camera_sampling(my_viewpoint_stack, num_cams=10):
    """Samples num_cams cameras from my_viewpoint_stack without replacement."""
    camlist = []
    for _ in range(num_cams):
        loc = random.randint(0, len(my_viewpoint_stack) - 1)
        camera = my_viewpoint_stack.pop(loc)
        camlist.append(camera)
    return camlist
```

**Edge Cases and Pitfalls:**
- If `num_cams` exceeds the length of `my_viewpoint_stack`, the loop will raise an index error or return fewer cameras than requested; a guard is not given in the sources [G].
- Precision and boundary handling are not specified in the sources [S1, unofficial].

## Subtopics

### [Active Learning Scene Sampling](15489-active-learning-scene-sampling.md)
Not given in the sources.

### [Elliptic Cylinder Sampled Views](17402-elliptic-cylinder-sampled-views.md)
Elliptic Cylinder Sampled Views is a camera trajectory generation method that creates random viewpoints directed at a scene center for computing SDS (Score Distillation Sampling) loss, using an elliptical cylinder that fits the training view positions. It differs from its sibling [Warped Views](17410-warped-views.md) by generating novel, uncorrelated positions on a fitted cylinder rather than rotating existing camera poses.

### [Structured Camera Batch Generation](17801-structured-camera-batch-generation.md)
Generates a list of camera samples (positions) for a 3D dataset, distributing them between close-up views and general views based on a ratio, and sampling directions uniformly or within a hemisphere. It differs from its parent [Random Camera Sampling](15470-random-camera-sampling.md) by enforcing a structured ratio of close-up to general views rather than purely random selection, and from siblings like [Elliptic Cylinder Sampled Views](17402-elliptic-cylinder-sampled-views.md) by using spherical radius constraints rather than elliptic cylinder geometry.

### Random Camera Pose Generation
Generates random camera poses within a scaled and recentered bounding volume, targeting a computed focal depth [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the FastGS repository [S1, unofficial] and referenced in the DOFGS implementation context [S2, unofficial].

## Sources
[S1] fastgs/FastGS, https://github.com/fastgs/FastGS, fetched 2026-10-27 (unofficial)
[S2] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
