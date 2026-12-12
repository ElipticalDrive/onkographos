# Engagement Estimation

Also called: Engagement Estimation Timer, Viewport Predictor with Engagement Statistics

## Overview
Engagement Estimation is a module that processes user interaction data to evaluate the type, parameters, speed, and duration of engagement, potentially predicting consecutive viewpoints or regions of interest [S1, unofficial]. It calculates engagement metrics for rotation, panning, and zooming interactions using a timer [S2, unofficial].

## How it works
The module processes interaction events to evaluate engagement type, parameters, speed, and duration [S1, unofficial]. It outputs engagement duration, interaction speed, interaction type, and for zooming, the coordinates of the user-interaction point (the position of initial interaction on the object) [S2, unofficial]. For rotation and panning, no additional semantic-dependent navigation coordinates are output by default [S2, unofficial].

**Data Structures:**
* `Timer`: Scalar tracking elapsed interaction time [S2, unofficial].
* `LastInteractionDuration`: Scalar storing the duration of the most recently completed interaction [S2, unofficial].
* `InteractionPoint`: 3D vector storing the initial interaction coordinates for zooming events [S2, unofficial].

**Steps:**
1. Initialize `Timer` to zero when an interaction begins [G].
2. Update `Timer` continuously with elapsed time during the interaction [G].
3. Evaluate interaction speed based on parameter changes [S1, unofficial].
4. If the interaction type is zooming, record the initial interaction coordinates as `InteractionPoint` [S2, unofficial].
5. When the interaction ends, store the current `Timer` value to `LastInteractionDuration`, then zero `Timer` [S2, unofficial].
6. Incorporate `LastInteractionDuration`, speed, and type to evaluate engagement and predict consecutive viewpoints [S1, unofficial].

**Formulas:**
* Engagement duration is tracked by `Timer` [S2, unofficial].
* Interaction speed is evaluated but no explicit mathematical formula is provided [S1, unofficial].
* An exponential function $S(t)$ maps duration to $[0, 1]$ for animation scoring, but exact parameters are not given [S2, unofficial].

**Parameters:**
* Timer resolution: Not given in the sources. [G]
* Exponential function parameters: Not given in the sources. [G]

**Edge Cases and Pitfalls:**
* The module handles rotation, panning, and zooming as separate instances [S2, unofficial].
* The `InteractionPoint` strictly uses the initial interaction position [S2, unofficial].
* The timer is zeroed only upon interaction completion [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Engagement Estimation Module
timer = 0.0
last_interaction_duration = 0.0
interaction_point = None

def start_interaction(event_type, initial_coords):
    nonlocal timer, interaction_point
    timer = 0.0
    if event_type == "zooming":
        interaction_point = initial_coords

def update_timer(elapsed_time):
    nonlocal timer
    timer += elapsed_time

def end_interaction(speed):
    nonlocal timer, last_interaction_duration
    last_interaction_duration = timer
    timer = 0.0
    # Prediction logic for consecutive viewpoints is not specified in the sources.
    return {
        "duration": last_interaction_duration,
        "speed": speed,
        "interaction_point": interaction_point
    }
```

## Operating characteristics
* Time complexity: Not given in the sources. [G]
* Memory complexity: Not given in the sources. [G]
* Strengths: Provides immediate engagement metrics for rotation, panning, and zooming to guide visualization enhancement [S1, unofficial].
* Limitations: Does not output semantic navigation coordinates for rotation and panning by default [S2, unofficial].
* When to use: When adapting visualization style or focus based on user engagement duration and speed [S1, unofficial].
* When not to use: Not given in the sources. [G]

## Background
The module is part of a focus+context framework for volume rendering [S1, unofficial]. It was developed to enhance visualization interpretation by guiding enhancement based on interaction patterns such as zooming into regions of interest [S1, unofficial]. It works alongside an Animation module that adjusts voxel styles using an engagement score [S2, unofficial].

## Sources
[S1] Dynamic Focus + Context for Volume Rendering, https://doi.org/10.2312/pe/vmv/vmv10/331-338, fetched 2026-10-26 (unofficial)
[S2] PDF Dynamic Focus+Contextfor Volume Rendering - GitHub Pages, https://sbruckner.github.io/assets/pdf/Sikachev-2010-DFC.pdf, fetched 2026-10-27 (unofficial)
