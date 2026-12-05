# Dynamic Range Synchronization

Also called: Dynamic Range Synchronization via Hypertools, VISU range broadcast, inter-tool dynamic range normalization

## Overview
Dynamic Range Synchronization ensures consistent normalization of floating-point images or volume slices across multiple independent visualization instances [S1, unofficial]. It solves the problem of disparate intensity thresholds in peer-to-peer or master/slave visualization setups, where different tools may display the same data with different scaling, making pixel-by-pixel comparison difficult [S1, unofficial]. Unlike [Volume Normalization](1823-volume-normalization.md) which typically normalizes a single dataset to a standard range, this method synchronizes the display parameters of multiple existing instances to a globally computed bound [S1, unofficial].

## How it works
**Inputs:** A Tcl list of active interpreters, a reference to the current image widget (`$curr-img`), and the ability to query min/max values and set dynamic ranges on these interpreters [S1, unofficial].
**Outputs:** Updated dynamic range settings (`$fmin`, `$fmax`) applied to all synchronized visualization instances [S1, unofficial].

**Data Structures:**
*   `$visu-list`: Tcl list containing the names of all active visualization interpreters [S1, unofficial].
*   `min`, `max`: Lists of scalar values representing the current dynamic range bounds reported by each instance [S1, unofficial].
*   `$fmin`, `$fmax`: Scalar values representing the computed global minimum and maximum intensity values [S1, unofficial].

**Steps:**
1.  **Initialization:** Retrieve the list of all active interpreters and initialize `$visu-list`, `min`, and `max` as empty lists [S1, unofficial].
2.  **Filtering:** Iterate through the active interpreters, identify those belonging to the visualization subsystem (e.g., names starting with "visu"), and append them to `$visu-list` [S1, unofficial].
3.  **Querying:** For each interpreter $k$ in `$visu-list`, send a command to query the current minimum and maximum intensity values of the associated image, appending these values to `min` and `max` respectively [S1, unofficial].
4.  **Global Computation:** Determine the absolute global minimum ($f_{min}$) and maximum ($f_{max}$) by iterating through the collected `min` and `max` lists [S1, unofficial]. Initialize $f_{min}$ and $f_{max}$ with the first element of the respective lists [S1, unofficial]. For each subsequent value $v$ in `min`, if $v < f_{min}$, set $f_{min} = v$ [S1, unofficial]. For each subsequent value $v$ in `max`, if $v > f_{max}$, set $f_{max} = v$ [S1, unofficial].
5.  **Broadcasting:** Iterate through `$visu-list` and send the new global range to each instance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def synchronize_dynamic_range(visu_list, curr_img):
    """
    Synchronizes the dynamic range of multiple visualization instances.
    Args:
        visu_list (list): List of visualization interpreter identifiers.
        curr_img (str): Reference to the current image widget variable name.
    Returns:
        None: Updates the range on all instances in visu_list.
    """
    local_mins = []
    local_maxs = []
    # Step 3: Query min/max from each active instance
    for k in visu_list:
        local_mins.append(send(k, f"{{{curr_img} getmin}}"))
        local_maxs.append(send(k, f"{{{curr_img} getmax}}"))
    if not local_mins:
        return
    # Step 4: Compute global bounds
    fmin = local_mins[0]
    fmax = local_maxs[0]
    for v in local_mins:
        if v < fmin:
            fmin = v
    for v in local_maxs:
        if v > fmax:
            fmax = v
    # Step 5: Broadcast new range to all instances
    for k in visu_list:
        send(k, f"{{{curr_img} range}} {fmin} {fmax}")

def send(interpreter, command_str):
    """
    Simulates sending a command to a visualization interpreter.
    [G] Inter-process communication call (e.g., Tcl 'send', Tk callbacks).
    """
    # In the original VISU/Tcl implementation, this executes the command
    # on the target interpreter and returns the result for queries.
    pass
```

**Parameters:**
*   `curr-img`: Variable holding the reference to the currently active image widget or data object [S1, unofficial].
*   `$fmin`, `$fmax`: Computed global minimum and maximum intensity values [S1, unofficial].
*   `$visu-list`: Tcl list containing the names of all active visualization interpreters [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Recalculation Frequency:** The dynamic range must be recalculated and broadcast every time an image or volume slice is updated, as the range likely differs per slice and across systems [S1, unofficial].
*   **System Heterogeneity:** Visualization tools may run on different systems and display images on the same screen, necessitating explicit synchronization rather than relying on local defaults [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Strengths:** Ensures visual consistency across multiple viewers; simplifies comparison of floating-point data; leverages existing hypertools infrastructure (e.g., VISU) [S1, unofficial].
*   **Limitations:** Requires a communication mechanism between visualization instances (e.g., Tcl `send` command); assumes all instances support the `getmin`, `getmax`, and `range` commands [S1, unofficial].
*   **When to use:** When comparing multiple views of the same or similar volume data; when using hypertools-based visualization frameworks [S1, unofficial].

## Background
The method was introduced in the context of the VISU visualization toolkit, which utilizes the Tk library to build "hypertools" – stand-alone applications that can interact with each other [S1, unofficial]. The concept is attributed to John Ousterhout's definition of hypertools [S1, unofficial]. The specific implementation described uses Tcl scripting to manage inter-widget communication [S1, unofficial].

## Sources
[S1] Hypertools in image and volume visualization, https://digital.library.unt.edu/ark:/67531/metadc672944/, fetched 2026-10-26 (unofficial)
