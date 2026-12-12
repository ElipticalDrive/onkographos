# Dynamic Range Synchronization

Also called: Dynamic Range Synchronization via Hypertools, VISU range broadcast, inter-tool dynamic range normalization

## Overview
Dynamic Range Synchronization is a method for ensuring consistent intensity normalization across multiple independent visualization instances displaying the same or related volume data [S1, unofficial]. It solves the problem where different visualization tools or separate displays render floating-point volume slices with inconsistent min/max thresholds, leading to visual discrepancies [S1, unofficial]. Unlike standard volume normalization which operates on a single dataset, this method coordinates multiple peers by querying their current bounds and broadcasting a unified global range [S1, unofficial].

## How it works
The method operates in a peer-to-peer or master/slave architecture using a hypertools framework (specifically the VISU toolkit) to synchronize state between visualization widgets [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A list of active visualization interpreters (`visu-list`), a reference to the current image widget (`$curr-img`), and the current intensity values of the volume data [S1, unofficial].
*   **Output:** All active visualization instances update their internal color mapping to use the computed global minimum (`$fmin`) and maximum (`$fmax`) [S1, unofficial].

**Data Structures:**
*   `$visu-list`: A Tcl list containing the names or identifiers of all active visualization interpreters [S1, unofficial].
*   `$min`, `$max`: Lists collecting the minimum and maximum values reported by each instance [S1, unofficial].
*   `$curr-img`: A variable holding the reference to the currently active image widget [S1, unofficial].

**Steps:**
1.  **Initialize:** Retrieve the list of all interpreters from the environment (e.g., `Cwinfo interpsl`) and initialize local variables for min, max, and the filtered visualization list [S1, unofficial].
2.  **Filter:** Iterate through all interpreters and identify those belonging to the visualization system (e.g., names matching `"visu*"`) and append them to `$visu-list` [S1, unofficial].
3.  **Query:** For each interpreter in `$visu-list`, send a command to query the current minimum and maximum intensity values of the active image (e.g., `{$curr-img getmin}` and `{$curr-img getmax}`) [S1, unofficial]. Collect these values into `$min` and `$max` lists [S1, unofficial].
4.  **Compute Global Bounds:** Initialize `$fmin` and `$fmax` with the first value from the collected lists [S1, unofficial]. Iterate through all collected min/max values to find the absolute global minimum and maximum across all instances [S1, unofficial].
    *   Formula:
        $$ f_{\min} = \min_{k \in \text{visu-list}} (\text{query\_min}_k) $$
        $$ f_{\max} = \max_{k \in \text{visu-list}} (\text{query\_max}_k) $$
5.  **Broadcast:** Send the computed global range to all instances in `$visu-list` using a range-setting command (e.g., `{$curr-img range} $fmin $fmax`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def synchronize_dynamic_range(all_interpreters, curr_img_ref):
    """
    Synchronizes the dynamic range across multiple visualization instances.
    Implements the VISU hypertools range broadcast protocol.
    """
    visu_list = []
    mins = []
    maxs = []

    # Step 2: Filter active visualization interpreters
    for k in all_interpreters:
        if k.name.startswith("visu"):
            visu_list.append(k)

    if not visu_list:
        return

    # Step 3: Query min/max from each active instance
    for k in visu_list:
        mins.append(k.send(f"{{{curr_img_ref} getmin}}"))
        maxs.append(k.send(f"{{{curr_img_ref} getmax}}"))

    # Step 4: Compute global bounds
    fmin = mins[0]
    fmax = maxs[0]

    for i in range(1, len(mins)):
        if mins[i] < fmin:
            fmin = mins[i]
        if maxs[i] > fmax:
            fmax = maxs[i]

    # Step 5: Broadcast new range to all instances
    for k in visu_list:
        k.send(f"{{{curr_img_ref} range}} {fmin} {fmax}")
```

**Parameters:**
*   `$curr-img`: Variable holding the reference to the currently active image widget [S1, unofficial].
*   `$f_{\min}$ / $f_{\max}$: Computed global minimum and maximum intensity values [S1, unofficial].
*   `$visu-list`: Tcl list containing the names of all active visualization interpreters [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The dynamic range must be recalculated and broadcast every time an image or volume slice is updated, as the range likely differs per slice and across systems [S1, unofficial].
*   Visualization tools may run on different systems and display images on the same screen, requiring precise synchronization to avoid visual confusion [S1, unofficial].

## Operating characteristics
*   **Complexity:** The time complexity is linear with respect to the number of active visualization instances $N$, as it requires querying $N$ instances and broadcasting to $N$ instances [S1, unofficial].
*   **Strengths:** It simplifies the tedious task of manually setting correct dynamic ranges for multiple viewers [S1, unofficial]. It ensures that floating-point images are normalized consistently across different tools and displays [S1, unofficial].
*   **Limitations:** It relies on a specific hypertools framework (VISU/Tk) and inter-process communication mechanisms (`send` commands) [S1, unofficial]. It is not a general-purpose mathematical normalization but a coordination protocol for visualization state [S1, unofficial].

## Background
The method was introduced in the context of the VISU visualization toolkit, which utilizes the Tk library to build "hypertools" [S1, unofficial]. Hypertools are defined as stand-alone applications that can coordinate with each other, such as showing pixel values at the same mouse location in different images [S1, unofficial]. The approach leverages the `send` command in Tcl/Tk to facilitate peer-to-peer or master/slave relationships between visualization tools [S1, unofficial].

## Sources
[S1] Hypertools in image and volume visualization, https://digital.library.unt.edu/ark:/67531/metadc672944/, fetched 2026-10-26 (unofficial)
