# 3D Cell Picking with Trackball Camera

Also called: VTK Trackball 3D Picking

## Overview
An interaction method extending VTK's trackball camera to allow 3D coordinate picking via left mouse button click [S1, unofficial]. It maps 2D screen events to 3D world coordinates by querying a `vtkCellPicker` against the default renderer, distinct from [Image Plane Selection](7252-image-plane-selection.md) which operates strictly in 2D [G].

## How it works
**Inputs and outputs:**
- Input: 2D screen coordinates $(x, y)$ from a left mouse button down event [S1, unofficial].
- Output: 3D world coordinates $(X, Y, Z)$ and a formatted string representation [S1, unofficial].

**Data structures:**
- `m_pnClickedPos`: Array of two integers representing screen pixel coordinates [S1, unofficial].
- `picker`: Instance of `vtkCellPicker` [S1, unofficial].
- `pos`: Pointer to double array of size 3 containing world coordinates [S1, unofficial].

**Steps:**
1. On `OnLeftButtonDown`, capture the 2D screen coordinates using the interactor's event position: `GetInteractor()->GetEventPosition(m_pnClickedPos);` [S1, unofficial].
2. Instantiate `vtkCellPicker` and execute the pick at $z=0$ against the default renderer: `picker->Pick(m_pnClickedPos[0], m_pnClickedPos[1], 0, this->GetDefaultRenderer());` [S1, unofficial].
3. Retrieve the 3D world coordinates from the picker: `double* pos = picker->GetPickPosition();` [S1, unofficial].
4. Format the coordinates to 2 decimal places and display in the window title: `str.Format(L"%.2lf,%.2lf,%.2lf", pos[0], pos[1], pos[2]); g_pMainDlg->SetWindowText(str);` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def on_left_button_down(interactor, main_dlg):
    # Step 1: Capture 2D screen coordinates
    clicked_pos = interactor.get_event_position()
    x, y = clicked_pos[0], clicked_pos[1]

    # Step 2: Instantiate picker and execute pick at z=0 against default renderer
    picker = CellPicker()
    picker.pick(x, y, 0, interactor.get_default_renderer())

    # Step 3: Retrieve 3D world coordinates
    pos = picker.get_pick_position()

    # Step 4: Format to 2 decimal places and display
    formatted_str = "%.2lf,%.2lf,%.2lf" % (pos[0], pos[1], pos[2])
    main_dlg.set_window_text(formatted_str)
```

**Parameters:**
- $z$ coordinate for pick: $0$ [S1, unofficial].
- Decimal precision: $2$ [S1, unofficial].

**Edge cases and pitfalls:**
- The pick is performed at a fixed $z=0$, which may not correspond to the actual depth of the clicked object in perspective views [S1, unofficial].
- Error handling for failed picks (no intersection) is not specified in the source [S1, unofficial].

## Subtopics

### 3D Spatial Picking via VTK CellPicker
A variant that uses `vtkCellPicker` specifically for 3D spatial picking within VTK [S1, unofficial]. It leverages VTK's built-in cell picking mechanism rather than manual ray casting [G]. Choose it when working within the VTK framework and needing to pick against existing VTK actors or volumes [G]. Link: [VTK CellPicker](https://www.vtk.org/doc/nightly/html/classvtkCellPicker.html).

## Operating characteristics
- **Time complexity:** Not given in the sources. [S1, unofficial]
- **Memory complexity:** Not given in the sources. [S1, unofficial]
- **Measured performance:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to use:** Not given in the sources. [S1, unofficial]
- **When not:** Not given in the sources. [S1, unofficial]

## Background
The method is implemented in the IGS application context [S1, unofficial]. It is used to extract 3D coordinates from mouse clicks for further processing [S1, unofficial].

## Sources
[S1] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
