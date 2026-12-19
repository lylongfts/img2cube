# img2cube

Match a Blender camera to one photo. Mark real edges and known dimensions **in the image**, reconstruct linked surfaces, and place 3D objects on them. No existing 3D model is needed to set scale.

Free, GPL-3.0-or-later. Made by [Long Live The Cube](https://www.youtube.com/@longlivethecube) · [Support on Ko-fi](https://ko-fi.com/longlivethecube).

## Install 1.2.4

Use the platform ZIP, not the source archive. Choose Windows x64, Linux x64, macOS arm64 or macOS x64 (macOS 13+). Blender 4.2 or newer is required. Disable any other copy first. In **Edit → Preferences → Get Extensions**, use the drop-down menu → **Install from Disk** and select the ZIP without unpacking it. Open the sidebar with **N** in Image Editor or 3D Viewport and select **img2cube**.

[GitHub releases](https://github.com/lylongfts/img2cube/releases) · [Blender Extensions](https://extensions.blender.org/add-ons/img2cube/) (separate approval schedule).

Back up older projects first. In 1.0 files select the same image at its original resolution and solve again. Unbound old Empties are not relocated. When editing a 1.1 drawing, check legacy endpoint and T connections. A crossing within two strokes is not proof that they meet in 3D.

## Match a room or facade

### 1. Start from the photo

Choose a reference in the img2cube image selector or **Open photo**. This creates the scene camera, matches render dimensions and sets square pixels. Switching to another reference clears bindings and measurements after confirmation; generated objects remain. **Image**, **Camera** and **Dual** use the same data. Orbit freely to check the scene. Drawing requires the Image Editor or the matched camera view.

**Select** automatically finds and shows straight edges on the photo. Click a highlighted edge to add it on the active X/Y/Z axis. Clicking a marked line selects it instead of adding it again. Shift-click adds to the selection. **Draw** places two endpoints manually, with assisted snapping by default. Detection runs locally; it finds image features, not depth or world axes. In **Advanced**, use **Analyze again** after changing pixels, or **Keep edges** to show detections outside Select. Neither is required for picking.

### 2. Draw and match

Choose **X**, then click the two ends of one straight physical edge. Draw at least two long, separated strokes parallel in reality on each of two orthogonal axes. Use **Z** for verticals. More independent lines per direction help distinguish mistakes. Avoid reflections, lens distortion and furniture rotated away from the room axes. Each stroke takes two clicks; no polyline is started.

- Finish with **Done** or **Enter**. Draw and Select share a batch while adding edges. **Auto Solve** runs when you finish, provided at least two axes have two calibration lines each. Esc or right-click also ends the batch, discarding an unfinished stroke. Turn off Auto Solve in Advanced to solve manually.
- Two finite vanishing directions normally assume a centred photo. A third family of parallel image lines can also locate the horizon on a shifted photo. For Z use two separated, upright architectural edges, not tapered furniture legs. **Lock centre** keeps the centre assumption. If convergence is insufficient, enter a known lens (equivalent for a **36 mm wide sensor**) in Advanced.
- **Select** a stroke to change its axis or length, or drag an endpoint. Snap to a drawn endpoint to share a vertex. A vertex snapped onto the body of another stroke follows that support when edited. Use Shift for an independent mark. Select several edges to expose plane and constraint actions.
- **Excluded** (orange) means a guide disagrees with its own axis and leaving it out improves the match. It stays editable and connected to geometry; the next match tests it again. Two guides on an axis are never enough to discard one automatically. With three, independent evidence is needed. In **Advanced**, turn off **Auto exclude outliers** to review instead.
- **Review** highlights conflicts even when calibration failed. A group warning means the evidence does not distinguish a single culprit. Add another guide rather than guessing. **Isolate** shows related edges. **Hide** affects visibility only. **Disable** excludes from camera, dimensions and depth without deleting. Enable again from selection or Advanced → All lines.
- **Preview fix** compares corrected directions and axis suggestions against the drawing without moving it. Select a specific flagged stroke first, or Review the group. **Apply fix** changes only the previewed lines; **Discard** leaves the drawing untouched. Select corrected strokes and **Restore original** to undo the adjustments. When there is no reliable solution, the last valid camera remains in place; resolve the conflict before placing objects.
- **Advanced** also offers manual Solve, centre and lens controls, locks and line roles. Calibration lines vote for the camera. Construction lines participate in geometry and dimensions only. Lock the camera to add construction edges without changing the lens or orientation.

Shortcuts while an img2cube line tool owns the photo: **D** draw, **X/Y/Z** set the direction for new strokes (relabel explicitly selected marks), **Shift-click** toggle selection, **B** drag a selection box, **F** Same Plane, **L** active length, **H** hide, **Delete** remove, **Ctrl+Z** undo. **Tab** cycles candidates, **Alt** magnifies, **Shift** bypasses magnets while drawing. **Esc** or right-click ends the tool.

### 3. Constrain and measure

In **Geometry → Junction**, hover a corner, a T, a crossing or a meeting of extended lines. Check the highlighted pair (Tab cycles) and click only if those edges meet in space. The junction connects their depths, without creating an Empty. Neither a solved camera nor a measurement is required. Coincidence on the photo alone does not link independently marked strokes.

After matching, use **Set Origin** on a physical junction, ideally on the floor. This also confirms the junction. **Move Origin** changes the reference, not the earlier connection. Relative depth is not metric scale. Enter a length in scene units on a connected stroke, use a constrained separation, measure a supported photo plane or mark a furniture reference. Zero clears a reference. **Master** fixes one length within its group. **Check only** reports an independent discrepancy without fitting to it. Lock scale to keep the origin's optical depth. Separate groups need their own measurements or a real geometric relationship.

**Geometry → Parallel:** click two lines or two plane interiors. For two marked lines the second is the reference direction. A new photo edge follows a marked one; for two new edges, choose X/Y/Z before the first click. This constrains direction in 3D, not angle in the photo. For two preselected lines, use **More constraints** to link or unlink them.

**More constraints** relates the selected lines to the active (last selected) line. Confirm perpendicular axes, equal physical lengths, a shared horizontal elevation, or two level endpoints. **Join endpoints** moves the other selected endpoint to the active one. Use **Collinear** across an occlusion or **Virtual intersection** when two real edges meet beyond their visible ends. **Distance** measures perpendicular separation between parallel edges; first connect them, give them a common plane, or measure both depths. Remove a relation without deleting its strokes.

### 4. Declare planes

Press **Same Plane** and click two different edges. No Shift or dialog is needed. Marked lines are reused. For unmarked photo edges choose the active axis for each pick. Esc after the first pick cancels without adding a line. If two or more lines are already selected, **Same Plane** groups them directly.

**Parallel planes:** in **Planes**, select one existing plane and choose **Parallel to** the other. Either can supply a missing standard orientation. The two planes keep separate heights and measurements. For example, a floor and a tabletop may both be XY without sharing an edge. Click **×** beside the link to remove it. **Offset copy** instead creates a new plane at a specified separation.

Select any row in **Planes** to highlight its guides. A yellow mark means the plane is pending, not a camera error. The translucent **2D** outline only spans visible, noncollinear guides. It is not a mesh or depth estimate. Once depth is resolved the plane shows a perspective grid. To place it in 3D, connect it to the origin through real junctions or set a known length in its group and scale the origin.

Two different directions determine XY, XZ or YZ. Parallel lines are grouped without guessing depth: add a line in another direction or choose the orientation in **Planes**. One edge can belong to two planes. Use **Add to** and **Unlink** to change membership. Removing a plane keeps its strokes. The group is named automatically; double-click its name to rename it. For a rotated or inclined plane select the lines and use **Advanced → Plane options**. Connect the plane to the origin or give it a usable metric reference.

- **Standard:** XY floor or ceiling, XZ/YZ wall. The display patch bounds the selected edges; one edge alone uses a square unless given a reach.
- **Rotated:** choose a base edge and a previously declared horizontal floor. The wall rises vertically from the floor-projected edge. Its local horizontal direction does not vote for a room axis.
- **Inclined:** choose a resolved, nonvertical hinge and a signed tilt about its drawn A → B direction. Alternatively use three resolved noncollinear 3D snaps, not three free clicks. No unconstrained plane orientation is guessed.
- **More plane tools:** four convex corners in perimeter order, confirmation of a detected outline, sized patches, perpendicular returns and parallel offsets. A photo quad needs an origin or snap anchor. Use known AB, AD or a measured span on scale-source planes. Independent checks do not set scale.

### 5. Create and verify

Under **Create**, use **Create 3D Points** or snap to a plane to generate bound Empties. Horizon and behind-camera intersections are rejected. Removing a support leaves its detached Empty in place. **Furniture reference** takes width, depth, height and base elevation. Click the common bottom corner **O**, then the three neighbouring **W**, **D**, **H** corners, not a perimeter loop. The item may have its own horizontal rotation.

With metric scale, select an editable object in Object Mode, choose contact, normal alignment, rotation and lift, and click the intended contact location. Placement preserves model size. **Generate mesh** creates an independent editable face, wire grid, photo projection, Cycles shadow catcher or holdout occluder. Recreate snapshots after changing calibration; existing mesh edits are not overwritten.

Check the match from the side and above, and compare an unused length. A small image residual does not guarantee accurate depth, especially near the horizon.

## Build and test

Blender supplies NumPy. Each ZIP contains a single unmodified OpenCV Headless wheel. The extension makes no network requests and does not run pip. The maintainer-only download script needs Python 3.11+ and checks pinned SHA-256 hashes. See [third-party notices](THIRD_PARTY_LICENSES.txt) and [LICENSE](LICENSE).

```sh
python tools/fetch_wheels.py
mkdir -p dist
blender --factory-startup -c extension build --source-dir . --output-dir dist --split-platforms
for zip in dist/*.zip; do blender --factory-startup -c extension validate "$zip"; done
```

Install the local platform package in an isolated Blender user profile. With that package enabled in `user_default`, run:

```sh
blender -b --factory-startup -Y --addons bl_ext.user_default.img2cube --python-exit-code 1 -P tests/test_blender.py
```

The tests use independently projected geometry and synthetic image features. Real-world accuracy depends on lens distortion, input measurements, visible edges and whether the chosen constraints actually hold.
