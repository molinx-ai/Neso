---
name: triangulation
description: Optionally locate a visible surface point in robot base coordinates by matching the same physical detail in calibrated main and wrist RGB views.
---

Before acting, identify the object specified by the task and verify its stated attributes and relations. Keep that instance consistent across views; a similar object or a circular pattern is not evidence of task identity. Tool overlays mark selected pixels and search regions, not the task's target. Use triangulation when a 3D surface point would help the next action. Reuse verified points while the measured surface remains stationary.

**Keep image coordinates and base coordinates separate**

Give `main_uv` and `wrist_uv` as integer pixel coordinates in their respective original RGB images, with the origin at the top left, u increasing right and v down. Use the full images for all coordinates and corrections; enlarged details help verify the selected surface.

Output `point_base_m` is an **absolute** `[x,y,z]` in metres, in the same base frame as measured `eef_position` and `move_to`; `move_by` takes a displacement in that frame. Follow the environment's axis definition. No additional camera transform is needed.

For RoboDojo, `point_base_m` instead uses the shared **scene frame**, exactly as `eef_position` and `move_to`. Use init's tabletop height; do not subtract an arm-base position. `main_uv` refers to `head`. Specify `wrist_camera="left_wrist"` or `"right_wrist"` in both guide and match; `wrist_uv` refers to that camera. Each wrist requires its own guide.

**1. Guide from main**

Choose a visible material detail relevant to the next action: a texture mark, stripe ending, notch or edge junction. Check neighboring features to distinguish lookalikes. Avoid background, highlights and view-dependent silhouette extremes. Two independently guessed object centers are not a correspondence.

Call `triangulate_point` with `mode="guide"`, current `observation_id` and `main_uv`; omit `wrist_uv`. Inspect the main ring center and enlarged detail; both red rings mark the same pixel. If it misses, reselect the intended visible detail. The guide returns a wrist search band, not XYZ.

**2. Match in wrist**

Find the same object, surface and detail **between the yellow dashed boundaries**. Use local texture and neighboring features; near/far and left/right can change across views. The band narrows the search but does not establish identity. If the detail is hidden or unrecognizable, skip the match; do not substitute another object or slide an unrelated point into the band.

Read `wrist_uv` for that detail on the full wrist image, using the pixel rulers. Call `mode="match"` with the same `observation_id` and unchanged `main_uv`, adding `wrist_uv`. Acting or calling `get_observation` between stages clears the guide. Changing main requires a new guide; a successful match consumes it.

Inspect the returned full images and the labeled detail comparison: main left, wrist right. Accept XYZ only when `valid=true` and both ring centers mark the same intended physical detail. Geometric validity alone proves neither correspondence nor metric accuracy. If visual correspondence fails or XYZ contradicts established scene evidence, discard **all three coordinates** and derived targets. Do not retain X/Y, replace Z, or move toward a rejected estimate to test it. A tool-rejected match returns no XYZ.

**3. Turn the surface point into an action**

Compare the point with measured `eef_position`. For a grasp, choose how the fingers will close and where the TCP should be. A measured rim or texture point need not be that TCP target; account for the offset using visible geometry. Choose approach clearance and refine with the returned images and pose. Motion shortfall alone does not measure surface height.

For placement, choose where the held object's base should land within the usable supporting region, usually near its center. Account for the held object's offset from the EEF. A matchable edge or texture point anchors that region but is not automatically its center. Use a directly matchable target point when available; otherwise keep the inferred placement target separate from the measured anchor. Choose clearance for both gripper and object.

**Revise selections and verify results**

If a ring misses the intended detail, correct the pixel on the full image and inspect the new preview. Keep a correct main point and follow the tool's retry guidance; `allowed_slice_px` helps reread an out-of-band wrist selection. A new measurement after a valid match requires a new guide.

If correspondence remains unclear, leave the measurement unused. When measurement is still needed, choose another identifiable detail or obtain a clearer view with clearance. For `insufficient_parallax`, change the viewing position to improve the baseline. After moving, restart with the current observation. If RGB already supports a clear action, act directly.

Verify physical effects using the images already returned: after closing and lifting, check whether the object moved with the gripper. After releasing and withdrawing, check where it settled. Reaching a coordinate or obtaining a 3D point alone does not establish a grasp or placement. Stop when the environment reports task success.
