"""Expose one triangulation helper alongside the episode's native robot tools."""
import base64
from dataclasses import dataclass
from io import BytesIO
import json
import math

import jsonschema
from mcp import types
import numpy as np
from numpy.linalg import LinAlgError
from PIL import Image, ImageDraw

from .geometry import CAMERAS, Rejected, camera_ray, triangulate

PIXEL_UV = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2}
TOOL = types.Tool(name="triangulate_point",
    description=("Two required stages on one current RGB pair, integer [u,v] pixels in each original image "
                 "(top-left origin, u right/v down; 0 <= u < width, 0 <= v < height). First call "
                 "mode='guide' with main_uv only. Inspect the returned wrist band. Then call mode='match' with "
                 "the same observation_id and main_uv plus wrist_uv on that band. Match one uniquely visible "
                 "material detail or skip. Out-of-band coordinates are rejected without triangulation."),
    input_schema={"type": "object", "additionalProperties": False,
                  "properties": {"observation_id": {"type": "string", "minLength": 1},
                                 "mode": {"type": "string", "enum": ["guide", "match"]},
                                 "main_uv": {**PIXEL_UV, "description": "Integer [u,v] in the original main image, within its width and height."},
                                 "wrist_uv": {**PIXEL_UV, "description": "Integer [u,v] in the original wrist image, within its width and height; match stage only."}},
                  "required": ["mode", "observation_id", "main_uv"],
                  "if": {"properties": {"mode": {"const": "guide"}}},
                  "then": {"not": {"required": ["wrist_uv"]}}, "else": {"required": ["wrist_uv"]}})
BAND_HALF_WIDTH_PX = 3
OBSERVATIONS = {"get_observation", "move_by", "move_to", "set_gripper"}


def text_block(text):
    return types.TextContent(type="text", text=text)


def measurement_json(value):
    """Write floats with four decimal places while preserving JSON number types."""
    if isinstance(value, dict):
        return "{" + ", ".join(json.dumps(k) + ": " + measurement_json(v) for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(measurement_json(v) for v in value) + "]"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite triangulation result")
        number = f"{value:.4f}"
        return "0.0000" if number == "-0.0000" else number
    return json.dumps(value, allow_nan=False)


def measurement(payload, images=()):
    """Publish actionable fields; keep solver diagnostics out of the model reply."""
    if payload.get("status") == "guide":
        visible = {key: payload[key] for key in ("status", "observation_id")}
    elif payload["valid"]:
        visible = {"valid": True, "point_base_m": payload["point_base_m"]}
    else:
        visible = {"valid": False, "reason": payload["reason"]}
        if "allowed_slice_px" in payload:
            visible["allowed_slice_px"] = payload["allowed_slice_px"]
        if "next_step" in payload:
            visible["next_step"] = payload["next_step"]
        elif "message" in payload:
            visible["message"] = payload["message"]
    return types.CallToolResult(is_error=payload.get("valid") is False,
                                content=[text_block(measurement_json(visible)), *images])


def png_block(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return types.ImageContent(type="image", mime_type="image/png",
                              data=base64.b64encode(buffer.getvalue()).decode("ascii"))


def checked_uv(name, uv, camera):
    """Accept only original-image pixels; never rescale, round or clamp input."""
    width, height = camera["width"], camera["height"]
    if any(type(size) is not int or size < 1 for size in (width, height)):
        raise ValueError("Camera width and height must be positive integers")
    if (len(uv) != 2 or any(type(value) is not int for value in uv)
            or not (0 <= uv[0] < width and 0 <= uv[1] < height)):
        raise Rejected("invalid_pixel", f"{name}: use integer [u,v] pixels in the original {width}x{height} image")
    return list(uv)


def draw_pixel_guides(image, uv, show_grid):
    """Align guides with the native pixels and keep the selected detail visible."""
    width, height = image.size
    if uv is not None:
        u, v = uv
        protected = (max(0, u - 6), max(0, v - 6), min(width, u + 7), min(height, v + 7))
        detail = image.crop(protected)
    draw = ImageDraw.Draw(image)
    xs = range(max(1, math.ceil(width / 8)), width, max(1, math.ceil(width / 8)))
    ys = range(max(1, math.ceil(height / 8)), height, max(1, math.ceil(height / 8)))
    if show_grid:
        grid = ImageDraw.Draw(image, "RGBA")
        color = (60, 210, 255, 110)
        for x in xs:
            grid.line((x, 0, x, height - 1), fill=color)
        for y in ys:
            grid.line((0, y, width - 1, y), fill=color)
    label = dict(fill="white", stroke_width=1, stroke_fill="black")
    draw.text((1, 1), "0", **label)
    for x in xs:
        draw.line((x, 0, x, 3), fill="white")
        draw.text((x, 4), str(x), anchor="mt", **label)
    for y in ys:
        draw.line((0, y, 3, y), fill="white")
        draw.text((4, y), str(y), anchor="lm", **label)
    if uv is not None:
        image.paste(detail, protected)


@dataclass
class PendingGuide:
    observation_id: str
    main_uv: tuple
    line: tuple
    match_attempts: int = 0


@dataclass
class ViewAttempts:
    # The upstream worker encodes native RGB deterministically. Never use an ID as proof of a new view.
    pair: tuple | None = None
    pending: PendingGuide | None = None
    attempts: int = 0
    consecutive_rejections: int = 0

    def bind(self, cameras, images):
        pair = (cameras, *(images.get(name, {}).get("data") for name in CAMERAS))
        if self.pair != pair:
            self.pair = pair
            self.attempts = self.consecutive_rejections = 0

    def allows_pixel_retry(self, estimate):
        return (not estimate["valid"] and estimate["reason"] in {"inconsistent_reprojection", "behind_camera"}
                and self.consecutive_rejections == 0)

    def feedback(self, estimate, allow_pixel_retry):
        self.attempts += 1
        self.consecutive_rejections = 0 if estimate["valid"] else self.consecutive_rejections + 1
        if estimate["valid"]:
            return {}
        elif estimate["reason"] == "insufficient_parallax":
            tip = "Do not retry these views. If needed and safe, shift viewpoint and start a new guide."
        elif allow_pixel_retry:
            tip = "Correct wrist_uv once only if the same material detail is identifiable; otherwise skip."
        elif estimate["reason"] == "nonfinite_solution":
            tip = "Skip this measurement."
        else:
            tip = "Stop matching this feature on these views."
        return {"next_step": tip}


def wrist_line(cameras, main_uv):
    """Project the epipolar plane through both camera centers into wrist pixels."""
    _, main_pose, ray = camera_ray("main", cameras["main"], main_uv)
    K, wrist_pose, _ = camera_ray("wrist", cameras["wrist"], [0, 0])
    baseline = main_pose[:3, 3] - wrist_pose[:3, 3]
    length = np.linalg.norm(baseline)
    if length <= 1e-10:
        raise Rejected("guide_degenerate", "The camera centers coincide; change the viewing position.")
    normal = wrist_pose[:3, :3].T @ np.cross(baseline / length, ray)
    line = np.linalg.solve(K.T, normal)
    scale = np.hypot(*line[:2])
    if scale <= 1e-12 or not np.isfinite(line).all():
        raise Rejected("guide_degenerate", "There is no usable wrist epipolar line for this main ray.")
    a, b, c = line / scale
    w, h = cameras["wrist"]["width"], cameras["wrist"]["height"]
    corners = [a*x + b*y + c for x in (0, w-1) for y in (0, h-1)]
    if min(corners) > BAND_HALF_WIDTH_PX or max(corners) < -BAND_HALF_WIDTH_PX:
        raise Rejected("guide_outside_wrist", "The band misses the wrist image. Recheck the feature or change view.")
    return a, b, c


def band_interval(line, fixed_pixel, camera):
    """Inclusive original-image pixel range inside the wrist search band."""
    a, b, c = line
    if abs(a) >= abs(b):
        fixed, axis, size, scale, other = "v", "u", camera["width"], a, b
    else:
        fixed, axis, size, scale, other = "u", "v", camera["height"], b, a
    center = -(other * fixed_pixel + c) / scale
    radius = (BAND_HALF_WIDTH_PX + 1e-9) / abs(scale)
    lo_px = max(0, math.ceil(center - radius))
    hi_px = min(size-1, math.floor(center + radius))
    return {fixed+"_px": fixed_pixel, axis+"_px_range": [lo_px, hi_px] if lo_px <= hi_px else None}


def draw_band(image, line):
    """Dashed boundaries leave the candidate pixels in the middle visible."""
    a, b, c = line
    y, x = np.ogrid[:image.height, :image.width]
    edge = np.abs(np.abs(a*x + b*y + c) - BAND_HALF_WIDTH_PX) <= 0.65
    dash = ((-b*x + a*y) % 8) < 5
    image.paste((255, 218, 58), (0, 0, image.width, image.height),
                Image.fromarray((edge & dash).astype("uint8") * 255))


def draw_ring(image, u, v):
    draw = ImageDraw.Draw(image)
    for radius, color in ((6, 'black'), (5, '#ff3050')):
        draw.ellipse((u-radius, v-radius, u+radius, v+radius), outline=color)


def marked_detail(frame, uv):
    """Enlarge original RGB, shifting the crop at edges without shifting the selected pixel."""
    u, v = uv
    size = min(64, frame.width, frame.height)
    left = min(max(u-size//2, 0), frame.width-size)
    top = min(max(v-size//2, 0), frame.height-size)
    detail = frame.crop((left, top, left+size, top+size)).resize((256, 256), Image.Resampling.NEAREST)
    # Draw after scaling so the ring leaves the selected material visible.
    draw_ring(detail, int((u-left+.5)*detail.width/size), int((v-top+.5)*detail.height/size))
    return detail


def marked_images(capture, pixels, show_grid, line=None, guide=False):
    blocks = []
    details = {}
    for name in CAMERAS:
        packet = capture["images"][name]
        camera = capture["cameras"][name]
        with Image.open(BytesIO(base64.b64decode(packet["data"], validate=True))) as original:
            if original.format != "PNG" or original.size != (camera["width"], camera["height"]):
                raise ValueError(f"{name}: RGB size or format differs from the calibrated view")
            marked = original.convert("RGB")
        uv = pixels.get(name)
        if uv is not None:
            # Detail views contain original RGB, without the ruler/grid/search-band overlays.
            details[name] = marked_detail(marked, uv)
        draw_pixel_guides(marked, uv, show_grid)
        label = f"{name} ({marked.width}x{marked.height}; original-pixel rulers)"
        if name == "wrist" and line is not None:
            # Preserve the local texture around a submitted ring, including on retries.
            if uv is not None:
                u, v = uv
                keep = (max(0, u-6), max(0, v-6), min(marked.width, u+7), min(marked.height, v+7))
                detail = marked.crop(keep)
            draw_band(marked, line)
            if uv is not None:
                marked.paste(detail, keep)
            label += f"; yellow search band ±{BAND_HALF_WIDTH_PX} px"
        if uv is not None:
            u, v = uv
            draw_ring(marked, u, v)
            label += "; selected point at ring center"
        if show_grid:
            label += "; pixel grid"
        blocks.extend([text_block(label), png_block(marked)])
    if guide:
        blocks.extend([text_block("Main detail enlarged. The red ring marks the same selected pixel as in the full image. "
                                  "Use original full-image pixel coordinates for all selections."),
                       png_block(details['main'])])
    else:
        comparison = Image.new('RGB', (512, 276), 'black')
        draw = ImageDraw.Draw(comparison)
        for index, name in enumerate(CAMERAS):
            x = index * 256
            comparison.paste(details[name], (x, 20))
            draw.text((x+8, 4), name, fill='white')
        blocks.extend([text_block("Selected details: main on the left, wrist on the right. "
                                  "Red rings mark the submitted pixels; verify the same physical detail. "
                                  "Use the full original images for coordinates, not this comparison."),
                       png_block(comparison)])
    return blocks


def prepare_guide(capture, args, history):
    oid = args["observation_id"]
    context = {"mode": "guide", "observation_id": oid}
    try:
        pixels = {"main": checked_uv("main", args["main_uv"], capture["cameras"]["main"])}
        context["pixels_uv"] = pixels
        line = wrist_line(capture["cameras"], pixels["main"])
    except Rejected as exc:
        return measurement({**context, **exc.result})
    except (KeyError, TypeError, ValueError, LinAlgError) as exc:
        return measurement(dict(context, valid=False, reason="invalid_calibration", message=str(exc)))
    try:
        blocks = marked_images(capture, pixels, False, line, guide=True)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return measurement(dict(context, valid=False, reason="images_unavailable", message=str(exc)))
    history.pending = PendingGuide(oid, tuple(pixels["main"]), line)
    context.update(status="guide")
    return measurement(context, blocks)


def measure(capture, args, history):
    if isinstance(args, dict) and args.get("mode") == "guide":
        # A replacement guide is active only after both views were successfully rendered.
        history.pending = None
    try:
        jsonschema.validate(args, TOOL.input_schema)
    except jsonschema.ValidationError as exc:
        return measurement(dict(valid=False, reason="invalid_arguments", message=exc.message))
    oid = args["observation_id"]
    if capture is None or oid != capture["observation_id"]:
        return measurement(dict(valid=False, reason="current_observation_required", observation_id=oid,
                                message="Use the current image pair and start with mode='guide'."))
    if args["mode"] == "guide":
        return prepare_guide(capture, args, history)
    context = {"mode": "match", "observation_id": oid}
    guide = history.pending
    if guide is None or guide.observation_id != oid or tuple(args["main_uv"]) != guide.main_uv:
        return measurement(dict(context, valid=False, reason="guide_required",
                                message="First inspect a successful guide for this exact main point and observation."))
    camera = capture["cameras"]["wrist"]
    try:
        pixels = {name: checked_uv(name, args[name + "_uv"], capture["cameras"][name]) for name in CAMERAS}
    except Rejected as exc:
        return measurement({**context, **exc.result})
    except (KeyError, TypeError, ValueError) as exc:
        return measurement(dict(context, valid=False, reason="invalid_calibration", message=str(exc)))
    context["pixels_uv"] = pixels
    u, v = pixels["wrist"]
    guide.match_attempts += 1
    a, b, c = guide.line
    distance = abs(a*u + b*v + c)
    context.update(band_distance_px=float(distance), band_half_width_px=BAND_HALF_WIDTH_PX)
    if distance > BAND_HALF_WIDTH_PX + 1e-9:
        retry = guide.match_attempts == 1
        if not retry:
            history.pending = None
        interval = band_interval(guide.line, pixels["wrist"][1 if abs(a) >= abs(b) else 0], camera)
        return measurement(dict(context, valid=False, reason="outside_search_band", allowed_slice_px=interval,
                                next_step=("Recheck the material mark at this row or column. Correct once if identifiable; "
                                           "otherwise skip." if retry else "Two misses. Stop matching this feature.")))
    try:
        estimate = triangulate(capture["cameras"], pixels["main"], pixels["wrist"])
    except Rejected as exc:
        estimate = exc.result
        if estimate["reason"] in {"invalid_pixel", "invalid_calibration"}:
            return measurement({**context, **estimate})
    except (KeyError, TypeError, ValueError, LinAlgError) as exc:
        return measurement(dict(context, valid=False, reason="invalid_calibration", message=str(exc)))
    allow_pixel_retry = guide.match_attempts == 1 and history.allows_pixel_retry(estimate)
    if not allow_pixel_retry:
        history.pending = None
    show_grid = allow_pixel_retry or estimate.get("reason") == "insufficient_parallax"
    line = guide.line
    try:
        images = marked_images(capture, pixels, show_grid, line)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return measurement(dict(context, valid=False, reason="images_unavailable",
                                message=f"Get a fresh RGB pair: {exc}"))
    return measurement({**context, **estimate, **history.feedback(estimate, allow_pixel_retry)}, images)
