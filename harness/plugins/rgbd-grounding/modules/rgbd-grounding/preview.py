"""Show a selected pixel in the full RGB image and a fixed-size enlarged detail."""
import base64
import io

from mcp import types
from PIL import Image, ImageDraw


def png_block(frame):
    output = io.BytesIO()
    frame.save(output, format='PNG')
    return types.ImageContent(type='image', mime_type='image/png',
                              data=base64.b64encode(output.getvalue()).decode('ascii'))


def draw_ring(image, x, y):
    draw = ImageDraw.Draw(image)
    for radius, color in ((6, 'black'), (5, '#ff3050')):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color)


def marked_previews(rgb_bytes, u, v):
    with Image.open(io.BytesIO(rgb_bytes)) as frame:
        full = frame.convert('RGB')
    size = min(64, full.width, full.height)
    left = min(max(u - size // 2, 0), full.width - size)
    top = min(max(v - size // 2, 0), full.height - size)
    detail = full.crop((left, top, left + size, top + size)).resize(
        (256, 256), Image.Resampling.NEAREST)
    # Mark each image after resizing so both rings leave the selected surface visible.
    draw_ring(full, u, v)
    draw_ring(detail, int((u - left + .5) * detail.width / size),
              int((v - top + .5) * detail.height / size))
    return [png_block(full), types.TextContent(type='text', text=(
        'Enlarged detail of the same RGB frame. The ring marks the selected pixel. '
        'To revise the point, use coordinates from the full image.')), png_block(detail)]
