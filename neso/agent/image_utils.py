"""Image decoding, preprocessing caches and inference token layout.

Pillow and torch are loaded lazily. Historical prefixes retain only image
hashes and grids; training pixel snapshots are not part of this package.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.metadata
import io
import json
import logging
import sys
import threading
from collections import OrderedDict
from enum import Enum
from typing import NamedTuple

from .errors import ProtocolError


logger = logging.getLogger(__name__)


DEFAULT_IMAGE_CACHE_BYTES = 256 * 1024 * 1024


class _CachedImage(NamedTuple):
    pixels: bytes
    info: dict
    width: int
    height: int
    encoded: str
    digest: str
    source_bytes: int


def _retained_bytes(value, seen=None):
    """Count cached Python storage, including image metadata and pixel bytes."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_retained_bytes(k, seen) + _retained_bytes(v, seen) for k, v in value.items())
    elif isinstance(value, (tuple, list, set, frozenset)):
        size += sum(_retained_bytes(item, seen) for item in value)
    elif hasattr(value, "__dict__"):
        size += _retained_bytes(vars(value), seen)
    return size


class ImageStore:
    """Canonical RGB/PNG images with a bounded in-memory cache.

    The LRU retains immutable RGB bytes and base64 PNGs, not caller-owned PIL
    images or the original data URLs. Its budget includes metadata and Python
    object storage, with conservative per-entry mapping overhead. Temporary
    decoding buffers and images returned to callers are outside this budget.
    Episodes still carry actual images/tensors and never depend on local paths.

    Set cache_max_bytes=0 to disable caching. The default is 256 MiB.
    A 256x256 image needs 192 KiB of RGB bytes plus its base64 PNG and metadata.
    """

    def __init__(
        self, *, max_bytes=20 * 1024 * 1024,
        max_pixels=16_000_000, cache_max_bytes=None,
    ):
        if cache_max_bytes is None:
            cache_max_bytes = DEFAULT_IMAGE_CACHE_BYTES
        if not isinstance(cache_max_bytes, int) or isinstance(cache_max_bytes, bool) or cache_max_bytes < 0:
            raise ValueError("cache_max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels
        self.cache_max_bytes = cache_max_bytes
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._hits = self._misses = self._evictions = 0
        self._lock = threading.Lock()

    def cache_info(self):
        """Return a consistent snapshot without exposing mutable cached data."""
        with self._lock:
            return {"entries": len(self._cache), "bytes": self._cache_bytes,
                    "max_bytes": self.cache_max_bytes, "hits": self._hits,
                    "misses": self._misses, "evictions": self._evictions}

    def resolve(self, part):
        from PIL import Image, ImageOps

        url = part["image"]
        header, sep, encoded = url.partition(",")
        if not sep or not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ProtocolError("Use inline data:image/...;base64 images (remote URLs/file paths are unsupported)")
        if len(encoded) > 4 * ((self.max_bytes + 2) // 3):
            raise ProtocolError("Image exceeds byte limit")
        # Include the entire original URL, including its MIME header, but keep
        # only the fixed-size digest. Malformed Unicode still reaches the same
        # base64 validation as before.
        key = hashlib.sha256(url.encode("utf-8", errors="surrogatepass")).digest() if self.cache_max_bytes else None
        # Serialize misses too: simultaneous requests for the same new image
        # perform one decode and PNG encode.
        with self._lock:
            if key in self._cache:
                entry, _ = self._cache[key]
                if entry.source_bytes > self.max_bytes:
                    raise ProtocolError("Invalid image: Image exceeds byte limit")
                if entry.width * entry.height > self.max_pixels:
                    raise ProtocolError("Invalid image: Image is oversized or animated")
                self._cache.move_to_end(key)
                self._hits += 1
                rgb = Image.frombytes("RGB", (entry.width, entry.height), entry.pixels)
                rgb.info = copy.deepcopy(entry.info)
                manifest = {"sha256": entry.digest, "width": entry.width,
                            "height": entry.height, "detail": part.get("detail", "auto")}
                return rgb, entry.encoded, manifest

            self._misses += 1
            try:
                raw = base64.b64decode(encoded, validate=True)
                if len(raw) > self.max_bytes:
                    raise ProtocolError("Image exceeds byte limit")
                with Image.open(io.BytesIO(raw)) as source:
                    if source.width * source.height > self.max_pixels or getattr(source, "is_animated", False):
                        raise ProtocolError("Image is oversized or animated")
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
            except (ValueError, OSError) as exc:
                raise ProtocolError("Invalid image: " + str(exc)) from exc
            buffer = io.BytesIO()
            rgb.save(buffer, format="PNG")
            canonical = buffer.getvalue()
            digest = hashlib.sha256(canonical).hexdigest()
            manifest = {"sha256": digest, "width": rgb.width,
                        "height": rgb.height, "detail": part.get("detail", "auto")}
            canonical_encoded = base64.b64encode(canonical).decode("ascii")
            if key is not None:
                entry = _CachedImage(rgb.tobytes(), copy.deepcopy(rgb.info), rgb.width, rgb.height,
                                     canonical_encoded, digest, len(raw))
                # Allow for the OrderedDict node/table and (entry, size) tuple.
                size = _retained_bytes((key, entry)) + 256
                if size <= self.cache_max_bytes:
                    while self._cache_bytes + size > self.cache_max_bytes:
                        _, (_, removed_size) = self._cache.popitem(last=False)
                        self._cache_bytes -= removed_size
                        self._evictions += 1
                    self._cache[key] = (entry, size)
                    self._cache_bytes += size
            return rgb, canonical_encoded, manifest


# Call under PromptProcessor.lock: this temporarily replaces only the current
# processor's image subprocessor. Unverified processors bypass the cache.
class _Unsupported(ValueError):
    pass


def _json_default(value):
    import torch

    if isinstance(value, Enum):
        return [type(value).__module__, type(value).__name__, value.value]
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    raise _Unsupported(f"unrecognized preprocessing setting: {type(value).__name__}")


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=_json_default).encode()).hexdigest()


def _versions():
    return {name: importlib.metadata.version(name) for name in
            ("transformers", "torch", "torchvision", "Pillow", "numpy")}


def _supported(processor, versions):
    image_processor = getattr(processor, "image_processor", None)
    return (versions["transformers"] == "5.12.1"
            and type(processor).__module__ == "transformers.models.qwen3_vl.processing_qwen3_vl"
            and type(processor).__name__ == "Qwen3VLProcessor"
            and type(image_processor).__module__ == "transformers.models.qwen2_vl.image_processing_qwen2_vl"
            and type(image_processor).__name__ == "Qwen2VLImageProcessor")


class ImagePreprocessCache:
    """One bounded LRU per Adapter, with exception-only full-path fallback.

    The budget counts retained tensor storage, not temporary per-request batches.
    Unknown processors use full preprocessing from the outset. An incremental
    error disables this cache until restart; no periodic full audits are run.
    """

    def __init__(self, processor, *, max_bytes=None):
        self.max_bytes = DEFAULT_IMAGE_CACHE_BYTES if max_bytes is None else max_bytes
        if self.max_bytes < 0:
            raise ValueError("image preprocessing cache requires bytes >= 0")
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0
        self.namespace = None
        self.processor = processor
        self.image_processor = getattr(processor, "image_processor", None)
        try:
            self.versions = _versions() if self.max_bytes and self.image_processor is not None else {}
            supported = bool(self.versions) and _supported(processor, self.versions)
        except importlib.metadata.PackageNotFoundError:
            self.versions, supported = {}, False
        self.enabled = bool(self.max_bytes and supported)
        if self.max_bytes and self.image_processor is not None and not supported:
            logger.info("Image preprocessing cache bypassed: unverified processor/version")

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def cache_info(self):
        return {"enabled": self.enabled, "entries": len(self.entries), "bytes": self.bytes,
                "max_bytes": self.max_bytes, "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions}

    def process(self, *, text, images, image_hashes):
        """Return the complete processor result using cached image blocks."""
        def full():
            return self.processor(text=[text], images=images, return_tensors="pt", padding=False)

        if not self.enabled:
            return full()
        try:
            if self.processor.image_processor is not self.image_processor:
                raise _Unsupported("image processor instance changed")
            proxy = _CachedImages(self, images, image_hashes)
            self.processor.image_processor = proxy
            try:
                result = full()
                if proxy.calls != 1:
                    raise _Unsupported("expected one image processor call")
                return result
            finally:
                self.processor.image_processor = self.image_processor
        except Exception as exc:
            self.enabled = False
            self.clear()
            # Third-party exception messages may contain request contents.
            logger.warning("Image preprocessing cache disabled after %s; using full processing until restart",
                           type(exc).__name__)
        # The original processor is restored before retrying. Full-path errors
        # propagate normally; subsequent requests also use this path directly.
        return full()


class _CachedImages:
    def __init__(self, cache, images, image_hashes):
        self.cache, self.images, self.image_hashes = cache, images, image_hashes
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.cache.image_processor, name)

    def __call__(self, images, **kwargs):
        import torch

        self.calls += 1
        cache = self.cache
        # Digests come from ImageStore's canonical content, not URLs or filenames.
        # Reject layout changes rather than applying digests to different images.
        if (self.calls != 1 or not isinstance(images, (list, tuple)) or not images
                or len(images) != len(self.images) or len(images) != len(self.image_hashes)
                or any(a is not b or a.mode != "RGB" for a, b in zip(images, self.images))):
            raise _Unsupported("image layout changed")
        namespace = _signature({"config": cache.image_processor.to_dict(), "kwargs": kwargs,
                                "versions": cache.versions,
                                "processor": type(cache.image_processor).__qualname__})
        if cache.namespace != namespace:
            cache.clear()
            cache.namespace = namespace
        keys = [(digest, im.mode, im.size) for digest, im in zip(self.image_hashes, images)]
        blocks, missing = {}, {}
        for key, im in zip(keys, images):
            if key in cache.entries:
                blocks[key] = cache.entries[key]
                cache.entries.move_to_end(key)
            elif key not in blocks:
                missing.setdefault(key, im)
        cache.hits += len(keys) - len(missing)
        if missing:
            new = cache.image_processor(images=list(missing.values()), **kwargs)
            if set(new) != {"pixel_values", "image_grid_thw"}:
                raise _Unsupported("unrecognized image output fields")
            pixels, grids = new["pixel_values"], new["image_grid_thw"]
            if (not isinstance(pixels, torch.Tensor) or not isinstance(grids, torch.Tensor)
                    or pixels.device.type != "cpu" or grids.device.type != "cpu"
                    or pixels.ndim != 2 or grids.shape != (len(missing), 3)
                    or grids.dtype not in (torch.int32, torch.int64) or not bool((grids > 0).all())):
                raise _Unsupported("unrecognized image tensor layout")
            counts = grids.prod(dim=1).tolist()
            if sum(counts) != pixels.shape[0]:
                raise _Unsupported("image patch count mismatch")
            offset = 0
            for key, grid, count in zip(missing, grids, counts):
                # Own exact-sized storage; never keep a view of an entire history.
                block = pixels[offset:offset + count].detach().clone(), grid.detach().clone()
                offset += count
                blocks[key] = block
                size = sum(t.numel() * t.element_size() for t in block)
                if size <= cache.max_bytes:
                    while cache.entries and cache.bytes + size > cache.max_bytes:
                        _, old = cache.entries.popitem(last=False)
                        cache.bytes -= sum(t.numel() * t.element_size() for t in old)
                        cache.evictions += 1
                    cache.entries[key] = block
                    cache.bytes += size
            cache.misses += len(missing)
        # cat/stack isolate returned tensors from retained cache blocks. History
        # order and repeated images are preserved even after eviction/compaction.
        return {"pixel_values": torch.cat([blocks[key][0] for key in keys], dim=0),
                "image_grid_thw": torch.stack([blocks[key][1] for key in keys])}


def collapse_image_spans(ids, image_id, start_id, end_id, counts):
    """Return a wire copy; non-image IDs and the input list stay unchanged."""
    wire, index, image = [], 0, 0
    while index < len(ids):
        token = ids[index]
        if token == start_id:
            if image >= len(counts):
                raise ValueError("More vision spans than supplied images")
            count = counts[image]
            end = index + 1 + count
            if (count < 1 or end >= len(ids) or ids[end] != end_id
                    or any(value != image_id for value in ids[index + 1:end])):
                raise ValueError(f"Image {image} span does not match its {count} processor tokens")
            wire.extend((start_id, image_id, end_id))
            index, image = end + 1, image + 1
        else:
            if token in (image_id, end_id):
                raise ValueError("Image token outside a verified vision span")
            wire.append(token)
            index += 1
    if image != len(counts):
        raise ValueError(f"Found {image} vision spans for {len(counts)} supplied images")
    return wire


def image_token_layout(tokenizer, processor, train_inputs, image_count):
    """Use the same HF grid and merge size as the expanded training prompt."""
    markers = (getattr(processor, "image_token", "<|image_pad|>"),
               "<|vision_start|>", "<|vision_end|>")
    encoded = [tokenizer.encode(marker, add_special_tokens=False) for marker in markers]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != 3:
        raise ValueError("Expected three distinct Qwen vision special tokens")
    merge = getattr(processor.image_processor, "merge_size", None)
    if not isinstance(merge, int) or merge < 1:
        raise ValueError("Missing Qwen image processor merge_size")
    grids = train_inputs["image_grid_thw"].tolist()
    if len(grids) != image_count:
        raise ValueError("Image grid/image count mismatch")
    counts = []
    for grid in grids:
        if len(grid) != 3 or any(not isinstance(n, int) or n < 1 for n in grid):
            raise ValueError("Invalid Qwen image grid")
        patches = grid[0] * grid[1] * grid[2]
        if patches % (merge * merge):
            raise ValueError("Image grid is not divisible by spatial merge size")
        counts.append(patches // (merge * merge))
    return *(ids[0] for ids in encoded), counts
