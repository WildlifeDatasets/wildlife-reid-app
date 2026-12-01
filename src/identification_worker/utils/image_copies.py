"""Helpers of `detect_image_copies`: fingerprints, candidate pairs and the comparison of two images.

A copy is a media file made from the same photo as another one; full images are compared (EXIF orientation
applied, bboxes not used).

Exact copies, found by hashing every image:
    byte_exact     same file SHA-256
    pixel_exact    same SHA-256 of the decoded pixels (re-saved losslessly, metadata stripped)

Other copies: a candidate pair (close perceptual hash in any rotation / flip, or nearest global vectors) is a copy
when SIFT matches fit one similarity transform with a median residual <= MAX_RESIDUAL px (another frame does not:
the camera or animal moved), the images share >= MIN_OVERLAP of the smaller one, and the aligned, slightly blurred
pixels agree in every tile (a moved animal fails its tiles). `changes` lists all that apply, `kind` is the first:
    edited         pixels agree only without the top / bottom tile row ("banner") or after a linear grey-level
                   fit ("intensity": brightness, contrast, grayscale)
    flipped        matches only after mirroring
    rotated        rotation > 1 degree
    cropped        < FULL of an image lies in the common area
    rescaled       scale between the originals differs from 1 by > 2 %
    recompressed   none of the above
`source_mediafile_id`: the image the other was cut from, else the larger one of a rescaled pair, else None.

near_identical replaces `kind` when a pair passes the checks above but the files have different EXIF capture times:
two shots of a still scene, proposed like the copies for the user to keep or delete; `changes` say how the frames
differ and `evidence` holds both capture times.
"""

import hashlib
import json
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

KINDS = (
    "byte_exact",
    "pixel_exact",
    "edited",
    "flipped",
    "rotated",
    "cropped",
    "rescaled",
    "recompressed",
    "near_identical",
)
MIRRORED = {4, 5, 6, 7}  # perceptual-hash variants of the mirrored image

RASTER_SIZE = 1200  # long side of the images matched and compared
MIN_INLIERS = 12  # SIFT matches agreeing on one similarity transform ...
MAX_RESIDUAL = 0.15  # ... with this median residual at most (px): copies <= 0.15, handheld bursts >= 0.2
MIN_OVERLAP = 0.3  # common area / area of the smaller image
FULL = 0.98  # share of an image inside the common area above which it is not cropped
TILES = 12  # the aligned images are compared in TILES x TILES tiles ...
BLUR = 1.0  # ... after a Gaussian blur of this sigma (px)
MAX_MEAN_ERROR, MAX_TILE_ERROR = 0.025, 0.065  # pixel errors in [0, 1]: mean, worst tile ...
MAX_CHANGED, CHANGED_ERROR = 0.01, 0.15  # ... and share of pixels differing by more than CHANGED_ERROR

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_rgb(path) -> np.ndarray:
    """8-bit RGB pixels with the EXIF orientation applied."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def phash_variants(pixels: np.ndarray) -> list[int]:
    """64-bit DCT perceptual hash of the image in its 8 rotations / flips (0 = as is, 4-7 = mirrored)."""
    grey = cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    hashes = []
    for image in (grey, grey[:, ::-1]):
        for k in range(4):
            low = cv2.dct(np.ascontiguousarray(np.rot90(image, k), dtype=np.float32))[:8, :8]
            hashes.append(int(np.packbits(low > np.median(low)).view(">u8")[0]))
    return hashes


def fingerprint(path) -> dict:
    """File and pixel SHA-256, perceptual hashes, size and EXIF capture time; `error` if it cannot be read."""
    try:
        with open(path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        with Image.open(path) as image:
            exif = image.getexif().get_ifd(0x8769)  # Exif sub-IFD
            pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    # capture time with sub-seconds (DateTimeOriginal, SubSecTimeOriginal), None when missing
    taken, subsec = (str(exif.get(tag, "")).strip("\x00 ") for tag in (36867, 37521))
    header = json.dumps([list(pixels.shape), str(pixels.dtype)]).encode()
    return {
        "file_sha256": file_sha256,
        "pixel_sha256": hashlib.sha256(header + pixels.tobytes()).hexdigest(),
        "phash": phash_variants(pixels),
        "width": int(pixels.shape[1]),
        "height": int(pixels.shape[0]),
        "taken": (f"{taken}.{subsec}" if subsec else taken) or None,
    }


def phash_pairs(hashes: list[list[int]], max_dist: int, chunk: int = 64) -> dict:
    """{(i, j): (distance, variant)} for i < j whose closest variant of i is within max_dist of j."""
    variants = np.array(hashes, dtype=np.uint64).reshape(-1, 8)
    pairs = {}
    for start in range(0, len(variants), chunk):
        xor = variants[start : start + chunk, :, None] ^ variants[None, None, :, 0]  # chunk x 8 x images
        dist = _POPCOUNT[xor.view(np.uint8)].reshape(*xor.shape, 8).sum(-1, dtype=np.uint8)
        best, variant = dist.min(1), dist.argmin(1)
        for r, j in zip(*np.nonzero(best <= max_dist)):
            if j > start + r:
                pairs[(start + int(r), int(j))] = (int(best[r, j]), int(variant[r, j]))
    return pairs


def embedding_pairs(vectors: np.ndarray, owners: np.ndarray, top_k: int, chunk: int = 1024) -> set:
    """Image pairs (i < j) with an observation among the top_k cosine neighbours of the other.

    `vectors` holds one global vector per observation, `owners` the image index of each; observations of one
    image are never paired. No similarity threshold: a crop of a photo can be the nearest neighbour of its source
    at a low cosine (0.5-0.8 on full-image vectors), and the comparison rejects pairs that are not copies.
    """
    pairs = set()
    if len(vectors) < 2:
        return pairs
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    k = min(top_k, len(vectors) - 1)
    for start in range(0, len(vectors), chunk):
        sim = vectors[start : start + chunk] @ vectors.T
        sim[owners[start : start + chunk, None] == owners[None, :]] = -np.inf
        for r, columns in enumerate(np.argpartition(-sim, k - 1, axis=1)[:, :k]):
            for c in columns[np.isfinite(sim[r, columns])]:  # -inf: observation of the same image
                a, b = int(owners[start + r]), int(owners[c])
                pairs.add((min(a, b), max(a, b)))
    return pairs


@lru_cache(maxsize=64)
def load_raster(path: str, mirrored: bool = False):
    """Image reduced to RASTER_SIZE (mirrored if asked), its scale to the original, SIFT keypoints and descriptors."""
    rgb = load_rgb(path)
    factor = min(1.0, RASTER_SIZE / max(rgb.shape[:2]))
    if factor < 1:
        size = (max(1, round(rgb.shape[1] * factor)), max(1, round(rgb.shape[0] * factor)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if mirrored:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    keypoints, descriptors = cv2.SIFT_create(nfeatures=1600).detectAndCompute(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None
    )
    return rgb, factor, np.float32([k.pt for k in keypoints]).reshape(-1, 2), descriptors


def _scale(matrix: np.ndarray) -> float:
    return math.sqrt(abs(np.linalg.det(matrix[:, :2])))


def match_geometry(points_a, descriptors_a, points_b, descriptors_b):
    """Fit one similarity transform a -> b to mutual, ratio-tested SIFT matches.

    Return (2x3 transform, inliers, median inlier residual in px of b), or None if the matches disagree.
    """
    if descriptors_a is None or descriptors_b is None or min(len(descriptors_a), len(descriptors_b)) < MIN_INLIERS:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    backward = {m.queryIdx: m.trainIdx for m in matcher.match(descriptors_b, descriptors_a)}
    good = [
        m
        for m, second in (p for p in matcher.knnMatch(descriptors_a, descriptors_b, k=2) if len(p) == 2)
        if m.distance < 0.7 * second.distance and backward.get(m.trainIdx) == m.queryIdx
    ]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float32([points_a[m.queryIdx] for m in good])
    pb = np.float32([points_b[m.trainIdx] for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if matrix is None or not np.isfinite(matrix).all() or not 0.02 < _scale(matrix) < 50:
        return None
    inliers = inliers.ravel().astype(bool)
    count = int(inliers.sum())
    if count < MIN_INLIERS or count < 0.5 * len(good):
        return None
    residual = float(np.median(np.linalg.norm(pa[inliers] @ matrix[:, :2].T + matrix[:, 2] - pb[inliers], axis=1)))
    return matrix, count, residual


def coverage(matrix: np.ndarray, size_a, size_b) -> tuple[float, float]:
    """Shares of image a and of image b inside their common area (a mapped into b by `matrix`)."""
    (wa, ha), (wb, hb) = size_a, size_b
    corners = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]) @ matrix[:, :2].T + matrix[:, 2]
    common, _ = cv2.intersectConvexConvex(np.float32(corners), np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]]))
    return float(common / max(wa * ha * _scale(matrix) ** 2, 1e-9)), float(common / (wb * hb))


def _errors(error: np.ndarray, valid: np.ndarray, skip_rows=()) -> dict | None:
    """Mean error, worst tile, share of changed pixels and per-tile errors over the valid pixels."""
    ys, xs = (np.linspace(0, n, TILES + 1).astype(int) for n in error.shape)
    valid = valid.copy()
    for r in skip_rows:
        valid[ys[r] : ys[r + 1]] = False
    if valid.sum() < 1000:
        return None
    tiles = np.full((TILES, TILES), np.nan)
    for r in range(TILES):
        for c in range(TILES):
            mask = valid[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            if mask.mean() >= 0.25:  # tiles mostly outside the common area are not judged
                tiles[r, c] = error[ys[r] : ys[r + 1], xs[c] : xs[c + 1]][mask].mean()
    values = error[valid]
    mean, changed = float(values.mean()), float((values > CHANGED_ERROR).mean())
    worst = float(np.nanmax(tiles)) if np.isfinite(tiles).any() else mean
    return {
        "passed": mean <= MAX_MEAN_ERROR and worst <= MAX_TILE_ERROR and changed <= MAX_CHANGED,
        "tiles": tiles,
        "mean_error": round(mean, 4),
        "max_tile_error": round(worst, 4),
        "changed_fraction": round(changed, 4),
    }


def compare_pixels(rgb_a: np.ndarray, rgb_b: np.ndarray, matrix: np.ndarray) -> dict | None:
    """Errors of the aligned images and the edit found (None, "banner" or "intensity"); None if they differ.

    The more detailed image is reduced and warped onto the other one. "banner": only the top / bottom tile rows
    differ. "intensity": they agree after a linear fit of the grey levels (brightness, contrast, grayscale).
    """
    if _scale(matrix) > 1:  # b is more detailed: warp b onto a
        target, source, transform = rgb_a, rgb_b, cv2.invertAffineTransform(matrix)
    else:
        target, source, transform = rgb_b, rgb_a, matrix.copy()
    scale = _scale(transform)
    if scale < 0.999:  # reduce first (no aliasing), then warp at scale 1
        source = cv2.resize(
            source,
            (max(1, round(source.shape[1] * scale)), max(1, round(source.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        transform[:, :2] /= scale
    h, w = target.shape[:2]
    warped = cv2.warpAffine(source, transform, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full(source.shape[:2], 255, np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(inside, np.ones((7, 7), np.uint8)) > 0  # interpolated and blurred border pixels left out
    # light blur: resampling differences of fine texture (gravel, leaves) are not differences of content
    target, warped = (cv2.GaussianBlur(x, (0, 0), BLUR) for x in (target, warped))

    # plain copy: colour error
    error = np.abs(target.astype(np.float32) - warped.astype(np.float32)).max(axis=2) / 255
    plain = _errors(error, valid)
    if plain is None:
        return None
    result, edit = plain, None

    # banner: only the first / last tile rows differ
    if not result["passed"]:
        bad_rows = set(np.nonzero(np.nan_to_num(plain["tiles"]) > MAX_TILE_ERROR)[0].tolist())
        if bad_rows and bad_rows <= {0, TILES - 1}:
            result, edit = _errors(error, valid, skip_rows=bad_rows), "banner"

    # brightness / contrast / grayscale: grey levels after a linear fit (clipped levels carry no information)
    if not (result and result["passed"]):
        grey_t, grey_w = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (target, warped))
        unclipped = valid & (np.minimum(grey_t, grey_w) > 3) & (np.maximum(grey_t, grey_w) < 252)
        x = grey_w[unclipped]
        if len(x) < 1000:
            return None
        gain, offset = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), grey_t[unclipped], rcond=None)[0]
        result, edit = _errors(np.abs(grey_w * gain + offset - grey_t) / 255, unclipped), "intensity"

    if not (result and result["passed"]):
        return None
    return {"edit": edit, **{k: v for k, v in result.items() if k not in ("passed", "tiles")}}


def compare_images(path_a: str, path_b: str, mirror_first: bool = False) -> dict | None:
    """Kind, changes, source ("a", "b" or None) and evidence when a and b are copies of one photo, else None."""
    for mirrored in (True, False) if mirror_first else (False,):
        rgb_a, factor_a, points_a, descriptors_a = load_raster(path_a, mirrored)
        rgb_b, factor_b, points_b, descriptors_b = load_raster(path_b)
        fit = match_geometry(points_a, descriptors_a, points_b, descriptors_b)
        if fit is None:
            continue
        matrix, inliers, residual = fit
        residual /= max(_scale(matrix), 1.0)  # in px of the less detailed image
        if residual > MAX_RESIDUAL:
            continue  # another frame: camera or animal moved (parallax), not a copy of one photo
        cover_a, cover_b = coverage(matrix, rgb_a.shape[1::-1], rgb_b.shape[1::-1])
        if max(cover_a, cover_b) < MIN_OVERLAP:
            continue
        pixels = compare_pixels(rgb_a, rgb_b, matrix)
        if pixels is None:
            continue

        scale = _scale(matrix) * factor_a / factor_b  # a -> b in original pixels
        angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        changes = [
            name
            for name, found in (
                ("edited", pixels["edit"] is not None),
                ("flipped", mirrored),
                ("rotated", abs(angle) > 1),
                ("cropped", min(cover_a, cover_b) < FULL),
                ("rescaled", abs(scale - 1) > 0.02),
            )
            if found
        ] or ["recompressed"]

        # source: the image the other one is a crop of, else the larger one of a rescaled pair
        if cover_a >= FULL > cover_b:
            source = "b"
        elif cover_b >= FULL > cover_a:
            source = "a"
        else:
            source = ("b" if scale > 1 else "a") if "rescaled" in changes else None
        evidence = {
            "inliers": inliers,
            "residual_px": round(residual, 3),
            "scale": round(scale, 4),
            "angle": round(angle, 2),
            "mirrored": mirrored,
            "coverage_a": round(cover_a, 4),
            "coverage_b": round(cover_b, 4),
            **pixels,
        }
        return {"kind": changes[0], "changes": changes, "source": source, "evidence": evidence}
    return None


def copy_pair(file_a: dict, file_b: dict, kind: str, changes: list, evidence: dict, source: str | None = None) -> dict:
    """Payload of two media files (entries built by the task, a before b) found to be copies of one photo."""
    pair = {
        "mediafile_id_a": file_a["mediafile_id"],
        "mediafile_id_b": file_b["mediafile_id"],
        "kind": kind,
        "changes": changes,
        "source_mediafile_id": {"a": file_a, "b": file_b}[source]["mediafile_id"] if source else None,
        "similarity": round(1 - evidence.get("mean_error", 0.0), 4),
    }
    for side, f in (("a", file_a), ("b", file_b)):
        pair |= {
            f"path_{side}": f["path"],
            f"observation_ids_{side}": f["observation_ids"],
            f"class_ids_{side}": f["class_ids"],
            f"labels_{side}": f["labels"],
        }
    return pair | {"evidence": evidence}


class LoopProgress:
    """Publish a loop's progress to the task's ProgressReporter and log a text bar at every 10 %."""

    def __init__(self, reporter, logger, label: str, total: int):
        self.reporter, self.logger, self.label, self.total = reporter, logger, label, total
        self.done, self.logged_tenth = 0, 0

    def advance(self):
        """Count one finished item."""
        self.done += 1
        self.reporter.update(self.done, self.total, message=f"{self.label} {self.done}/{self.total}")
        tenth = 10 * self.done // max(self.total, 1)
        if tenth > self.logged_tenth:
            self.logged_tenth = tenth
            bar = "#" * (2 * tenth) + "-" * (20 - 2 * tenth)
            self.logger.info(f"{self.label} [{bar}] {100 * self.done // self.total:3d}% {self.done}/{self.total}")


def components(edges) -> list[list[int]]:
    """Return the sorted connected components of an undirected graph given as (u, v) pairs."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        parent[find(u)] = find(v)
    groups = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return sorted(sorted(g) for g in groups.values())
