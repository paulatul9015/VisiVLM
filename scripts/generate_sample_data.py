"""Generate synthetic annotated industrial defect dataset in `data/samples/`.

Creates 10 realistic 480x320 PNG industrial inspection images covering:
  - Metal Surface & Castings (scratch, crack, dent, pitting, clean pass)
  - PCB Electronic Assembly (missing_component, solder_bridge, clean pass)
  - Textile & Glass/Polymer Containers (stain, crack)

Outputs:
  - `data/samples/*.png`
  - `data/samples/ground_truth.json` (bounding boxes, categories, reference explanations)
  - `data/samples/labels/*.txt` (YOLOv8 normalized label files)

Runs using only Python 3.10+ standard library (`zlib`, `struct`, `math`, `random`) so it
works out-of-the-box without requiring OpenCV or Pillow to be pre-installed.
"""

from __future__ import annotations

import json
import math
import random
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

WIDTH = 480
HEIGHT = 320

CLASS_TO_ID: Dict[str, int] = {
    "scratch": 0,
    "crack": 1,
    "dent": 2,
    "missing_component": 3,
    "stain": 4,
    "pitting": 5,
    "solder_bridge": 6,
}


def _clamp(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _write_png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    """Write an RGB bytearray as a valid uncompressed-filter PNG image."""
    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)  # Filter type 0 (None)
        start = y * stride
        raw_rows.extend(rgb[start : start + stride])

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _set_px(buf: bytearray, x: int, y: int, r: int, g: int, b: int, alpha: float = 1.0) -> None:
    if 0 <= x < WIDTH and 0 <= y < HEIGHT:
        idx = (y * WIDTH + x) * 3
        if alpha >= 0.999:
            buf[idx] = _clamp(r)
            buf[idx + 1] = _clamp(g)
            buf[idx + 2] = _clamp(b)
        else:
            inv = 1.0 - alpha
            buf[idx] = _clamp(buf[idx] * inv + r * alpha)
            buf[idx + 1] = _clamp(buf[idx + 1] * inv + g * alpha)
            buf[idx + 2] = _clamp(buf[idx + 2] * inv + b * alpha)


def _fill_rect(buf: bytearray, x1: int, y1: int, x2: int, y2: int, r: int, g: int, b: int, alpha: float = 1.0) -> None:
    for y in range(max(0, y1), min(HEIGHT, y2)):
        for x in range(max(0, x1), min(WIDTH, x2)):
            _set_px(buf, x, y, r, g, b, alpha)


def _draw_line(
    buf: bytearray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r: int,
    g: int,
    b: int,
    thickness: int = 2,
    alpha: float = 1.0,
) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for i in range(steps + 1):
        t = i / steps
        px = int(round(x0 + (x1 - x0) * t))
        py = int(round(y0 + (y1 - y0) * t))
        rad = max(0, thickness // 2)
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if dx * dx + dy * dy <= (rad + 0.5) ** 2:
                    _set_px(buf, px + dx, py + dy, r, g, b, alpha)


def _make_brushed_metal(seed: int, tint: Tuple[int, int, int] = (176, 182, 190)) -> bytearray:
    rng = random.Random(seed)
    buf = bytearray(WIDTH * HEIGHT * 3)
    row_offsets = [rng.uniform(-9.0, 9.0) for _ in range(HEIGHT)]
    for y in range(HEIGHT):
        # Soft directional studio lighting gradient across brushed aluminum/steel
        lighting = 1.0 + 0.14 * math.sin((y / HEIGHT) * math.pi)
        base_shift = row_offsets[y]
        for x in range(WIDTH):
            spec = 16.0 * math.exp(-((x - WIDTH * 0.42) ** 2) / (2 * (WIDTH * 0.28) ** 2))
            micro = rng.uniform(-3.0, 3.0)
            idx = (y * WIDTH + x) * 3
            buf[idx] = _clamp(tint[0] * lighting + base_shift + spec + micro)
            buf[idx + 1] = _clamp(tint[1] * lighting + base_shift + spec + micro)
            buf[idx + 2] = _clamp(tint[2] * lighting + base_shift + spec + micro)
    # Subtle machined bevel frame
    for x in range(WIDTH):
        for y in (0, 1, HEIGHT - 2, HEIGHT - 1):
            _set_px(buf, x, y, 105, 112, 122, 0.7)
    return buf


def _make_pcb_surface(seed: int, missing_ic: bool = False, solder_bridge: bool = False) -> Tuple[bytearray, List[Dict]]:
    rng = random.Random(seed)
    buf = bytearray(WIDTH * HEIGHT * 3)
    # Deep emerald FR-4 solder mask background
    for y in range(HEIGHT):
        for x in range(WIDTH):
            noise = rng.uniform(-3.0, 3.0)
            idx = (y * WIDTH + x) * 3
            buf[idx] = _clamp(22 + noise)
            buf[idx + 1] = _clamp(88 + 10 * math.sin(x / 180.0) + noise)
            buf[idx + 2] = _clamp(54 + noise)

    # Copper PCB traces
    for ty in (44, 64, 96, 160, 224, 258, 282):
        _draw_line(buf, 20, ty, WIDTH - 20, ty, 38, 128, 78, thickness=2, alpha=0.85)
    for tx in (70, 145, 240, 335, 410):
        _draw_line(buf, tx, 24, tx, HEIGHT - 24, 38, 128, 78, thickness=2, alpha=0.85)

    # Silkscreen outline & fiducials
    _draw_line(buf, 16, 16, WIDTH - 16, 16, 225, 232, 238, thickness=1, alpha=0.6)
    _draw_line(buf, 16, HEIGHT - 16, WIDTH - 16, HEIGHT - 16, 225, 232, 238, thickness=1, alpha=0.6)

    # Draw 3 IC chips + SMD resistors
    def draw_ic(cx: int, cy: int, w: int, h: int, present: bool = True, bridge: bool = False) -> None:
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = cx + w // 2, cy + h // 2
        # Silver solder pads along top & bottom
        num_pins = 8
        step = (w - 14) // max(1, num_pins - 1)
        for i in range(num_pins):
            px = x1 + 7 + i * step
            _fill_rect(buf, px - 3, y1 - 10, px + 3, y1, 205, 212, 220)
            _fill_rect(buf, px - 3, y2, px + 3, y2 + 10, 205, 212, 220)
        if bridge:
            # Conductive molten solder bridge shorting pins 3, 4, 5
            bx1 = x1 + 7 + 2 * step - 4
            bx2 = x1 + 7 + 4 * step + 4
            _fill_rect(buf, bx1, y2 - 2, bx2, y2 + 12, 235, 239, 246)
            _fill_rect(buf, bx1 + 2, y2 + 1, bx2 - 2, y2 + 9, 175, 184, 198, 0.7)
        if present:
            _fill_rect(buf, x1, y1, x2, y2, 30, 34, 42)
            _fill_rect(buf, x1 + 4, y1 + 4, x2 - 4, y2 - 4, 42, 47, 56)
            # Pin-1 dot
            _fill_rect(buf, x1 + 8, y1 + 8, x1 + 14, y1 + 14, 190, 196, 204)
        else:
            # Empty unpopulated silkscreen footprint with exposed solder paste pads
            _draw_line(buf, x1, y1, x2, y1, 235, 240, 245, 1)
            _draw_line(buf, x2, y1, x2, y2, 235, 240, 245, 1)
            _draw_line(buf, x2, y2, x1, y2, 235, 240, 245, 1)
            _draw_line(buf, x1, y2, x1, y1, 235, 240, 245, 1)
            _fill_rect(buf, x1 + 14, y1 + 14, x2 - 14, y2 - 14, 186, 154, 72, 0.55)

    draw_ic(125, 155, 76, 56, present=True)
    draw_ic(255, 155, 84, 62, present=not missing_ic, bridge=solder_bridge)
    draw_ic(380, 155, 72, 54, present=True)

    # SMD passive resistors
    for rx, ry in [(90, 74), (170, 74), (315, 74), (395, 74), (110, 244), (345, 244)]:
        _fill_rect(buf, rx - 14, ry - 6, rx - 8, ry + 6, 210, 215, 222)
        _fill_rect(buf, rx + 8, ry - 6, rx + 14, ry + 6, 210, 215, 222)
        _fill_rect(buf, rx - 8, ry - 5, rx + 8, ry + 5, 44, 48, 56)

    gt_boxes: List[Dict] = []
    if missing_ic:
        gt_boxes.append({"defect_class": "missing_component", "bbox_xyxy": [206, 112, 304, 198]})
    if solder_bridge:
        gt_boxes.append({"defect_class": "solder_bridge", "bbox_xyxy": [228, 176, 276, 204]})
    return buf, gt_boxes


def _make_container_surface(seed: int) -> bytearray:
    rng = random.Random(seed)
    buf = bytearray(WIDTH * HEIGHT * 3)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            # Subtle woven polymer / frosted glass cylindrical shading
            cyl = math.cos(((x - WIDTH / 2) / (WIDTH * 0.6)) * (math.pi / 2))
            weave = 4.0 if ((x // 4 + y // 4) % 2 == 0) else -4.0
            noise = rng.uniform(-2.5, 2.5)
            base = 196 + 32 * cyl + weave + noise
            idx = (y * WIDTH + x) * 3
            buf[idx] = _clamp(base - 8)
            buf[idx + 1] = _clamp(base)
            buf[idx + 2] = _clamp(base + 10)
    return buf


def _add_scratch(buf: bytearray, x1: int, y1: int, x2: int, y2: int) -> List[int]:
    # Bright metallic gouge + dark shadow edge
    _draw_line(buf, x1, y1 + 2, x2, y2 + 2, 72, 78, 86, thickness=3, alpha=0.85)
    _draw_line(buf, x1, y1, x2, y2, 242, 246, 252, thickness=2, alpha=0.95)
    return [min(x1, x2) - 10, min(y1, y2) - 10, max(x1, x2) + 10, max(y1, y2) + 10]


def _add_crack(buf: bytearray, points: List[Tuple[int, int]]) -> List[int]:
    xs, ys = [], []
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        _draw_line(buf, ax + 1, ay + 1, bx + 1, by + 1, 210, 215, 222, thickness=2, alpha=0.45)
        _draw_line(buf, ax, ay, bx, by, 24, 26, 30, thickness=3, alpha=0.95)
        xs.extend([ax, bx])
        ys.extend([ay, by])
    return [min(xs) - 12, min(ys) - 12, max(xs) + 12, max(ys) + 12]


def _add_dent(buf: bytearray, cx: int, cy: int, rx: int, ry: int) -> List[int]:
    for y in range(max(0, cy - ry), min(HEIGHT, cy + ry)):
        for x in range(max(0, cx - rx), min(WIDTH, cx + rx)):
            nx = (x - cx) / max(1, rx)
            ny = (y - cy) / max(1, ry)
            dist = math.sqrt(nx * nx + ny * ny)
            if dist <= 1.0:
                depth = (1.0 - dist * dist)
                # Concave directional shading: dark upper-left rim, bright lower-right rim
                shade = -58.0 * depth + 34.0 * (nx + ny) * depth
                idx = (y * WIDTH + x) * 3
                buf[idx] = _clamp(buf[idx] + shade)
                buf[idx + 1] = _clamp(buf[idx + 1] + shade)
                buf[idx + 2] = _clamp(buf[idx + 2] + shade)
    return [cx - rx - 8, cy - ry - 8, cx + rx + 8, cy + ry + 8]


def _add_pitting(buf: bytearray, cx: int, cy: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(18):
        px = cx + rng.randint(-34, 34)
        py = cy + rng.randint(-26, 26)
        rad = rng.randint(2, 5)
        xs.extend([px - rad, px + rad])
        ys.extend([py - rad, py + rad])
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if dx * dx + dy * dy <= rad * rad:
                    _set_px(buf, px + dx, py + dy, 54, 48, 42, 0.85)
    return [min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10]


def _add_stain(buf: bytearray, cx: int, cy: int, rx: int, ry: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    for y in range(max(0, cy - ry), min(HEIGHT, cy + ry)):
        for x in range(max(0, cx - rx), min(WIDTH, cx + rx)):
            nx = (x - cx) / max(1, rx)
            ny = (y - cy) / max(1, ry)
            wobble = 0.14 * math.sin(math.atan2(ny, nx) * 5.0 + seed)
            dist = math.sqrt(nx * nx + ny * ny) + wobble
            if dist <= 0.95:
                alpha = max(0.0, min(0.78, (1.0 - dist) * 0.95 + rng.uniform(-0.04, 0.04)))
                _set_px(buf, x, y, 118, 86, 44, alpha)
    return [cx - rx - 6, cy - ry - 6, cx + rx + 6, cy + ry + 6]


def generate_dataset(output_dir: Path | None = None) -> Dict:
    """Generate synthetic industrial inspection images and ground truth annotations."""
    out_dir = Path(output_dir or Path(__file__).resolve().parent.parent / "data" / "samples")
    labels_dir = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    manifest_samples: List[Dict] = []

    def register(
        filename: str,
        title: str,
        category: str,
        buf: bytearray,
        gt_boxes: List[Dict],
        expected_severity: str,
        expected_action: str,
        sample_query: str,
        reference_explanation: str,
    ) -> None:
        _write_png(out_dir / filename, WIDTH, HEIGHT, buf)
        # Write YOLOv8 format label file
        yolo_lines = []
        for b in gt_boxes:
            cls_id = CLASS_TO_ID.get(b["defect_class"], 0)
            x1, y1, x2, y2 = b["bbox_xyxy"]
            xc = ((x1 + x2) / 2.0) / WIDTH
            yc = ((y1 + y2) / 2.0) / HEIGHT
            bw = (x2 - x1) / WIDTH
            bh = (y2 - y1) / HEIGHT
            yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (labels_dir / f"{Path(filename).stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        manifest_samples.append(
            {
                "filename": filename,
                "title": title,
                "category": category,
                "width": WIDTH,
                "height": HEIGHT,
                "ground_truth_boxes": gt_boxes,
                "expected_severity": expected_severity,
                "expected_action": expected_action,
                "sample_query": sample_query,
                "reference_explanation": reference_explanation,
            }
        )

    # 1. Metal scratch
    b1 = _make_brushed_metal(101)
    box1 = _add_scratch(b1, 130, 128, 315, 168)
    register(
        "metal_scratch_01.png",
        "Brushed Aluminum Housing — Linear Abrasion Scratch",
        "metal_surface",
        b1,
        [{"defect_class": "scratch", "bbox_xyxy": box1}],
        "critical",
        "reject",
        "Is this scratch acceptable for an automotive outer casing?",
        "Localized linear scratch in the center region of brushed metal surface caused by abrasive particulate on conveyor guide rails; exceeds Class-A automotive outer casing tolerance and requires reject.",
    )

    # 2. Metal crack
    b2 = _make_brushed_metal(102, tint=(162, 168, 176))
    box2 = _add_crack(b2, [(185, 92), (218, 134), (206, 168), (242, 212), (275, 240)])
    register(
        "metal_crack_01.png",
        "Cast Alloy Bracket — Fatigue Surface Crack",
        "metal_surface",
        b2,
        [{"defect_class": "crack", "bbox_xyxy": box2}],
        "critical",
        "reject",
        "Assess structural integrity and batch disposition for this casting.",
        "Localized structural crack in the center region of cast metal surface caused by residual thermal stress during cooling; always_critical zero-tolerance defect requiring immediate reject.",
    )

    # 3. Metal dent
    b3 = _make_brushed_metal(103, tint=(182, 186, 192))
    box3 = _add_dent(b3, 240, 162, 34, 24)
    register(
        "metal_dent_01.png",
        "Stamped Steel Panel — Impact Indentation Dent",
        "metal_surface",
        b3,
        [{"defect_class": "dent", "bbox_xyxy": box3}],
        "major",
        "rework",
        "Can this stamped sheet metal panel be buffed or reworked?",
        "Localized dent indentation in the center region caused by mechanical impact during stamping ejection; moderate deformation routed to rework and gripper calibration.",
    )

    # 4. Metal pitting
    b4 = _make_brushed_metal(104, tint=(168, 174, 180))
    box4 = _add_pitting(b4, 260, 155, seed=404)
    register(
        "metal_pitting_01.png",
        "Machined Flange — Corrosion Pitting Cluster",
        "metal_surface",
        b4,
        [{"defect_class": "pitting", "bbox_xyxy": box4}],
        "critical",
        "reject",
        "Does this pitting cluster fail salt-spray coating adhesion requirements?",
        "Localized pitting corrosion cluster in the center region caused by chloride coolant residue or entrapped casting gas porosity; exceeds 3.5% area and requires reject.",
    )

    # 5. Metal clean pass
    b5 = _make_brushed_metal(105, tint=(184, 190, 196))
    register(
        "metal_clean_01.png",
        "Anodized Chassis Plate — Nominal Clean Pass",
        "metal_surface",
        b5,
        [],
        "none",
        "pass",
        "Confirm whether this anodized surface meets Class-A release standards.",
        "No defect detected across the inspected metal surface frame; surface texture uniformity remains within nominal tolerances and is cleared to pass.",
    )

    # 6. PCB missing IC component
    b6, boxes6 = _make_pcb_surface(201, missing_ic=True, solder_bridge=False)
    register(
        "pcb_missing_ic_01.png",
        "Controller PCB — Unpopulated U2 IC Footprint",
        "pcb_assembly",
        b6,
        boxes6,
        "critical",
        "reject",
        "Evaluate IPC-A-610 compliance for this SMT controller board.",
        "Localized missing component defect in the center region of PCB assembly caused by SMT pick-and-place nozzle vacuum loss; always_critical failure under IPC-A-610 requiring reject.",
    )

    # 7. PCB solder bridge
    b7, boxes7 = _make_pcb_surface(202, missing_ic=False, solder_bridge=True)
    register(
        "pcb_solder_bridge_01.png",
        "Controller PCB — Fine-Pitch IC Solder Bridge",
        "pcb_assembly",
        b7,
        boxes7,
        "critical",
        "rework",
        "Identify electrical short hazards along U2 bottom leads.",
        "Localized solder bridge in the center region shorting adjacent IC leads caused by excessive solder paste deposition; always_critical electrical short hazard routed to rework.",
    )

    # 8. PCB clean pass
    b8, boxes8 = _make_pcb_surface(203, missing_ic=False, solder_bridge=False)
    register(
        "pcb_clean_01.png",
        "Controller PCB — Verified IPC-A-610 Pass",
        "pcb_assembly",
        b8,
        boxes8,
        "none",
        "pass",
        "Verify component placement and solder joint integrity.",
        "No defect detected across the inspected PCB assembly; solder joints and component alignment remain within IPC-A-610 tolerances and pass inspection.",
    )

    # 9. Bottle/Textile stain
    b9 = _make_container_surface(301)
    box9 = _add_stain(b9, 255, 165, 42, 32, seed=901)
    register(
        "bottle_stain_01.png",
        "Polymer Container Wall — Lubricant Residue Stain",
        "textile_bottle",
        b9,
        [{"defect_class": "stain", "bbox_xyxy": box9}],
        "critical",
        "reject",
        "Is this residue acceptable for food-contact packaging?",
        "Localized surface stain in the center region caused by lubricant mist drip or incomplete ultrasonic wash cycle; exceeds contamination tolerance for food-contact containers and requires reject.",
    )

    # 10. Bottle/Glass crack
    b10 = _make_container_surface(302)
    box10 = _add_crack(b10, [(210, 78), (232, 128), (222, 174), (248, 224)])
    register(
        "bottle_crack_01.png",
        "Glass Vessel — Vertical Wall Fracture Crack",
        "textile_bottle",
        b10,
        [{"defect_class": "crack", "bbox_xyxy": box10}],
        "critical",
        "reject",
        "Evaluate pressure containment safety for this glass container.",
        "Localized glass wall crack in the center region indicating thermal shock or impact stress; always_critical pressure containment failure requiring immediate reject.",
    )

    manifest = {
        "dataset": "VisiLang-QA Synthetic Industrial Benchmark v1.0",
        "image_size": [WIDTH, HEIGHT],
        "classes": list(CLASS_TO_ID.keys()),
        "samples": manifest_samples,
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = generate_dataset()
    print(f"Generated {len(result['samples'])} annotated industrial samples in data/samples/")
