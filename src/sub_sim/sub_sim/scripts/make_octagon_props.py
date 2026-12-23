#!/usr/bin/env python3
"""Makes the octagon's 2026 objects and the pictures in its baskets, in data/tasks/octagon_task.

    python src/sub_sim/sub_sim/scripts/make_octagon_props.py

The sizes and names are the game file's: run it again when they change. The pictures are Microsoft's
Fluent emoji (data/tasks/LICENSE-fluentui-emoji), fetched from GitHub. Needs numpy, Pillow and an
environment with sub_description.
"""

import io
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sub_description.game import load_game

OUT = Path(__file__).parents[1] / "data" / "tasks" / "octagon_task"
EMOJI = "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/{}/3D/{}_3d.png"
FILES = {
    "nut_bolt": ("Nut%20and%20bolt", "nut_and_bolt"),
    "plug": ("Electric%20plug", "electric_plug"),
    "pill": ("Pill", "pill"),
    "bandage": ("Adhesive%20bandage", "adhesive_bandage"),
    "warning": ("Warning", "warning"),
    "helmet": ("Rescue%20workers%20helmet", "rescue_workers_helmet"),
}
WEIGHT = 0.02  # [kg] in water: they stay put, and the vehicle hardly feels one
SIDE = 512  # [px] of a picture; below it, SWATCH rows of the black of an object's sides
SWATCH = 32
BLACK = (0.5, SWATCH / 2 / (SIDE + SWATCH))  # its texture coordinates

SCN = """<?xml version="1.0"?>
<scenario>
  <looks>
    <look name="{name}" gray="1.0" roughness="0.4" texture="tasks/octagon_task/{name}/{name}.png" />
  </looks>

  <dynamic name="{name}" type="model" physics="submerged" buoyant="true">
    <physical>
      <mesh filename="tasks/octagon_task/{name}/{name}_collision.obj" scale="1.0" convex="true" />
      <origin xyz="0 0 0" rpy="0 0 0" />
    </physical>
    <visual>
      <mesh filename="tasks/octagon_task/{name}/{name}.obj" scale="1.0" />
      <origin xyz="0 0 0" rpy="0 0 0" />
    </visual>

    <material name="plastic" />
    <!-- 20 g more than it displaces -->
    <mass value="{mass:.4f}" />
    <look name="{name}" />

    <!-- Its middle, for sim_grabber, sim_perception and sim_referee -->
    <sensor name="odometry" rate="10.0" type="odometry">
      <origin xyz="0 0 0" rpy="0 0 0" />
      <ros_publisher topic="/sim/objects/{name}/odometry" />
    </sensor>

    <world_transform xyz="$(arg x) $(arg y) $(arg z)" rpy="$(arg roll) $(arg pitch) $(arg yaw)" />
  </dynamic>
</scenario>
"""


class Mesh:
    """Flat faces in the simulator's axes (z down), seen from where their corners go
    counterclockwise."""

    def __init__(self, name: str):
        self.name = name
        self.lines: list[str] = []
        self.faces: list[str] = []
        self.count = 0

    def face(self, corners, uvs) -> None:
        corners = np.asarray(corners, dtype=float)
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        normal /= np.linalg.norm(normal)
        self.lines += ["v {:.6f} {:.6f} {:.6f}".format(*c) for c in corners]
        self.lines += ["vt {:.6f} {:.6f}".format(*uv) for uv in uvs]
        self.lines += ["vn {:.6f} {:.6f} {:.6f}".format(*(normal + 0.0))] * len(corners)
        first = self.count + 1
        self.count += len(corners)
        self.faces.append("f " + " ".join(f"{i}/{i}/{i}" for i in range(first, self.count + 1)))

    def save(self, path: Path, comment: str) -> None:
        head = [f"# {comment}", f"mtllib {self.name}.mtl", f"o {self.name}", f"usemtl {self.name}"]
        path.write_text("\n".join([*head, *self.lines, *self.faces]) + "\n")


def save_material(folder: Path, name: str) -> None:
    text = f"newmtl {name}\nKd 1.000000 1.000000 1.000000\nmap_Kd {name}.png\n"
    (folder / f"{name}.mtl").write_text(text)


def picture(art: str, size: tuple[int, int], fraction: float) -> Image.Image:
    """The art in the middle of a white sheet, its longer side `fraction` of the sheet's shorter
    one."""
    with urllib.request.urlopen(EMOJI.format(*FILES[art]), timeout=30) as reply:
        emoji = Image.open(io.BytesIO(reply.read())).convert("RGBA")
    emoji = emoji.crop(emoji.getchannel("A").getbbox())
    scale = fraction * min(size) / max(emoji.size)
    emoji = emoji.resize([round(scale * s) for s in emoji.size], Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", size, "white")
    corner = [(s - e) // 2 for s, e in zip(size, emoji.size, strict=True)]
    sheet.paste(emoji, corner, emoji)
    return sheet


def outline(shape: str, side: float, corners: int) -> list[tuple[float, float]]:
    """Of a jar or a box, seen from above, from ahead (x) round to the right (y)."""
    if shape == "box":
        return [(side / 2 * x, side / 2 * y) for x, y in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    turns = [math.tau * i / corners for i in range(corners)]
    return [(side / 2 * math.cos(a), side / 2 * math.sin(a)) for a in turns]


def solid(name: str, shape: str, side: float, height: float, corners: int) -> Mesh:
    """x is the way up the picture on its top is. Its middle is the origin."""
    mesh, around = Mesh(name), outline(shape, side, corners)
    share = SIDE / (SIDE + SWATCH)
    top = [(x, y, -height / 2) for x, y in around]
    bottom = [(x, y, height / 2) for x, y in around]
    mesh.face(top[::-1], [(0.5 + y / side, 1 - share * (0.5 - x / side)) for x, y in around[::-1]])
    mesh.face(bottom, [BLACK] * len(bottom))
    for i in range(len(around)):
        j = (i + 1) % len(around)
        mesh.face([top[i], top[j], bottom[j], bottom[i]], [BLACK] * 4)
    return mesh


def make_object(name: str, shape: str, side: float, height: float) -> None:
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    texture = Image.new("RGB", (SIDE, SIDE + SWATCH), (18, 18, 20))
    texture.paste(picture(name, (SIDE, SIDE), 0.62 if shape == "jar" else 0.72))
    border = [4, 4, SIDE - 5, SIDE - 5]
    draw = ImageDraw.Draw(texture)
    (draw.ellipse if shape == "jar" else draw.rectangle)(border, outline=(18, 18, 20), width=14)
    texture.save(folder / f"{name}.png", optimize=True)
    save_material(folder, name)
    note = f"{name}: {shape}, textured by {name}.png (scripts/make_octagon_props.py)"
    solid(name, shape, side, height, 32).save(folder / f"{name}.obj", note)
    solid(name, shape, side, height, 16).save(folder / f"{name}_collision.obj", note)
    around = np.array(outline(shape, side, 16))
    x, y = around.T
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    mass = 1000.0 * area * height + WEIGHT
    (folder / f"{name}.scn").write_text(SCN.format(name=name, mass=mass))


def make_basket_pictures(table: dict) -> None:
    """Sheets on the baskets' floors (table.obj's: 0.182 x 0.265 m at 0.707 m, 1 cm right of the
    middle)."""
    name, folder = "basket_pictures", OUT / "table"
    across, along, height, right = 0.26, 0.178, 0.7085, 0.0098
    size = (SIDE, round(SIDE * along / across))
    texture = Image.new("RGB", (2 * size[0], size[1]))
    mesh = Mesh(name)
    for i, (art, side) in enumerate(zip(table["basket_order"], (1, -1), strict=True)):
        texture.paste(picture(art, size, 0.85), (i * size[0], 0))
        x, y = side * table["baskets"]["x"], right
        corners = [
            (x + sx * along / 2, y + sy * across / 2, -height)
            for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        ]
        mesh.face(corners, [((i + u) / 2, v) for u, v in ((1, 1), (0, 1), (0, 0), (1, 0))])
    texture.save(folder / f"{name}.png", optimize=True)
    save_material(folder, name)
    mesh.save(folder / f"{name}.obj", f"{name}: the sheets in the baskets, up being the table's x")


def main():
    table = load_game().props["table"]
    for name, shape in table["object_shapes"].items():
        size = table["objects"][shape]
        make_object(name, shape, size.get("diameter") or size["side"], size["height"])
    make_basket_pictures(table)


if __name__ == "__main__":
    main()
