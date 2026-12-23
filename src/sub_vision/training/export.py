# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ultralytics==8.4.254", "torch", "torchvision", "numpy", "pyyaml", "opencv-python-headless",
#   "onnx", "onnxruntime", "onnxslim",
# ]
# [tool.uv]
# override-dependencies = ["opencv-python; python_version < '3'"]  # needs a screen's libraries
# ///
"""Makes the vehicle's files from a trained YOLO26 pose network:

    uv run export.py runs/everything/best.pt --pictures sets/pool-may

<name>.onnx and <name>.fp16.onnx, which sub_vision's benchmark times beside it, take the camera's
picture as it is, letterboxed: uint8, RGB, channels last. They give `detections`,
[1, 100, 6 + 3 * keypoints]: corners, score, class and x, y, score of every keypoint in the input's
pixels, best first and with nothing left to suppress; and `sigmas`, [1, 100, keypoints, 2], how far
off the network expects x and y of each to be, which sub_vision does not use yet. Both are loaded as
sub_vision will and compared with PyTorch on some of the pictures. <name>.yaml has the entry for
sub_vision's models.yaml, and is one for evaluate.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import textwrap
from pathlib import Path

import cv2
import dataset
import numpy as np
import sources  # noqa: F401
import yaml

from sub_vision.detection import KEYPOINTS, LABELS
from sub_vision.detector import CPU_PROVIDER, Class, Detector, Runner, letterbox

MOST = 100  # finds in a picture
FEWEST = 10  # finds are compared in every picture, whatever they score
# From which score on the files' finds are compared with PyTorch's, and how far off they may be:
# boxes, keypoints and sigmas [px of the input], scores. In half precision those that nobody would
# believe are far off, and prove nothing
TOLERANCES = {"": (0.05, 0.1, 0.1, 0.1, 0.005), ".fp16": (0.2, 1.0, 1.0, 1.0, 0.02)}
# Metres around a prop that a closer look should show, and how much it may magnify: to start from
SPANS = {"gate": 7.0, "slalom_*": 3.6, "torpedo_board": 4.0, "octagon": 4.0, "path_*": 3.0}
ZOOM = 1.5


def with_sigmas(torch, Detect, Pose26) -> None:
    """Ultralytics' head learns how far off it expects each keypoint to be, but says so only while
    training. This keeps it, as more channels after the keypoints."""
    fuse, inference = Pose26.fuse, Pose26._inference

    def forward_head(self, x, box_head, cls_head, pose_head, kpts_head, kpts_sigma_head):
        found = Detect.forward_head(self, x, box_head, cls_head)
        if pose_head is not None:
            batch, seen = x[0].shape[0], [pose_head[i](x[i]) for i in range(self.nl)]
            for name, head, rows in (
                ("kpts", kpts_head, self.nk),
                ("kpts_sigma", kpts_sigma_head, self.nk_sigma),
            ):
                parts = [head[i](seen[i]).view(batch, rows, -1) for i in range(self.nl)]
                found[name] = torch.cat(parts, 2)
        return found

    def fuse_but_keep(self):
        name = "one2one_cv4_sigma" if self.end2end else "cv4_sigma"
        head = getattr(self, name)
        fuse(self)
        setattr(self, name, head)

    def infer(self, x):
        return torch.cat([inference(self, x), x["kpts_sigma"].sigmoid() * self.strides], 1)

    Pose26.forward_head, Pose26.fuse, Pose26._inference = forward_head, fuse_but_keep, infer


def finish(onnx, file: Path, keypoints: int, about: dict[str, str]):
    """The exported graph with its preparations of the picture in front and its outputs apart."""
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(file)
    graph = model.graph
    [old], [out] = graph.input, graph.output
    *_, height, width = (d.dim_value for d in old.type.tensor_type.shape.dim)
    finds = out.type.tensor_type.shape.dim[1].dim_value
    row = 6 + 3 * keypoints
    for i, node in enumerate(
        (
            helper.make_node("Transpose", ["image"], ["planes"], perm=[0, 3, 1, 2]),
            helper.make_node("Cast", ["planes"], ["numbers"], to=TensorProto.FLOAT),
            helper.make_node("Div", ["numbers", "white"], [old.name]),
        )
    ):
        graph.node.insert(i, node)
    graph.node.append(
        helper.make_node("Split", [out.name, "parts"], ["detections", "rest"], axis=2)
    )
    graph.node.append(helper.make_node("Reshape", ["rest", "by_keypoint"], ["sigmas"]))
    for name, value in (
        ("white", np.array(255.0, np.float32)),
        ("parts", np.array([row, 2 * keypoints])),
        ("by_keypoint", np.array([1, finds, keypoints, 2])),
    ):
        graph.initializer.append(numpy_helper.from_array(value, name))
    describe = helper.make_tensor_value_info
    del graph.input[:], graph.output[:]
    graph.input.append(describe("image", TensorProto.UINT8, [1, height, width, 3]))
    graph.output.append(describe("detections", TensorProto.FLOAT, [1, finds, row]))
    graph.output.append(describe("sigmas", TensorProto.FLOAT, [1, finds, keypoints, 2]))
    del model.metadata_props[:]
    helper.set_model_props(model, about)
    onnx.checker.check_model(model, full_check=True)
    return model


def entry(file: str, names: list[str], threshold: float) -> str:
    """For sub_vision's models.yaml."""
    network = {
        "file": file,
        "cameras": ["front", "down"],
        "keypoints": True,
        "classes": [[name, name if name in LABELS else None, threshold] for name in names],
        "spans": SPANS,
        "zoom": ZOOM,
    }
    text = yaml.safe_dump([network], sort_keys=False, default_flow_style=None, width=100)
    return textwrap.indent(text.replace("\n  - ", "\n    - "), "  ")


def differences(
    wanted: np.ndarray, got: np.ndarray, count: int, least: float, fewest: int = 0
) -> list[np.ndarray]:
    """How far apart the boxes, seen keypoints, their sigmas and the scores of the same finds are,
    of those that score ``least`` and the ``fewest`` best. Rows, best first, are corners, score,
    class, ``count`` keypoints and their sigmas."""
    wanted = wanted[(wanted[:, 4] > least) | (np.arange(len(wanted)) < fewest)]
    apart = np.abs(got[None, :, :4] - wanted[:, None, :4]).max(axis=2)
    apart += 1e3 * (got[None, :, 5] != wanted[:, None, 5])
    apart += 1e3 * np.abs(got[None, :, 4] - wanted[:, None, 4])
    # Of finds that nobody believes, others may be among the best hundred
    there = (wanted[:, 4] > least) | (apart.min(axis=1) < 10.0)
    wanted, apart = wanted[there], apart[there]
    off = np.abs(got[apart.argmin(axis=1)] - wanted)
    ends = 6, 6 + 3 * count
    seen = wanted[:, slice(*ends)].reshape(-1, count, 3)[..., 2] > 0.5
    keypoints = off[:, slice(*ends)].reshape(-1, count, 3)[..., :2].max(axis=2)
    sigmas = off[:, ends[1] :].reshape(-1, count, 2).max(axis=2)
    return [off[:, :4].max(axis=1), keypoints[seen], sigmas[seen], off[:, 4]]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("weights", type=Path)
    add("--pictures", type=Path, metavar="SET", help="to compare on; without, nothing is compared")
    add("--count", type=int, default=50, help="of pictures to compare on")
    add("--size", type=int, nargs=2, default=dataset.INPUT[::-1], metavar=("HEIGHT", "WIDTH"))
    add("--name", help="of the files, instead of the weights'")
    add("--out", type=Path, help="folder for them, instead of the weights'")
    add("--threshold", type=float, default=0.5, help="to believe a score from, in the entry")
    args = parser.parse_args(argv)

    os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.mkdtemp(prefix="ultralytics-"))
    import onnx
    import torch
    from onnxruntime import InferenceSession
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel
    from ultralytics import YOLO, settings
    from ultralytics.nn.modules.head import Detect, Pose26

    settings.update({"sync": False})
    with_sigmas(torch, Detect, Pose26)
    trained = YOLO(args.weights)
    head = trained.model.model[-1]
    if not isinstance(head, Pose26) or head.kpt_shape[1] != 3:
        raise SystemExit(f"{args.weights} is not a YOLO26 pose network with scored keypoints")
    names, keypoints = [trained.names[i] for i in range(len(trained.names))], head.kpt_shape[0]
    if unknown := set(names) - set(LABELS):
        print(f"WARNING: sub_vision will ignore {', '.join(sorted(unknown))}", file=sys.stderr)

    size = tuple(args.size)
    exported = Path(
        trained.export(format="onnx", imgsz=size, nms=False, max_det=MOST, opset=18, device="cpu")
    )
    about = {p.key: p.value for p in onnx.load(exported, load_external_data=False).metadata_props}
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    about |= {f"thalassic_{k}": str(v) for k, v in checkpoint.get("thalassic", {}).items()}
    about["description"] = "sub_vision's pose network"  # Ultralytics' has the training folder in it
    # Its keypoints are detection.py's, as train.py wrote its data from that
    ours = {i: KEYPOINTS.get(name, ()) for i, name in enumerate(names)}
    about["kpt_names"] = str(
        {i: [*some, *["unused"] * (keypoints - len(some))] for i, some in ours.items()}
    )
    whole = finish(onnx, exported, keypoints, about)
    exported.unlink()
    out, name = args.out or args.weights.parent, args.name or args.weights.stem
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(whole, out / f"{name}.onnx")
    smaller = OnnxModel(convert_float_to_float16(whole, keep_io_types=True))
    smaller.topological_sort()  # it adds its casts at the end
    onnx.checker.check_model(smaller.model, full_check=True)
    onnx.save(smaller.model, out / f"{name}.fp16.onnx")

    frames = dataset.read(args.pictures)[0] if args.pictures else []
    some = np.linspace(0, len(frames) - 1, min(args.count, len(frames))).astype(int)
    pictures = []
    for i in some:
        image, *_ = letterbox(cv2.imread(str(args.pictures / frames[i].image)), size[::-1])
        pictures.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[None])
    network = YOLO(args.weights).model.float().eval()
    network.end2end = True
    network.fuse()
    network.model[-1].max_det = MOST
    with torch.inference_mode():
        planes = (torch.from_numpy(p).permute(0, 3, 1, 2).float() / 255.0 for p in pictures)
        wanted = [network(p)[0][0].numpy() for p in planes]

    failed = False
    classes = [Class(name, name if name in LABELS else None, args.threshold) for name in names]
    for suffix, (least, *most) in TOLERANCES.items():
        file = out / f"{name}{suffix}.onnx"
        Detector(Runner(str(file), CPU_PROVIDER, ()), classes, keypoints=True)
        print(f"{file}: {file.stat().st_size / 1e6:.1f} MB, sub_vision takes it")
        if not pictures:
            continue
        session = InferenceSession(str(file), providers=[CPU_PROVIDER])
        each = []
        for picture, rows in zip(pictures, wanted, strict=True):
            finds, sigmas = (
                x[0] for x in session.run(["detections", "sigmas"], {"image": picture})
            )
            got = np.hstack([finds, sigmas.reshape(len(finds), -1)])
            each.append(differences(rows, got, keypoints, least, 0 if suffix else FEWEST))
        off = [np.concatenate(some) for some in zip(*each, strict=True)]
        if not len(off[0]):
            print(f"  not compared: no find in {len(pictures)} pictures scores {least} or more")
            continue
        worst = [float(x.max(initial=0.0)) for x in off]
        fine = all(w <= m for w, m in zip(worst, most, strict=True))
        failed |= not fine and not suffix
        boxes, points, sigmas, scores = worst
        print(
            f"  off PyTorch by at most {boxes:.3f} px in boxes, {points:.3f} px in keypoints, "
            f"{sigmas:.3f} px in sigmas and {scores:.4f} in scores of {len(off[0])} finds in "
            f"{len(pictures)} pictures: {'fine' if fine else 'TOO MUCH, do not use it'}"
        )
    lines = entry(f"{name}.onnx", names, args.threshold)
    (out / f"{name}.yaml").write_text(f"networks:\n{lines}providers: {{}}\n")
    print("\nFor sub_vision/config/models.yaml, in place of the networks that it replaces:\n")
    print(lines)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
