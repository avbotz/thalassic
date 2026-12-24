"""models.yaml, and what a network does when it fails."""

import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sub_description.game import load_game
from sub_vision import detector, models
from sub_vision.detector import CPU_PROVIDER, Class, Picture
from sub_vision.models import REOPEN_AFTER, Config, Network, Spec
from sub_vision.schedule import Schedule

PACKAGE = Path(__file__).resolve().parents[1]
SHIPPED = PACKAGE / "config" / "models.yaml"
WEIGHTS = PACKAGE.parents[2] / "weights"
CUDA = "CUDAExecutionProvider"
PICTURE = Picture(np.zeros((48, 64, 3), dtype=np.uint8))
SPEC = Spec("fire.onnx", ("down",), (Class("fire", "fire", 0.5),))


def test_the_shipped_networks_have_weights_and_name_props_of_the_game():
    config = Config.load(SHIPPED)
    manifest = tomllib.loads((WEIGHTS / "manifest.toml").read_text())
    assert {spec.file for spec in config.networks} <= set(manifest)
    networks = [SimpleNamespace(name=s.file, spec=s, cost=0.01) for s in config.networks]
    Schedule(networks, load_game())
    in_view = {c: {n.spec.file for n in networks if c in n.spec.cameras} for c in models.CAMERAS}
    assert in_view["front"] and in_view["down"]


@pytest.mark.parametrize("spec", Config.load(SHIPPED).networks, ids=lambda spec: spec.file)
def test_a_released_network_is_what_its_entry_says(monkeypatch, spec):
    """A class of another name is refused, but first on the vehicle, which then has no vision."""
    if not (WEIGHTS / spec.file).is_file():
        pytest.skip("not here: pixi run fetch-weights")
    monkeypatch.setattr(models, "WARM_UP_RUNS", 1)
    network = Network(spec, WEIGHTS, "cpu", {}, lambda _: None)
    try:
        assert network.provider and network.infer(PICTURE) == []
    finally:
        network.close()


ENTRY = {"file": "a.onnx", "cameras": ["front"], "classes": [["fire", "fire", 0.5]]}


@pytest.mark.parametrize(
    "change, says",
    [
        ({"cameras": ["back"]}, "cameras must be among"),
        ({"cameras": []}, "cameras must be among"),
        ({"classes": [["fire", "flame", 0.5]]}, "no such labels: ['flame']"),
        ({"classes": [["fire", None, 0.5]]}, "every class is ignored"),
        ({"classes": [["fire", "fire", 1.5]]}, "fire's threshold 1.5"),
        ({"classes": [["fire", "fire"]]}, "threshold"),
        ({"classes": [["fire", "fire", 0.5, 12]]}, "fire cannot be 12 times its box"),
        ({"spans": {"gate": 0.0}}, "spans must be positive"),
        ({"zoom": 0.5}, "zoom"),
        ({"colour": "red"}, "colour"),
    ],
)
def test_a_wrong_entry_is_refused_by_name(tmp_path, change, says):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"networks": [{**ENTRY, **change}], "providers": {}}))
    with pytest.raises(ValueError) as error:
        Config.load(path)
    assert says in str(error.value) and str(path) in str(error.value)


def test_provider_options_are_strings_and_their_providers_known(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"networks": [ENTRY], "providers": {CUDA: {"prefer_nhwc": 1}}}))
    assert Config.load(path).providers == {CUDA: {"prefer_nhwc": "1"}}
    path.write_text(yaml.safe_dump({"networks": [ENTRY, ENTRY], "providers": {}}))
    with pytest.raises(ValueError, match="listed twice"):
        Config.load(path)
    path.write_text(yaml.safe_dump({"networks": [ENTRY], "providers": {"CUDA": {}}}))
    with pytest.raises(ValueError, match="providers must be among"):
        Config.load(path)


class Computer:
    """``gpu`` says whether there is one that opens a session, ``fault`` whether it fails to run it,
    and ``hopeless`` that the CPU does, too."""

    def __init__(self, monkeypatch, gpu=True, left_to_cpu=()):
        self.gpu, self.fault, self.hopeless = gpu, False, False
        self.left_to_cpu = Counter(left_to_cpu)
        self.opened = []
        monkeypatch.setattr(detector, "open_runner", self.open_runner)
        monkeypatch.setattr(detector, "Detector", self.detector)
        monkeypatch.setattr(models, "WARM_UP_RUNS", 2)

    def open_runner(self, _path, device, _shape, log, _options):
        if device == "gpu" and not self.gpu:
            raise RuntimeError("no GPU can run it")
        if device == "auto" and not self.gpu:
            log("running it on the CPU: CUDA did not start")
        on_gpu = device != "cpu" and self.gpu
        self.opened.append("gpu" if on_gpu else "cpu")
        return SimpleNamespace(
            provider=CUDA if on_gpu else CPU_PROVIDER,
            name=self.opened[-1],
            on_cpu=self.left_to_cpu if on_gpu else Counter(),
            close=lambda: None,
        )

    def detector(self, runner, _classes, _keypoints):
        def infer(_picture):
            if self.hopeless or (runner.provider == CUDA and self.fault):
                raise RuntimeError("CUDA error 999")
            return []

        return SimpleNamespace(input_size=(64, 48), infer=infer)


def fail(network, times):
    for _ in range(times):
        with pytest.raises(RuntimeError, match="999"):
            network.infer(PICTURE)


def open_network(device):
    return Network(SPEC, Path("weights"), device, {}, lambda _: None)


def test_a_network_that_keeps_failing_is_opened_again(monkeypatch):
    computer = Computer(monkeypatch)
    network = open_network("auto")
    computer.fault = True
    fail(network, REOPEN_AFTER - 1)
    assert computer.opened == ["gpu"] and network.error == "CUDA error 999"
    computer.fault = False
    network.infer(PICTURE)  # one good frame: it starts counting again
    assert not network.error
    computer.fault = True
    fail(network, REOPEN_AFTER - 1)
    assert computer.opened == ["gpu"]


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_a_gpu_that_opens_but_fails_again_gives_way_to_the_cpu(monkeypatch, device):
    computer = Computer(monkeypatch)
    # Opening warms up, which a GPU that is broken for good would not get through
    monkeypatch.setattr(models, "WARM_UP_RUNS", 0)
    monkeypatch.setattr(models.np, "median", lambda _: 0.1)
    network = open_network(device)
    assert network.provider == "gpu" and not network.degraded
    computer.fault = True
    fail(network, 2 * REOPEN_AFTER)
    assert computer.opened == ["gpu", "gpu", "cpu"]
    assert network.infer(PICTURE) == []
    assert network.degraded and "CUDA error 999" in network.problem
    assert network.failures == 2 * REOPEN_AFTER


def test_a_network_that_nothing_helps_is_not_opened_all_the_time(monkeypatch):
    """Every time takes seconds from the others."""
    computer = Computer(monkeypatch)
    monkeypatch.setattr(models, "WARM_UP_RUNS", 0)
    monkeypatch.setattr(models.np, "median", lambda _: 0.1)
    network = open_network("auto")
    computer.hopeless = True
    fail(network, 32 * REOPEN_AFTER)
    assert computer.opened == ["gpu", "gpu", *["cpu"] * 5]  # after 5, 10, 20, 40, 80 and 160
    computer.hopeless = False
    assert network.infer(PICTURE) == [] and not network.error
    computer.hopeless = True
    fail(network, REOPEN_AFTER)
    assert len(computer.opened) == 8


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_a_gpu_that_opens_but_never_runs_again_gives_way_to_the_cpu(monkeypatch, device):
    computer = Computer(monkeypatch)
    network = open_network(device)
    computer.fault = True
    fail(network, REOPEN_AFTER)
    assert computer.opened == ["gpu", "gpu", "cpu"]
    assert network.infer(PICTURE) == [] and network.degraded


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_a_gpu_that_opens_but_never_runs_leaves_the_cpu(monkeypatch, device):
    computer = Computer(monkeypatch)
    computer.fault = True
    network = open_network(device)
    assert computer.opened == ["gpu", "cpu"] and "CUDA error 999" in network.problem
    assert network.infer(PICTURE) == [] and network.degraded == (device == "gpu")


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_a_gpu_that_is_gone_gives_way_to_the_cpu_at_once(monkeypatch, device):
    computer = Computer(monkeypatch)
    network = open_network(device)
    computer.fault, computer.gpu = True, False
    fail(network, REOPEN_AFTER)
    assert network.infer(PICTURE) == [] and network.degraded and network.problem


def test_a_gpu_asked_for_but_missing_leaves_the_cpu_and_says_so(monkeypatch):
    Computer(monkeypatch, gpu=False)
    network = open_network("gpu")
    assert network.provider == "cpu" and network.degraded and "no GPU" in network.problem
    network = open_network("auto")
    assert network.provider == "cpu" and not network.degraded and "CUDA" in network.problem
    network = open_network("cpu")
    assert not network.degraded and not network.problem


def test_operators_left_to_the_cpu_are_a_problem_but_no_loss(monkeypatch):
    Computer(monkeypatch, left_to_cpu=["TopK", "TopK", "Mod"])
    network = open_network("gpu")
    assert network.problem == "3 operators are left to the CPU: 2 TopK, 1 Mod"
    assert not network.degraded


def test_the_cost_is_known_before_the_first_frame(monkeypatch):
    Computer(monkeypatch)
    assert open_network("cpu").cost > 0.0


@pytest.mark.parametrize("names", ["['fire']", "fire", "{0: 'fire'", "7", "{}"])
def test_metadata_that_makes_no_sense_names_the_file(monkeypatch, names):
    def open_runner(*_):
        return SimpleNamespace(
            metadata={"names": names}, input_shape=(1, 3, 64, 64), on_cpu=Counter()
        )

    monkeypatch.setattr(detector, "open_runner", open_runner)
    with pytest.raises(ValueError, match=r"fire\.onnx is not what models\.yaml says"):
        open_network("cpu")


def test_a_missing_file_and_another_model_are_different_errors(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match=r"fire\.onnx"):
        Network(SPEC, tmp_path, "auto", {}, print)
    Computer(monkeypatch)

    def another(*_):
        raise ValueError("its classes are ['flame'], not ['fire']")

    monkeypatch.setattr(detector, "Detector", another)
    with pytest.raises(ValueError, match=r"fire\.onnx is not what models\.yaml says: its classes"):
        open_network("cpu")
