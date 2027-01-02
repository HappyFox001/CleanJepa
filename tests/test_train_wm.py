"""recipes/train_wm.py: resume, protocol checks, validation, provenance."""

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import (
    TINY_TRAIN_ARGS,
    _FakeCompiled,
    _load_recipe,
    _NormalizedDataset,
    _placeholder_data,
    _toy_args,
    _toy_episodes,
    _train,
    _write_square_h5,
)

from cleanjepa import (
    JEPAWorldModel,
    SIGReg,
    VICReg,
    file_fingerprint,
    from_pretrained,
    gpu_normalize_pixels,
    make_adamw,
)
from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    export_world_model,
    export_world_model_safetensors,
    load_world_model,
)
from cleanjepa.configs import WorldModelConfig, load_config, save_config, to_dict
from cleanjepa.configs.wm import (
    DEFAULT_REG_WEIGHT,
    PRESETS,
    WM_LEGACY_FIELDS,
    legacy_args,
)


def test_train_resume_compiled_and_save_action_stats(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    monkeypatch.setattr(train_wm, "maybe_compile", lambda module, mode: _FakeCompiled(module))
    common = ["--data", _placeholder_data(tmp_path), "--compile", "default", "--save-dir", str(tmp_path)]

    _train(monkeypatch, train_wm, *common, "--epochs", "2")
    first = tmp_path / "epoch_01.pt"
    _train(monkeypatch, train_wm, *common, "--epochs", "2", "--resume", str(first))

    ckpt = torch.load(tmp_path / "epoch_02.pt", map_location="cpu")
    assert ckpt["epoch"] == 2 and ckpt["format"] == CHECKPOINT_FORMAT
    assert not any("_orig_mod" in key for key in ckpt["model"])
    _, _, stats = load_world_model(str(first), torch.device("cpu"))
    assert torch.equal(stats["mean"], _NormalizedDataset.act_mean)
    assert torch.equal(stats["std"], _NormalizedDataset.act_std)

    # A checkpoint from a newer, unknown format is refused rather than misread.
    ckpt["format"] = "cleanjepa.wm/v999"
    torch.save(ckpt, tmp_path / "future.pt")
    with pytest.raises(SystemExit, match="Unsupported checkpoint format 'cleanjepa.wm/v999'"):
        _train(monkeypatch, train_wm, *common, "--epochs", "3", "--resume", str(tmp_path / "future.pt"))


@pytest.mark.parametrize("num_workers", ["0", "1"])
def test_resume_matches_uninterrupted_run(monkeypatch, tmp_path, num_workers):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = ["--data", _placeholder_data(tmp_path), "--epochs", "3", "--num-workers", num_workers]
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))
    # Resume at epoch 3: by then persistent workers have already been reused in the full run.
    resume = ["--resume", str(tmp_path / "full" / "epoch_02.pt"), "--save-dir", str(tmp_path / "resumed")]
    _train(monkeypatch, train_wm, *common, *resume)

    full, resumed = (torch.load(tmp_path / d / "epoch_03.pt", map_location="cpu")["model"] for d in ("full", "resumed"))
    assert all(torch.equal(full[k], resumed[k]) for k in full)


def test_safetensors_export_matches_the_checkpoint(monkeypatch, tmp_path):
    from safetensors.torch import load_file

    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path / "run"))
    source = tmp_path / "run" / "epoch_01.pt"
    export = tmp_path / "export"
    export_world_model_safetensors(source, export)

    config = json.loads((export / "config.json").read_text())
    assert config["format"] == CHECKPOINT_FORMAT
    assert config["args_resolved"] is True
    tensors = load_file(export / "model.safetensors")
    trained = torch.load(source, map_location="cpu")["model"]
    assert set(tensors) == set(trained)
    assert all(torch.equal(tensors[key], trained[key]) for key in tensors)
    assert all(list(tensors[key].shape) == config["tensors"][key] for key in tensors)
    # The config alone rebuilds the architecture: the exported weights load strictly into it.
    rebuilt = build_world_model(config["args"], config["tensors"]["action_encoder.net.0.weight"][1])
    rebuilt.load_state_dict(tensors)
    loaded, _, _ = load_world_model(source)
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in rebuilt.state_dict().items())


_PLUGIN = """
from cleanjepa.models import ViTEncoder, register_encoder


class PluginEncoder(ViTEncoder):
    pass


register_encoder("plugin-test", lambda c: PluginEncoder(
    img_size=int(c["img_size"]), patch_size=int(c["patch_size"]), embed_dim=int(c["embed_dim"]),
    depth=int(c["enc_depth"]), heads=int(c["enc_heads"]),
))
"""

_LOAD_IN_FRESH_PROCESS = """
import sys
from cleanjepa import import_encoder_modules
from cleanjepa.checkpoint import load_world_model
try:
    load_world_model(sys.argv[1])
except ValueError as error:
    print("REFUSED:", error)
import_encoder_modules(["cleanjepa_plugin_test"])
model, cfg, _ = load_world_model(sys.argv[1])
print("LOADED:", type(model.encoder).__name__, cfg["encoder"])
"""


def test_custom_encoder_checkpoint_loads_in_a_fresh_process(monkeypatch, tmp_path):
    from cleanjepa.models.encoders import ENCODERS

    (tmp_path / "cleanjepa_plugin_test.py").write_text(_PLUGIN)
    monkeypatch.syspath_prepend(str(tmp_path))
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    run = tmp_path / "run"
    try:
        _train(
            monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1",
            "--encoder", "plugin-test", "--encoder-module", "cleanjepa_plugin_test", "--save-dir", str(run),
        )  # fmt: skip
        model, cfg, _ = load_world_model(str(run / "epoch_01.pt"))
        assert type(model.encoder).__name__ == "PluginEncoder"
        assert cfg["encoder"] == "plugin-test" and cfg["encoder_module"] == ["cleanjepa_plugin_test"]
    finally:
        ENCODERS.pop("plugin-test", None)
        sys.modules.pop("cleanjepa_plugin_test", None)

    # Training and evaluation run in separate processes, where an in-process registration is gone:
    # the checkpoint alone does not import the plugin, and its error names the flag that does.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    cmd = [sys.executable, "-c", _LOAD_IN_FRESH_PROCESS, str(run / "epoch_01.pt")]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "REFUSED: Unknown encoder 'plugin-test'" in out.stdout
    assert "--encoder-module cleanjepa_plugin_test" in out.stdout
    assert "LOADED: PluginEncoder plugin-test" in out.stdout


def test_resume_refuses_an_inference_only_export(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = ["--data", _placeholder_data(tmp_path), "--epochs", "3"]
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))
    middle, export = tmp_path / "full" / "epoch_02.pt", tmp_path / "export.pt"
    export_world_model(middle, export)

    # The export still serves inference with the training weights.
    model, _, _ = load_world_model(str(export), torch.device("cpu"))
    trained = torch.load(middle, map_location="cpu")["model"]
    assert all(torch.equal(v, trained[k]) for k, v in model.state_dict().items())

    # It keeps epoch and global_step but no optimizer state, so --resume refuses it before any output.
    resumed = tmp_path / "resumed"
    with pytest.raises(SystemExit, match="no optimizer state"):
        _train(monkeypatch, train_wm, *common, "--resume", str(export), "--save-dir", str(resumed))
    assert not resumed.exists()

    # The training checkpoint it came from still resumes exactly.
    _train(monkeypatch, train_wm, *common, "--resume", str(middle), "--save-dir", str(resumed))
    full, again = (torch.load(d / "epoch_03.pt", map_location="cpu")["model"] for d in (tmp_path / "full", resumed))
    assert all(torch.equal(full[k], again[k]) for k in full)


@pytest.mark.parametrize(
    "changed",
    [["--factorized"], ["--lr", "0.01"], ["--epochs", "3"], ["--seed", "1"], ["--sigreg-quadrature", "hermite"],
     ["--val-group-key", "pos"]],
)
def test_resume_rejects_changed_experiment(monkeypatch, tmp_path, changed):
    train_wm = _load_recipe("train_wm")
    args = [*_toy_args(tmp_path), "--rep", "patches", "--epochs", "2"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path))
    key = changed[0].removeprefix("--").replace("-", "_")
    with pytest.raises(SystemExit, match=f"mismatch.*{key}"):
        _train(monkeypatch, train_wm, *args, *changed, "--resume", str(tmp_path / "epoch_01.pt"))


def test_resume_treats_old_sigreg_checkpoints_as_hermite(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    args = [*_toy_args(tmp_path), "--epochs", "2", "--sigreg-quadrature", "hermite"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "old"))
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["args"]["sigreg_quadrature"]
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="sigreg_quadrature"):
        _train(monkeypatch, train_wm, *args[:-2], "--resume", str(path))
    _train(monkeypatch, train_wm, *args, "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert (tmp_path / "new" / "epoch_02.pt").exists()


def test_keep_last_prunes_older_epochs_and_may_change_on_resume(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    args = ["--data", _placeholder_data(tmp_path), "--epochs", "4"]
    _train(monkeypatch, train_wm, *args, "--keep-last", "2", "--save-dir", str(tmp_path / "old"))
    assert sorted(p.name for p in (tmp_path / "old").glob("epoch_*.pt")) == ["epoch_03.pt", "epoch_04.pt"]
    assert (tmp_path / "old" / "metrics.jsonl").exists()
    # A checkpoint saved before --keep-last existed resumes, and the flag may change: it is not part
    # of the experiment.
    path = tmp_path / "old" / "epoch_03.pt"
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["args"]["keep_last"]
    torch.save(ckpt, path)
    _train(monkeypatch, train_wm, *args, "--keep-last", "1", "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert [p.name for p in (tmp_path / "new").glob("epoch_*.pt")] == ["epoch_04.pt"]

def test_resume_treats_old_vicreg_checkpoints_as_biased(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    made = []
    monkeypatch.setattr(train_wm, "VICReg", lambda **kw: made.append(kw) or VICReg(**kw))
    args = [*_toy_args(tmp_path), "--epochs", "2", "--reg", "vicreg"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "old"))
    assert made == [{"std_correction": 1}]  # The official unbiased variance by default.
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["vicreg_std_correction"] == 1
    del ckpt["args"]["vicreg_std_correction"]  # Saved before the flag existed: biased variance.
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="vicreg_std_correction=0"):
        _train(monkeypatch, train_wm, *args, "--resume", str(path))
    _train(monkeypatch, train_wm, *args, "--vicreg-std-correction", "0", "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert made[-1] == {"std_correction": 0} and (tmp_path / "new" / "epoch_02.pt").exists()


def test_train_wm_records_where_hub_data_came_from(monkeypatch, tmp_path):
    # --data <owner>/<repo>/<file> is downloaded (here: faked) and its dataset version is recorded.
    train_wm = _load_recipe("train_wm")
    local = _toy_args(tmp_path)[1]
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "toy.h5").write_bytes(Path(local).read_bytes())
    calls = []

    def fake_download(repo_id, filename, repo_type=None, **kwargs):
        calls.append((repo_id, filename, repo_type))
        return str(snapshot / filename)

    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    _train(monkeypatch, train_wm, "--data", "CleanJepa/toy-square/toy.h5", "--frameskip", "1", "--epochs", "1",
           "--save-dir", str(tmp_path / "run"))  # fmt: skip
    assert calls == [("CleanJepa/toy-square", "toy.h5", "dataset")]
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    assert ckpt["args"]["data"] == "CleanJepa/toy-square/toy.h5"
    assert ckpt["provenance"]["data_source"] == {"repo_id": "CleanJepa/toy-square", "filename": "toy.h5", "revision": "abc123"}
    assert ckpt["data_fingerprint"] == file_fingerprint(local)  # The same bytes as the local copy.


def test_save_dir_keeps_runs_separate(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    args = [*_toy_args(tmp_path), "--epochs", "2", "--save-dir", str(tmp_path)]
    _train(monkeypatch, train_wm, *args)
    metrics = tmp_path / "metrics.jsonl"
    first = [json.loads(line) for line in metrics.read_text().splitlines()]
    with pytest.raises(SystemExit, match="another run"):
        _train(monkeypatch, train_wm, *args)
    _train(monkeypatch, train_wm, *args, "--resume", str(tmp_path / "epoch_01.pt"))
    resumed = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [(row["epoch"], row["step"]) for row in resumed] == [(row["epoch"], row["step"]) for row in first]
    # The logged LR is the one the step used, so the final step's LR is not yet 0.
    assert all(row["lr"] > 0 for row in resumed if "lr" in row)
    assert any("train_rollout_mse_mean" in row for row in resumed)


def test_train_wm_needs_data_and_resolves_image_sizes(monkeypatch):
    train_wm = _load_recipe("train_wm")

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", *argv])
        args = train_wm.parse_args()
        return args.img_size, args.patch_size

    assert parse("--data", "x.h5") == (224, 14)
    assert parse("--data", "x.h5", "--preset", "toy") == (16, 4)  # The toy world: 16 px frames, a 4 px square.
    with pytest.raises(SystemExit):
        parse()  # There is no built-in dataset: --data is required.


def test_train_without_projector_or_regularizer_restores_in_eval(monkeypatch, tmp_path):
    args = [*_toy_args(tmp_path), "--rep", "patches", "--no-projector", "--reg", "none", "--epochs", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *args, "--save-dir", str(tmp_path))
    model, _, _ = load_world_model(str(tmp_path / "epoch_01.pt"), torch.device("cpu"))
    assert isinstance(model.projector, torch.nn.Identity)


def test_checkpoints_record_provenance_and_reject_changed_data(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    data = tmp_path / "data.h5"
    data.write_bytes(b"version one")
    args = ["--data", str(data), "--epochs", "2", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, train_wm, *args)
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    assert ckpt["data_fingerprint"]["size"] == len(b"version one")
    assert ckpt["provenance"]["torch"] == torch.__version__
    runs = [json.loads(line) for line in (tmp_path / "run" / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 1 and runs[0]["start_step"] == 0 and "git_commit" in runs[0]

    data.write_bytes(b"version two")
    with pytest.raises(SystemExit, match="dataset file changed"):
        _train(monkeypatch, train_wm, *args, "--resume", str(tmp_path / "run" / "epoch_01.pt"))


def test_train_wm_holds_out_episodes_and_logs_validation(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = tmp_path / "square.h5"
    _write_square_h5(data)
    train_wm = _load_recipe("train_wm")
    args = ["--data", str(data), "--frameskip", "1", "--epochs", "1", "--val-fraction", "0.25", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, train_wm, *args)
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    val = [r for r in rows if "val_pred_loss" in r]
    assert len(val) == 1 and math.isfinite(val[0]["val_pred_loss"]) and "val_rollout_mse_mean" in val[0]
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    # 9 of 12 episodes train: 9 * (30 - 3) windows, batch 8, drop_last.
    assert ckpt["steps_per_epoch"] == 9 * 27 // 8

    # A checkpoint saved before validation existed resumes only with --val-fraction 0.
    ckpt["args"].pop("val_fraction")
    torch.save(ckpt, tmp_path / "old.pt")
    resume = ["--data", str(data), "--frameskip", "1", "--epochs", "2", "--resume", str(tmp_path / "old.pt")]
    with pytest.raises(SystemExit, match="val_fraction"):
        _train(monkeypatch, train_wm, *resume)


def test_train_wm_holds_out_whole_groups(monkeypatch, tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    data = tmp_path / "replays.h5"
    _write_square_h5(data)  # 12 episodes of 30 steps.
    with h5py.File(data, "r+") as f:
        pos = f["pos"][:]
        pos[::30] = pos[::30][np.arange(12) % 4]  # Episode e starts where episode e % 4 does: 4 groups of 3.
        f["pos"][...] = pos
    train_wm, split = _load_recipe("train_wm"), []

    class Recorded(train_wm.HDF5TrajectoryDataset):
        def __init__(self, path, episodes=None, **kwargs):
            split.append(None if episodes is None else [int(e) for e in episodes])
            super().__init__(path, episodes=episodes, **kwargs)

    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", Recorded)
    args = ["--data", str(data), "--frameskip", "1", "--epochs", "1", "--val-fraction", "0.25", "--val-group-key", "pos"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "run"))
    # A quarter of the groups is held out: the group drawn first, groups ordered by their first episode.
    _, train, val = split
    held = int(torch.randperm(4, generator=torch.Generator().manual_seed(0))[0])
    assert val == [held, held + 4, held + 8] and train == sorted(set(range(12)) - set(val))
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    assert ckpt["args"]["val_group_key"] == "pos" and ckpt["steps_per_epoch"] == 9 * 27 // 8


def test_presets_compose_and_explicit_flags_win(monkeypatch):
    train_wm = _load_recipe("train_wm")

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", "--data", "x.h5", *argv])
        return train_wm.parse_args()

    plain = vars(parse())
    for name, values in PRESETS.items():
        assert set(values) <= set(plain), f"preset {name} sets unknown flags"
        args = vars(parse("--preset", name))
        assert {k: args[k] for k in values} == values
    toy_lpwm = parse("--preset", "toy,lpwm")
    assert (toy_lpwm.reg, toy_lpwm.reg_weight, toy_lpwm.img_size, toy_lpwm.embed_dim) == ("rdmreg", 0.5, 16, 64)
    # A later preset overrides an earlier one; an explicit flag overrides both, wherever it appears.
    assert parse("--preset", "toy,dino-wm").embed_dim == 384
    assert parse("--embed-dim", "32", "--preset", "toy,dino-wm").embed_dim == 32
    assert parse("--preset", "toy", "--lr", "1e-3").lr == 1e-3
    assert parse("--preset", "lewm").lr == plain["lr"]
    with pytest.raises(SystemExit):
        parse("--preset", "toy,unknown")


def test_dino_wm_commands_keep_raw_patches(monkeypatch):
    # Read the documented commands, so the flags in the docs cannot drift from this check: the
    # full command in the train_wm.py docstring, the dino-wm preset, and the YAML in README.md.
    root = Path(__file__).resolve().parents[1]
    docstring = (root / "recipes" / "train_wm.py").read_text(encoding="utf-8")
    full = next(x.strip() for x in docstring.splitlines() if x.strip().startswith("python recipes/train_wm.py") and "dinov2" in x)
    readme = (root / "README.md").read_text(encoding="utf-8")
    row = next(x for x in readme.splitlines() if "[DINO-WM](" in x)
    yaml_name = re.search(r"`(wm_dinowm)`", row).group(1)
    yaml_path = str(root / "configs" / f"{yaml_name}.yaml")
    commands = (
        full.split()[1:],
        ["train_wm.py", "--preset", "dino-wm", "--data", "x.h5"],
        ["train_wm.py", "--config", yaml_path, "--data", "x.h5"],
    )
    for command in commands:
        monkeypatch.setattr(sys, "argv", command)
        args = _load_recipe("train_wm").parse_args()
        assert (args.encoder, args.pool, args.no_projector, args.reg, args.embed_dim) == ("dinov2", 1, True, "none", 384)



DSREG_FAST = ["--dsreg", "--dsreg-k", "8", "--dsreg-refit", "64", "--dsreg-refit-steps", "20", "--dsreg-refit-restarts", "2"]


def _run_ddp_train_wm(extra_args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    """Launch `recipes/train_wm.py` across 2 CPU gloo ranks, handling macOS loopback rendezvous."""
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    if sys.platform == "darwin":
        # On macOS, gloo can bind a non-loopback interface and hang, and --standalone's c10d
        # rendezvous fails/hangs on Darwin; static loopback rendezvous with lo0 avoids both.
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env["GLOO_SOCKET_IFNAME"] = "lo0"
        env["MASTER_ADDR"] = "127.0.0.1"
        rdzv_args = ["--master_addr=127.0.0.1", f"--master_port={port}"]
    else:
        rdzv_args = ["--standalone"]
    cmd = [
        sys.executable, "-m", "torch.distributed.run", *rdzv_args, "--nproc_per_node=2",
        str(root / "recipes" / "train_wm.py"), *extra_args,
    ]  # fmt: skip
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.mark.skipif(sys.platform == "win32", reason="uses torchrun with the gloo backend")
@pytest.mark.parametrize(
    "extra", [[], DSREG_FAST, ["--preset", "splitjepa", "--split-pair-bins", "25"]], ids=["lewm", "dsreg", "splitjepa"]
)
def test_train_wm_ddp_two_cpu_ranks(tmp_path, extra):
    # With --dsreg the parameter check below also covers the rotation head, which every rank updates
    # outside DDP from the same gathered batch; --splitjepa adds each rank's matched frames.
    result = _run_ddp_train_wm(
        [*_toy_args(tmp_path), *TINY_TRAIN_ARGS, "--batch-size", "16", "--epochs", "2", "--save-dir", str(tmp_path), *extra]
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "parameters identical on all 2 ranks" in result.stdout
    ckpt = torch.load(tmp_path / "epoch_02.pt", map_location="cpu")
    assert ckpt["provenance"]["world_size"] == 2
    assert ckpt["steps_per_epoch"] == 256 // 16  # Each rank takes 8 samples per step from its half.
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len({(r["epoch"], r["step"], tuple(sorted(r))) for r in rows}) == len(rows)  # Only rank 0 logs.


@pytest.mark.skipif(sys.platform == "win32", reason="uses torchrun with the gloo backend")
def test_train_wm_ddp_frozen_cache_two_cpu_ranks(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data_args = _toy_args(tmp_path / "data", episodes=24, steps=6, size=28)
    common = [
        *data_args, *TINY_TRAIN_ARGS,
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2",
        "--batch-size", "16", "--epochs", "2",
    ]  # fmt: skip

    online_dir = tmp_path / "online"
    online_res = _run_ddp_train_wm([*common, "--save-dir", str(online_dir)])
    assert online_res.returncode == 0, online_res.stderr[-3000:]
    assert "parameters identical on all 2 ranks" in online_res.stdout

    cache_dir = tmp_path / "cache"
    cached_dir = tmp_path / "cached"
    cached_res = _run_ddp_train_wm([*common, "--frozen-cache-dir", str(cache_dir), "--save-dir", str(cached_dir)])
    assert cached_res.returncode == 0, cached_res.stderr[-3000:]
    assert "parameters identical on all 2 ranks" in cached_res.stdout
    # Rank 0 builds the cache once before the barrier; rank 1 waits and loads it without rebuilding.
    assert cached_res.stdout.count("[CleanJepa] built frozen-feature cache") == 1
    assert list(cache_dir.glob("*.tmp")) == []
    metadata = json.loads((cache_dir / "metadata.json").read_text())
    assert metadata["layout"] == "frames"
    assert (cache_dir / "features.npy").is_file() and (cache_dir / "window_frames.npy").is_file()
    assert metadata["shape"][0] < metadata["window_count"] * metadata["steps"]

    online_ckpt = torch.load(online_dir / "epoch_02.pt", map_location="cpu")
    cached_ckpt = torch.load(cached_dir / "epoch_02.pt", map_location="cpu")
    assert cached_ckpt["provenance"]["world_size"] == 2
    assert cached_ckpt["steps_per_epoch"] == online_ckpt["steps_per_epoch"]
    for name, value in online_ckpt["model"].items():
        torch.testing.assert_close(cached_ckpt["model"][name], value, atol=1e-5, rtol=0, msg=name)

    online_rows = [json.loads(line) for line in (online_dir / "metrics.jsonl").read_text().splitlines()]
    cached_rows = [json.loads(line) for line in (cached_dir / "metrics.jsonl").read_text().splitlines()]
    assert len({(r["epoch"], r["step"], tuple(sorted(r))) for r in cached_rows}) == len(cached_rows)
    assert len(cached_rows) == len(online_rows)
    for online_row, cached_row in zip(online_rows, cached_rows, strict=True):
        assert set(cached_row) == set(online_row)
        for key, value in online_row.items():
            if key == "epoch_time_s":
                continue
            if isinstance(value, float):
                assert math.isclose(cached_row[key], value, rel_tol=1e-4, abs_tol=1e-4), (key, cached_row, online_row)
            else:
                assert cached_row[key] == value

    # A resumed two-rank run reuses the existing cache with zero rebuilds and matches bit-for-bit.
    stat_before = (cache_dir / "features.npy").stat()
    resumed_dir = tmp_path / "resumed"
    resumed_res = _run_ddp_train_wm([
        *common, "--frozen-cache-dir", str(cache_dir),
        "--resume", str(cached_dir / "epoch_01.pt"), "--save-dir", str(resumed_dir),
    ])  # fmt: skip
    assert resumed_res.returncode == 0, resumed_res.stderr[-3000:]
    assert "parameters identical on all 2 ranks" in resumed_res.stdout
    assert resumed_res.stdout.count("[CleanJepa] built frozen-feature cache") == 0
    stat_after = (cache_dir / "features.npy").stat()
    assert (stat_before.st_ino, stat_before.st_mtime_ns) == (stat_after.st_ino, stat_after.st_mtime_ns)
    resumed_ckpt = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")
    assert all(torch.equal(cached_ckpt["model"][k], resumed_ckpt["model"][k]) for k in cached_ckpt["model"])


class _Windows(torch.utils.data.Dataset):
    """`n` training windows, each just its index."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def _rank_batches(train_wm, n, global_batch, world_size):
    """The batches every rank's training loader yields in one epoch, as lists of window indices."""
    batches = []
    for rank in range(world_size):
        loader = train_wm.make_train_loader(
            _Windows(n), global_batch // world_size, rank, world_size, torch.Generator().manual_seed(0), 0, False
        )
        if world_size > 1:
            loader.sampler.set_epoch(0)
        batches.append([batch.tolist() for batch in loader])
    return batches


@pytest.mark.parametrize(
    "n, world_size, per_rank",
    [
        (100, 2, 50),  # 50 windows per rank, below the 64 each asks for: one step on the whole split.
        (128, 2, 64),  # Exactly one full global batch.
        (100, 1, 100),  # A single process caps the batch the same way.
    ],
)
def test_train_loader_takes_a_real_step_on_small_splits(n, world_size, per_rank):
    train_wm = _load_recipe("train_wm")
    batches = _rank_batches(train_wm, n, 128, world_size)
    # Every rank takes the same number of steps (one), so DDP's gradient all-reduce lines up.
    assert [[len(b) for b in rank] for rank in batches] == [[per_rank]] * world_size
    assert sorted(i for rank in batches for b in rank for i in b) == list(range(n))  # Disjoint shards.


def test_train_loader_refuses_fewer_windows_than_ranks():
    train_wm = _load_recipe("train_wm")
    with pytest.raises(SystemExit, match="1 training windows cannot be split over 2 ranks"):
        _rank_batches(train_wm, 1, 128, 2)


class _MarkerCopyModel(torch.nn.Module):
    """Latent of frame t is m * t, with the window's marker m read from its pixels; predicts no motion.

    So a window's one-step error is m^2 and its open-loop rollout error after k steps is (m k)^2.
    """

    history_size = 3

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def encode_pixels(self, pixels):
        """(B, T, 1, 1, 1) marker frames -> (B, T, 1) latents m * t."""
        T = pixels.size(1)
        return pixels.reshape(pixels.size(0), T, 1) * torch.arange(T, dtype=pixels.dtype).reshape(1, T, 1)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb

    def rollout(self, init_emb, action_seq):
        from cleanjepa.models.jepa import autoregressive_rollout

        return autoregressive_rollout(self, init_emb, action_seq)


def _marker_windows(n=65, frames=4):
    """n windows of `frames` frames; only the last has marker 1, so every loss averages to (value of one) / n."""
    return [{"pixels": torch.full((frames, 1, 1, 1), float(i == n - 1)), "action": torch.zeros(frames, 2)} for i in range(n)]


@pytest.mark.parametrize("batch_size", [65, 64])
def test_validate_averages_over_windows_not_batches(batch_size):
    train_wm = _load_recipe("train_wm")
    loader = torch.utils.data.DataLoader(_marker_windows(), batch_size=batch_size)
    amp = (False, torch.bfloat16)
    val = train_wm.validate(_MarkerCopyModel(), loader, 10, 3, 1, torch.device("cpu"), amp)
    # One window of 65 has error 1 per step (k^2 after k rollout steps); batches of 64 + 1 used to give 0.5.
    expected = {"val_pred_loss": 1 / 65, **{f"val_rollout_mse_{k}": k * k / 65 for k in (1, 2, 3)}}
    expected["val_rollout_mse_mean"] = (1 + 4 + 9) / 3 / 65
    assert val.keys() == expected.keys()
    assert all(math.isclose(val[k], expected[k], rel_tol=1e-6) for k in expected)
    if batch_size == 64:  # --val-batches still limits the batches: the first 64 windows are all zero.
        assert train_wm.validate(_MarkerCopyModel(), loader, 1, 3, 1, torch.device("cpu"), amp)["val_pred_loss"] == 0


# Training-logic checks: a few optimizer steps of the real train_wm.py loop on the toy world, read
# back from metrics.jsonl. Batch 32, so batch-statistic regularizers see enough samples to act.
LOGIC_ARGS = ["--batch-size", "32", "--lr", "1e-3", "--log-every", "1"]


def _step_rows(monkeypatch, save_dir, *extra, train_wm=None):
    """Per-step metric rows of a train_wm.py run on toy-world data (256 episodes / 32 = 8 steps per epoch)."""
    data = _toy_args(save_dir)
    _train(monkeypatch, train_wm or _load_recipe("train_wm"), *data, *LOGIC_ARGS, "--save-dir", str(save_dir), *extra)
    rows = [json.loads(line) for line in (save_dir / "metrics.jsonl").read_text().splitlines()]
    return [row for row in rows if "pred_loss" in row]


def _late_mean(rows, key, n=4):
    return sum(row[key] for row in rows[-n:]) / n


@pytest.mark.parametrize("reg", ["sigreg", "rdmreg", "vicreg"])
def test_train_wm_prediction_improves_relative_to_embedding_spread(monkeypatch, tmp_path, reg):
    rows = _step_rows(monkeypatch, tmp_path, "--reg", reg, "--epochs", "3")
    assert len(rows) == 24
    assert all(math.isfinite(row[k]) for row in rows for k in ("loss", "pred_loss", "reg_loss", "emb_std"))
    # The regularizers set the embedding scale (VICReg roughly doubles it here), so the raw prediction
    # loss can rise while the predictor improves. Relative to the embedding variance it must fall.
    for row in rows:
        row["rel_pred"] = row["pred_loss"] / row["emb_std"] ** 2
    assert _late_mean(rows, "rel_pred") < 0.6 * rows[0]["rel_pred"]


def test_train_wm_sigreg_prevents_the_collapse_of_reg_none(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    args = ["--epochs", "3"]
    none = _step_rows(monkeypatch, tmp_path / "none", *args, "--reg", "none", train_wm=train_wm)
    sig = _step_rows(monkeypatch, tmp_path / "sigreg", *args, "--reg", "sigreg", train_wm=train_wm)
    assert none[0]["emb_std"] == sig[0]["emb_std"]  # Same seed: the same initial embeddings.
    # Without a regularizer the prediction loss alone shrinks the embeddings; SIGReg spreads them out.
    assert _late_mean(none, "emb_std") < 0.6 * none[0]["emb_std"]
    assert _late_mean(sig, "emb_std") > sig[0]["emb_std"]

    # A SIGReg loss cut off from the graph (e.g. a stray detach) still logs a value but behaves like
    # --reg none, so the checks above catch it.
    class Disconnected(SIGReg):
        def forward(self, x):
            return super().forward(x).detach()

    monkeypatch.setattr(train_wm, "SIGReg", Disconnected)
    cut = _step_rows(monkeypatch, tmp_path / "cut", *args, "--reg", "sigreg", train_wm=train_wm)
    assert cut[0]["reg_loss"] == sig[0]["reg_loss"]
    assert _late_mean(cut, "emb_std") < 0.6 * cut[0]["emb_std"]


def test_train_wm_bf16_autocast_matches_fp32_and_keeps_losses_fp32(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    seen = []

    class Recorded(SIGReg):
        def forward(self, x):
            out = super().forward(x)
            seen.append((x.dtype, out.dtype))
            return out

    monkeypatch.setattr(train_wm, "SIGReg", Recorded)
    fp32 = _step_rows(monkeypatch, tmp_path / "fp32", "--epochs", "1", train_wm=train_wm)
    assert set(seen) == {(torch.float32, torch.float32)}
    seen.clear()
    bf16 = _step_rows(monkeypatch, tmp_path / "bf16", "--epochs", "1", "--amp", "bf16", train_wm=train_wm)
    # The embeddings really are bf16 (CPU autocast is on), and SIGReg still returns an FP32 loss.
    assert set(seen) == {(torch.bfloat16, torch.float32)}
    # The first steps agree up to bf16 rounding; later steps drift apart as the weights diverge.
    for a, b in zip(fp32[:3], bf16[:3], strict=True):
        assert b["pred_loss"] == pytest.approx(a["pred_loss"], rel=0.05)
        assert b["reg_loss"] == pytest.approx(a["reg_loss"], rel=0.05)


class _StopTraining(Exception):
    pass


@pytest.mark.parametrize("rep", ["cls", "patches"])
def test_train_wm_every_trainable_parameter_gets_gradient(monkeypatch, tmp_path, rep):
    train_wm = _load_recipe("train_wm")
    models, without_grad = [], []

    class Recorded(train_wm.JEPAWorldModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            models.append(self)

    def recorded_adamw(params, **kwargs):
        optimizer = make_adamw(params, **kwargs)

        def before_step(*_):
            named = models[0].named_parameters()
            without_grad.append({n for n, p in named if p.requires_grad and (p.grad is None or not p.grad.any())})
            if len(without_grad) == 3:
                raise _StopTraining

        optimizer.register_step_pre_hook(before_step)
        return optimizer

    monkeypatch.setattr(train_wm, "JEPAWorldModel", Recorded)
    monkeypatch.setattr(train_wm, "make_adamw", recorded_adamw)
    with pytest.raises(_StopTraining):
        _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--rep", rep, "--epochs", "1")
    names = [n for n, p in models[0].named_parameters() if p.requires_grad]
    assert len(names) == sum(1 for _ in models[0].parameters())  # The ViT encoder is fully trainable.
    # AdaLN-zero: every predictor block is gated by a zero-initialized modulation, which is also the
    # only path from the actions. So on the first step only the modulation, the encoder, the
    # projector and the prediction head learn; once the modulation moves, every parameter does.
    gated = {n for n in names if n.startswith("action_encoder.") or (n.startswith("predictor.layers.") and ".ada." not in n)}
    assert gated and any(n.startswith("encoder.") for n in names) and any(n.startswith("projector.") for n in names)
    assert without_grad == [gated, set(), set()]


def test_projector_batchnorm_running_stats_lag_early_in_training(monkeypatch, tmp_path):
    # Expected behaviour, pinned so that a change to it is deliberate: early in training the
    # projector's BatchNorm running statistics trail the fast-moving batch statistics, so eval-mode
    # embeddings (validation) are much smaller than train-mode ones and the eval-mode prediction loss
    # is lower than the train-mode loss on the same frames. Refreshing the statistics closes the gap.
    data = _toy_args(tmp_path)
    _train(monkeypatch, _load_recipe("train_wm"), *data, "--lr", "1e-3", "--epochs", "1", "--save-dir", str(tmp_path))
    model, _, stats = load_world_model(str(tmp_path / "epoch_01.pt"), torch.device("cpu"))
    _, raw, frames = _toy_episodes(64, 4, 28, seed=7)
    pixels = gpu_normalize_pixels(frames, img_size=28)
    actions = (raw - stats["mean"]) / stats["std"]  # Normalized like the training actions.

    def evaluate(batch_stats, refresh=False):
        """(pred loss, embedding std) in eval mode, with BatchNorm on batch or running statistics."""
        m = copy.deepcopy(model).eval()
        norms = [mod for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm1d)]
        assert len(norms) == 2  # The projector and the prediction head.
        with torch.no_grad():
            if refresh:
                for bn in norms:
                    bn.reset_running_stats()
                    bn.momentum = None  # Cumulative average: one pass sets the batch statistics.
                    bn.train()
                m.encode_pixels(pixels)
                m.predict(m.encode_pixels(pixels)[:, :3], m.encode_actions(actions)[:, :3])
                for bn in norms:
                    bn.eval()
            for bn in norms:
                bn.train(batch_stats)  # Dropout stays off: only BatchNorm differs between the modes.
            emb = m.encode_pixels(pixels)
            pred = m.predict(emb[:, :3], m.encode_actions(actions)[:, :3])
        return (pred - emb[:, 1:]).pow(2).mean().item(), emb.std(dim=0).mean().item()

    (train_loss, train_std), (eval_loss, eval_std) = evaluate(True), evaluate(False)
    assert eval_std < 0.5 * train_std
    # The loss gap is smaller than the spread gap and varies across PyTorch builds (0.88x on CI);
    # only its direction is pinned.
    assert eval_loss < train_loss
    refreshed_loss, refreshed_std = evaluate(False, refresh=True)
    assert refreshed_std == pytest.approx(train_std, rel=0.05)
    assert refreshed_loss == pytest.approx(train_loss, rel=0.05)


def test_train_wm_sadl_logs_the_bridge_and_resumes_exactly(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    rows = _step_rows(monkeypatch, tmp_path / "sadl", "--epochs", "2", "--sadl-weight", "0.01", train_wm=train_wm)
    assert all(math.isfinite(row["sadl_loss"]) and 0.0 <= row["sadl_channel"] <= 1.0 for row in rows)
    # The loss is the LeWM loss plus the weighted bridge.
    for row in rows:
        lewm = row["pred_loss"] + 0.09 * row["reg_loss"]
        assert row["loss"] == pytest.approx(lewm + 0.01 * row["sadl_loss"], rel=1e-4, abs=1e-6)
    assert torch.load(tmp_path / "sadl" / "epoch_02.pt", map_location="cpu")["args"]["sadl_weight"] == 0.01

    # The bridge changes training: the same seed without it ends with other weights.
    _step_rows(monkeypatch, tmp_path / "plain", "--epochs", "2", train_wm=train_wm)
    sadl, plain = (torch.load(tmp_path / d / "epoch_02.pt", map_location="cpu")["model"] for d in ("sadl", "plain"))
    assert any(not torch.equal(sadl[k], plain[k]) for k in sadl)

    # Exact resume, and a resume that drops the bridge is refused.
    args = [*_toy_args(tmp_path / "sadl"), *LOGIC_ARGS, "--epochs", "2", "--sadl-weight", "0.01"]
    resume = ["--resume", str(tmp_path / "sadl" / "epoch_01.pt")]
    _train(monkeypatch, train_wm, *args, *resume, "--save-dir", str(tmp_path / "resumed"))
    again = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(sadl[k], again[k]) for k in sadl)
    with pytest.raises(SystemExit, match="mismatch.*sadl_weight"):
        _train(monkeypatch, train_wm, *args[:-2], *resume)


def test_train_wm_sadl_needs_sigreg_cls_and_a_projector(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    for extra in (["--reg", "vicreg"], ["--rep", "patches"], ["--no-projector", "--embed-dim", "32"]):
        with pytest.raises(SystemExit):
            _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--sadl-weight", "0.01", *extra)
    # Checkpoints saved before the flag existed trained without the bridge.
    _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--epochs", "2", "--save-dir", str(tmp_path / "old"))
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["args"]["sadl_weight"]
    torch.save(ckpt, path)
    _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--epochs", "2", "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert (tmp_path / "new" / "epoch_02.pt").exists()


def test_train_wm_intact_resumes_exactly_and_refuses_patches(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    train_wm = _load_recipe("train_wm")
    args = [*_toy_args(tmp_path), "--preset", "intact", "--intact-hidden", "32", "--epochs", "2"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "full"))
    full = torch.load(tmp_path / "full" / "epoch_02.pt", map_location="cpu")
    assert full["args"]["intact"] and any(k.startswith("intent_actor.") for k in full["model"])
    resume = ["--resume", str(tmp_path / "full" / "epoch_01.pt")]
    _train(monkeypatch, train_wm, *args, *resume, "--save-dir", str(tmp_path / "resumed"))
    again = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(full["model"][k], again[k]) for k in full["model"])
    with pytest.raises(SystemExit, match="mismatch.*intact_goal_weight"):
        _train(monkeypatch, train_wm, *args, "--intact-goal-weight", "0.2", *resume)
    with pytest.raises(SystemExit):
        _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--intact", "--rep", "patches")


def test_train_wm_dsreg_leaves_world_model_training_unchanged_and_resumes_exactly(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    rows = _step_rows(monkeypatch, tmp_path / "dsreg", "--epochs", "2", *DSREG_FAST, train_wm=train_wm)
    assert all(row["dsreg_criterion"] > 0 and row["dsreg_identity"] > 0 for row in rows)
    records = [json.loads(line) for line in (tmp_path / "dsreg" / "metrics.jsonl").read_text().splitlines()]
    refit = [r for r in records if "dsreg_refit_criterion_after" in r]
    assert len(refit) == 1 and refit[0]["dsreg_refit_criterion_after"] <= refit[0]["dsreg_refit_criterion_before"]
    ckpt = torch.load(tmp_path / "dsreg" / "epoch_02.pt", map_location="cpu")
    assert ckpt["args"]["dsreg"] and "dsreg_optimizer" in ckpt
    head = {k: v for k, v in ckpt["model"].items() if k.startswith("dsreg_head.")}
    assert set(head) == {f"dsreg_head.{k}" for k in ("raw", "start", "mean", "cov", "num_updates")}
    assert int(head["dsreg_head.num_updates"]) == 16  # One whitening update per training step.
    R = head["dsreg_head.start"]  # The refit folds the trained rotation into R_0 and resets A.
    assert torch.allclose(R @ R.T, torch.eye(R.size(0)), atol=1e-4) and torch.equal(head["dsreg_head.raw"], torch.zeros_like(R))

    # The head learns from detached embeddings and draws no random numbers, so the world model
    # trains exactly as without it.
    _step_rows(monkeypatch, tmp_path / "plain", "--epochs", "2", train_wm=train_wm)
    plain = torch.load(tmp_path / "plain" / "epoch_02.pt", map_location="cpu")["model"]
    assert set(plain) == {k for k in ckpt["model"] if not k.startswith("dsreg_head.")}
    assert all(torch.equal(plain[k], ckpt["model"][k]) for k in plain)

    # The checkpoint loads with its head, and resuming reproduces the head and the model exactly.
    model, _, _ = load_world_model(str(tmp_path / "dsreg" / "epoch_02.pt"))
    assert torch.allclose(model.dsreg_head.rotation(), R, atol=1e-6)
    args = [*_toy_args(tmp_path / "dsreg"), *LOGIC_ARGS, "--epochs", "2", *DSREG_FAST]
    resume = ["--resume", str(tmp_path / "dsreg" / "epoch_01.pt")]
    _train(monkeypatch, train_wm, *args, *resume, "--save-dir", str(tmp_path / "resumed"))
    again = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(ckpt["model"][k], again[k]) for k in ckpt["model"])
    with pytest.raises(SystemExit, match="mismatch.*dsreg_lr"):
        _train(monkeypatch, train_wm, *args, "--dsreg-lr", "0.1", *resume)


def test_train_wm_dsreg_needs_cls_and_old_checkpoints_resume_without_it(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    for extra in (["--rep", "patches"], ["--dsreg-k", "0"], ["--dsreg-momentum", "1.0"]):
        with pytest.raises(SystemExit):
            _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--dsreg", *extra)
    _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--epochs", "2", "--save-dir", str(tmp_path / "old"))
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    for key in [k for k in ckpt["args"] if k.startswith(("dsreg", "split"))]:  # Before both features.
        del ckpt["args"][key]
    torch.save(ckpt, path)
    _train(monkeypatch, train_wm, *_toy_args(tmp_path), "--epochs", "2", "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    model, _, _ = load_world_model(str(path))
    assert model.dsreg_head is None and model.split_invariant == 0


def test_dsreg_observations_average_pool_each_frame():
    train_wm = _load_recipe("train_wm")
    pixels = torch.arange(2 * 3 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 3, 4, 4)
    obs = train_wm.dsreg_observations(pixels, 2)  # (B * T, C * 2 * 2)
    assert obs.shape == (6, 12)
    frame = pixels[1, 2]  # Row 5 of the flattened batch.
    expected = frame.reshape(3, 2, 2, 2, 2).mean(dim=(2, 4)).reshape(-1)
    assert torch.equal(obs[5], expected)


def test_splitjepa_invariance_compares_the_first_frame_on_z_h():
    train_wm = _load_recipe("train_wm")
    emb = torch.zeros(2, 3, 4)
    emb[:, 0] = torch.tensor([[1.0, 2.0, 9.0, 9.0], [0.0, 0.0, 9.0, 9.0]])
    emb[:, 1:] = 5.0  # Later frames do not enter the term.
    pair = torch.tensor([[[1.0, 0.0, -9.0, -9.0]], [[3.0, 4.0, -9.0, -9.0]]])  # z_L differs a lot; ignored.
    # z_H = first two dims: squared errors (0, 4) and (9, 16), mean over 4 entries.
    assert train_wm.splitjepa_invariance(emb, pair, 2).item() == pytest.approx((0 + 4 + 9 + 16) / 4)


SPLIT_FAST = ["--preset", "splitjepa", "--split-pair-bins", "25"]  # The 28 px helper data: 28 - 4 + 1 columns.


def test_train_wm_splitjepa_adds_the_invariance_term_and_resumes_exactly(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    train_wm = _load_recipe("train_wm")
    rows = _step_rows(monkeypatch, tmp_path / "split", "--epochs", "2", *SPLIT_FAST, train_wm=train_wm)
    for row in rows:  # Prediction + 0.04 * VICReg + 1.0 * MSE(z_H(a), z_H(b)).
        assert row["loss"] == pytest.approx(row["pred_loss"] + 0.04 * row["reg_loss"] + row["split_inv_loss"], rel=1e-4, abs=1e-6)
    ckpt = torch.load(tmp_path / "split" / "epoch_02.pt", map_location="cpu")
    assert ckpt["args"]["splitjepa"] and ckpt["args"]["split_invariant"] == 16 and ckpt["args"]["reg"] == "vicreg"
    assert ckpt["model"]["projector.invariant_head.net.3.weight"].shape[0] == 16
    assert ckpt["model"]["projector.variant_head.net.3.weight"].shape[0] == 16
    model, _, _ = load_world_model(str(tmp_path / "split" / "epoch_02.pt"))
    assert model.split_invariant == 16

    args = [*_toy_args(tmp_path / "split"), *LOGIC_ARGS, "--epochs", "2", *SPLIT_FAST]
    resume = ["--resume", str(tmp_path / "split" / "epoch_01.pt")]
    _train(monkeypatch, train_wm, *args, *resume, "--save-dir", str(tmp_path / "resumed"))
    again = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(ckpt["model"][k], again[k]) for k in ckpt["model"])
    with pytest.raises(SystemExit, match="mismatch.*split_inv_weight"):
        _train(monkeypatch, train_wm, *args, "--split-inv-weight", "2.0", *resume)


def test_train_wm_splitjepa_weights_the_term_and_passes_axis_and_epoch(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    from cleanjepa.data import HDF5PairDataset

    seen = []
    original = HDF5PairDataset.partner_row

    def record(self, i, epoch):
        seen.append((self.group is not None, epoch))
        return original(self, i, epoch)

    monkeypatch.setattr(HDF5PairDataset, "partner_row", record)
    built = []
    original_init = HDF5PairDataset.__init__

    def init(self, *a, **kw):
        built.append(kw)
        original_init(self, *a, **kw)

    monkeypatch.setattr(HDF5PairDataset, "__init__", init)
    rows = _step_rows(monkeypatch, tmp_path, "--epochs", "2", *SPLIT_FAST, "--split-inv-weight", "2.5",
                      "--split-pair-axis", "1", "--num-workers", "0")  # fmt: skip
    for row in rows:
        assert row["loss"] == pytest.approx(row["pred_loss"] + 0.04 * row["reg_loss"] + 2.5 * row["split_inv_loss"], rel=1e-4, abs=1e-6)
    assert built[0]["pair_axis"] == 1 and built[0]["pair_seed"] == 3072  # The run's --seed.
    assert {epoch for _, epoch in seen} == {1, 2}  # Each epoch draws its own matched frames.


def test_train_wm_splitjepa_refuses_sadl(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _train(monkeypatch, _load_recipe("train_wm"), *_toy_args(tmp_path), *SPLIT_FAST, "--reg", "sigreg", "--sadl-weight", "0.01")


def test_train_wm_splitjepa_needs_cls_a_projector_and_labels(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    train_wm = _load_recipe("train_wm")
    for extra in (["--rep", "patches"], ["--no-projector"], ["--split-invariant", "32"]):
        with pytest.raises(SystemExit):
            _train(monkeypatch, train_wm, *_toy_args(tmp_path), *SPLIT_FAST, *extra)
    with pytest.raises(SystemExit, match="no per-frame 'state'"):
        _train(monkeypatch, train_wm, *_toy_args(tmp_path), *SPLIT_FAST, "--split-pair-key", "state")


def test_splitjepa_matched_frames_share_the_window_batchnorm():
    # The window and its matched frames go through one encoder call, so in train mode a matched
    # frame identical to the window's first frame has exactly the same z_H (no separate BatchNorm
    # batch statistics) and the invariance term is zero.
    from cleanjepa import JEPAWorldModel, ViTEncoder

    train_wm = _load_recipe("train_wm")
    torch.manual_seed(0)
    model = JEPAWorldModel(
        ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4), 2, embed_dim=32, history_size=3,
        predictor_depth=1, predictor_heads=2, projector_hidden_dim=64, split_invariant=16,
    ).train()  # fmt: skip
    step = train_wm.WorldModelStep(model, 3)
    pixels, actions = torch.randn(6, 4, 3, 28, 28), torch.randn(6, 4, 2)
    _, emb, _, _, pair_emb, _ = step(pixels, actions, None, pixels[:, 0])
    assert emb.shape == (6, 4, 32) and pair_emb.shape == (6, 1, 32)
    assert train_wm.splitjepa_invariance(emb, pair_emb, 16).item() < 1e-10


REPO_ROOT = Path(__file__).resolve().parents[1]
WM_CONFIGS = REPO_ROOT / "configs"
TINY_WM_OVERRIDES = [
    "--encoder.img_size", "28", "--encoder.patch_size", "7", "--encoder.embed_dim", "32",
    "--encoder.depth", "1", "--encoder.heads", "4", "--predictor.depth", "2", "--predictor.heads", "2",
    "--data.batch_size", "8", "--data.num_workers", "0", "--data.frameskip", "1",
]  # fmt: skip


def _flatten_config(mapping, prefix=""):
    flat = {}
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_config(value, path))
        else:
            flat[path] = value
    return flat


def test_legacy_flags_cover_every_world_model_config_field():
    fields = set(_flatten_config(to_dict(WorldModelConfig())))
    assert fields == set(WM_LEGACY_FIELDS)
    assert len(set(WM_LEGACY_FIELDS.values())) == len(WM_LEGACY_FIELDS)


@pytest.mark.parametrize(
    "name", ["wm_lewm.yaml", "wm_lpwm.yaml", "wm_dinowm.yaml", "wm_vicreg.yaml", "wm_splitjepa.yaml",
             "wm_frozen_eyes.yaml"]
)
def test_config_yaml_parses_to_the_equivalent_legacy_flags(monkeypatch, name):
    train_wm = _load_recipe("train_wm")
    path = WM_CONFIGS / name
    cfg = load_config(WorldModelConfig, path)
    expected = legacy_args(cfg)
    expected["data"] = "x.h5"
    expected["split_invariant"] = cfg.encoder.embed_dim // 2 if cfg.splitjepa.enabled else 0
    expected["state_dim"] = cfg.model.state_dim or cfg.encoder.embed_dim
    monkeypatch.setattr(sys, "argv", ["train_wm.py", "--config", str(path), "--data", "x.h5"])
    args = vars(train_wm.parse_args())
    assert {key: args[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("preset", "name"),
    [("lewm", "wm_lewm.yaml"), ("lpwm", "wm_lpwm.yaml"), ("vicreg", "wm_vicreg.yaml"), ("splitjepa", "wm_splitjepa.yaml"),
     ("dino-wm", "wm_dinowm.yaml"), ("frozen-eyes", "wm_frozen_eyes.yaml")],
)  # fmt: skip
def test_method_presets_agree_with_their_yaml_configs(preset, name):
    # A method is defined twice, as a `--preset` (its model choices) and as a full YAML config: every
    # setting the preset makes must be the YAML's too, so the two cannot drift apart.
    flat = legacy_args(load_config(WorldModelConfig, WM_CONFIGS / name))
    assert {key: flat[key] for key in PRESETS[preset]} == PRESETS[preset]


def test_flat_flag_defaults_come_from_the_typed_config():
    # The flags declare no defaults of their own: a bare command line is the dataclass, resolved.
    train_wm = _load_recipe("train_wm")
    args = vars(train_wm.parse_args(["--data", "x.h5"]))
    expected = legacy_args(WorldModelConfig())
    expected.update(data="x.h5", split_invariant=0, state_dim=expected["embed_dim"], reg_weight=DEFAULT_REG_WEIGHT["sigreg"])
    assert {key: args[key] for key in expected} == expected


def test_config_preset_and_explicit_flags_precedence(monkeypatch):
    train_wm = _load_recipe("train_wm")
    lewm = str(WM_CONFIGS / "wm_lewm.yaml")
    dinowm = str(WM_CONFIGS / "wm_dinowm.yaml")

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", "--data", "x.h5", *argv])
        return train_wm.parse_args()

    # The YAML config replaces a named preset's defaults, wherever the two flags appear.
    args = parse("--preset", "toy", "--config", lewm)
    assert (args.img_size, args.patch_size, args.epochs) == (224, 14, 10)
    args = parse("--config", lewm, "--preset", "toy")
    assert (args.img_size, args.patch_size) == (224, 14)
    args = parse(f"--config={lewm}", "--preset=toy")
    assert (args.img_size, args.patch_size) == (224, 14)
    # Dotted overrides replace the YAML value in all documented spellings.
    args = parse("--config", lewm, "--encoder.embed_dim", "64", "--set", "objective.weight=0.25")
    assert (args.embed_dim, args.reg_weight) == (64, 0.25)
    args = parse("--config", lewm, "--encoder.embed_dim=64", "--set=objective.weight=0.25")
    assert (args.embed_dim, args.reg_weight) == (64, 0.25)
    args = parse("--config", lewm, "--encoder.modules", "a,b")
    assert args.encoder_module == ["a", "b"]
    # A legacy flag replaces a dotted override, wherever each one appears.
    args = parse("--model.rep", "patches", "--config", lewm, "--rep", "cls")
    assert args.rep == "cls"
    # Dotted booleans work standalone and with --no-.
    args = parse("--splitjepa.enabled")
    assert args.splitjepa is True
    args = parse("--config", dinowm, "--no-model.no_projector")
    assert args.no_projector is False


def test_config_errors_are_parser_errors(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  bogus: 1\n", encoding="utf-8")
    bad_choice = tmp_path / "bad_choice.yaml"
    bad_choice.write_text("objective:\n  name: rdm\n", encoding="utf-8")
    for extra in (
        ["--config", str(bad)],
        ["--config", str(tmp_path / "missing.yaml")],
        ["--config", str(bad_choice)],
        ["--objective.bogus", "1"],
        ["--objective.name", "rdm"],
    ):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", "--data", "x.h5", *extra])
        with pytest.raises(SystemExit):
            train_wm.parse_args()


@pytest.mark.parametrize("flag,value", [("--confi", "wm_lewm.yaml"), ("--pres", "toy")])
def test_abbreviated_config_and_preset_flags_are_rejected(monkeypatch, flag, value):
    # _split_config_args matches --config/--preset by exact spelling before argparse runs,
    # so an abbreviated flag used to land in args without ever reaching the typed config:
    # training ran on defaults while the recorded args claimed a config/preset was given.
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(sys, "argv", ["train_wm.py", "--data", "x.h5", flag, value])
    with pytest.raises(SystemExit):
        train_wm.parse_args()


@pytest.mark.parametrize(
    "name, reg", [("wm_lewm.yaml", "sigreg"), ("wm_lpwm.yaml", "rdmreg"), ("wm_vicreg.yaml", "vicreg")]
)
def test_config_supplies_the_dataset_and_trains(monkeypatch, tmp_path, name, reg):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    cfg = load_config(WorldModelConfig, WM_CONFIGS / name)
    cfg.data.path = _placeholder_data(tmp_path)
    cfg.data.batch_size = 8
    cfg.data.num_workers = 0
    cfg.data.frameskip = 1
    cfg.data.val_fraction = 0.0
    cfg.encoder.img_size = 28
    cfg.encoder.patch_size = 7
    cfg.encoder.embed_dim = 32
    cfg.encoder.depth = 1
    cfg.encoder.heads = 4
    cfg.predictor.depth = 2
    cfg.predictor.heads = 2
    cfg.epochs = 1
    cfg.save_dir = str(tmp_path / "run")
    path = save_config(cfg, tmp_path / "wm.yaml")

    monkeypatch.setattr(sys, "argv", ["train_wm.py", "--config", str(path)])
    train_wm.main()

    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    assert ckpt["args"]["data"] == cfg.data.path
    assert ckpt["args"]["config"] == str(path)
    assert ckpt["args"]["reg"] == reg and ckpt["args"]["reg_weight"] == cfg.objective.weight
    assert ckpt["args"]["embed_dim"] == 32


def test_config_resume_matches_uninterrupted_run(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    config = str(WM_CONFIGS / "wm_lewm.yaml")
    data = _placeholder_data(tmp_path)
    common = ["--config", config, *TINY_WM_OVERRIDES, "--data", data, "--epochs", "3"]
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))

    # Same values under another config path: the file path is not part of the experiment.
    other = tmp_path / "wm_copy.yaml"
    other.write_text((WM_CONFIGS / "wm_lewm.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    resumed = [
        "--config", str(other), *TINY_WM_OVERRIDES, "--data", data, "--epochs", "3",
        "--resume", str(tmp_path / "full" / "epoch_02.pt"), "--save-dir", str(tmp_path / "resumed"),
    ]  # fmt: skip
    _train(monkeypatch, train_wm, *resumed)

    full, again = (
        torch.load(tmp_path / name / "epoch_03.pt", map_location="cpu")["model"]
        for name in ("full", "resumed")
    )
    assert all(torch.equal(full[key], again[key]) for key in full)


@pytest.mark.parametrize("rep", ["cls", "patches"])
def test_v2_bundle_exports_and_loads_with_from_pretrained(monkeypatch, tmp_path, rep):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    data = _placeholder_data(tmp_path)
    run = tmp_path / "run"
    _train(
        monkeypatch, train_wm, "--data", data, "--frameskip", "1", "--rep", rep,
        "--epochs", "1", "--save-dir", str(run),
    )  # fmt: skip

    bundle = run / "pretrained"
    config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    assert config["format"] == "cleanjepa/v2" and config["kind"] == "world_model"
    assert config["action_dim"] == 2 and config["metadata"]["epoch"] == 1
    assert config["metadata"]["action_stats"] == {"mean": [1.0, 2.0], "std": [3.0, 4.0]}
    assert config["metadata"]["data_fingerprint"] == file_fingerprint(data)
    exported, bundle_cfg = from_pretrained(bundle, return_config=True)
    assert isinstance(exported, JEPAWorldModel) and not exported.training
    assert bundle_cfg["kind"] == "world_model"
    trained, _, _ = load_world_model(run / "epoch_01.pt")
    assert all(torch.equal(value, trained.state_dict()[key]) for key, value in exported.state_dict().items())


def test_v2_bundle_keeps_the_no_projector_architecture(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    run = tmp_path / "run"
    _train(
        monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--frameskip", "1", "--rep", "patches",
        "--no-projector", "--reg", "none", "--epochs", "1", "--save-dir", str(run),
    )  # fmt: skip
    exported, config = from_pretrained(run / "pretrained", return_config=True)
    assert isinstance(exported.projector, torch.nn.Identity)
    assert config["config"]["no_projector"] is True and config["config"]["reg"] == "none"


def test_train_wm_visreg_preset_and_resume(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = [*_toy_args(tmp_path), "--preset", "toy,visreg", "--batch-size", "8",
              "--epochs", "2", "--val-fraction", "0.1"]  # fmt: skip
    full = tmp_path / "full"
    _train(monkeypatch, train_wm, *common, "--save-dir", str(full))
    ckpt = torch.load(full / "epoch_02.pt", map_location="cpu")
    assert ckpt["args"]["reg"] == "visreg"
    rows = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    assert any("visreg_scale" in row and "visreg_shape" in row for row in rows)

    resumed = tmp_path / "resumed"
    _train(monkeypatch, train_wm, *common, "--resume", str(full / "epoch_01.pt"),
           "--save-dir", str(resumed))  # fmt: skip
    full_model = ckpt["model"]
    resumed_model = torch.load(resumed / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(full_model[key], resumed_model[key]) for key in full_model)


def test_train_wm_svreg_preset_and_resume(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = [*_toy_args(tmp_path), "--preset", "toy,svreg", "--batch-size", "8",
              "--epochs", "2", "--val-fraction", "0.1"]  # fmt: skip
    full = tmp_path / "full"
    _train(monkeypatch, train_wm, *common, "--save-dir", str(full))
    ckpt = torch.load(full / "epoch_02.pt", map_location="cpu")
    assert ckpt["args"]["reg"] == "svreg"
    rows = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    assert any("svreg_floor" in row and "svreg_proj_std" in row for row in rows)

    resumed = tmp_path / "resumed"
    _train(monkeypatch, train_wm, *common, "--resume", str(full / "epoch_01.pt"),
           "--save-dir", str(resumed))  # fmt: skip
    full_model = ckpt["model"]
    resumed_model = torch.load(resumed / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(full_model[key], resumed_model[key]) for key in full_model)


def test_v2_bundle_strips_compile_prefixes(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    monkeypatch.setattr(train_wm, "maybe_compile", lambda module, mode: _FakeCompiled(module))
    run = tmp_path / "run"
    _train(
        monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--frameskip", "1", "--epochs", "1",
        "--compile", "default", "--save-dir", str(run),
    )  # fmt: skip
    exported, _ = from_pretrained(run / "pretrained", return_config=True)
    assert not any("_orig_mod" in key for key in exported.state_dict())
    ckpt = torch.load(run / "epoch_01.pt", map_location="cpu")
    assert not any("_orig_mod" in key for key in ckpt["model"])
