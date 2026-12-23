"""Helpers for running training and evaluation from notebooks/colab_runner.ipynb.

Datasets are stored once as zip archives on Google Drive and extracted to the
local disk of the runtime at every session, so images are never read from
Drive. Run outputs (checkpoints, logs and environment records) are written to
Drive, under ``<base_dir>/runs/<aggregation>/<run_name>``; the results of the
network without fine-tuning go to ``<base_dir>/runs/pretrained/gap_<crop>``.
"""

import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

DEFAULT_DATA_DIR = Path("/content/data")
DEFAULT_STAGING_DIR = Path("/content/zips")
AGGREGATIONS = ("gap", "gem", "netvlad", "salad")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SVOX_CONDITIONS = ("snow", "rain", "sun", "night", "overcast")
EXPECTED_FOLDERS = {
    "gsv_xs": ("gsv_xs/train",),
    "sf_xs": ("sf_xs/test/database", "sf_xs/test/queries"),
    "tokyo_xs": ("tokyo_xs/test/database", "tokyo_xs/test/queries"),
    "svox": ("svox/images/test/gallery",)
    + tuple(f"svox/images/test/queries_{condition}" for condition in SVOX_CONDITIONS),
}
# Arguments set by this module; passing them through extra_args is an error.
MANAGED_ARGS = (
    "--mode", "--output-dir", "--resume", "--checkpoint", "--train-dir", "--data-root",
    "--aggregation", "--eval-pretrained",
)
RUN_NAME_PATTERN = re.compile(
    r"^(?P<aggregation>[a-z]+)_(?P<strategy>[A-Za-z0-9.+-]+)_"
    r"(?P<description>[A-Za-z0-9.+_-]+)_s(?P<seed>\d+)$"
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def prepare_data(base_dir, data_dir=DEFAULT_DATA_DIR, staging_dir=DEFAULT_STAGING_DIR):
    """Make every dataset available under ``data_dir`` and print image counts.

    Missing archives are downloaded once to ``<base_dir>/datasets``. Each
    archive is copied to the local disk and extracted, unless the dataset is
    already extracted in ``data_dir``.
    """
    zip_dir = Path(base_dir) / "datasets"
    data_dir, staging_dir = Path(data_dir), Path(staging_dir)
    zip_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for name in EXPECTED_FOLDERS:
        drive_zip = zip_dir / f"{name}.zip"
        if not drive_zip.is_file():
            _download_to_drive(name, drive_zip, staging_dir)
        if _is_extracted(name, data_dir):
            print(f"{name}: already extracted in {data_dir}, skipped")
            continue
        _extract(name, drive_zip, data_dir, staging_dir)
    return check_layout(data_dir)


def check_layout(data_dir=DEFAULT_DATA_DIR, folders=None):
    """Print the number of images in each expected folder and return the counts."""
    data_dir = Path(data_dir)
    folders = folders or [folder for group in EXPECTED_FOLDERS.values() for folder in group]
    counts = {folder: _count_images(data_dir / folder) for folder in folders}
    width = max(len(folder) for folder in folders)
    for folder, count in counts.items():
        status = "MISSING" if count is None else f"{count:>8} images"
        print(f"{folder:<{width}}  {status}")
    problems = [folder for folder, count in counts.items() if not count]
    if problems:
        raise RuntimeError(f"Missing or empty dataset folders under {data_dir}: {problems}")
    return counts


def _count_images(folder):
    if not folder.is_dir():
        return None
    return sum(
        1
        for path in folder.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )


def _marker(name, data_dir):
    return data_dir / f".{name}.extracted"


def _is_extracted(name, data_dir):
    return _marker(name, data_dir).is_file() and all(
        (data_dir / folder).is_dir() for folder in EXPECTED_FOLDERS[name]
    )


def _copy_atomically(source, destination):
    partial = destination.with_name(destination.name + ".part")
    shutil.copyfile(source, partial)
    partial.replace(destination)


def _download_to_drive(name, drive_zip, staging_dir):
    import download_datasets

    print(f"{name}: archive not found in {drive_zip.parent}, downloading it once")
    local_zip = staging_dir / f"{name}.zip"
    partial = local_zip.with_name(local_zip.name + ".part")
    download_datasets.download_zip(name, partial)
    if not zipfile.is_zipfile(partial):
        partial.unlink()
        raise RuntimeError(f"The downloaded file for {name} is not a valid zip archive")
    partial.replace(local_zip)
    print(f"{name}: saving archive to {drive_zip}")
    _copy_atomically(local_zip, drive_zip)


def _extract(name, drive_zip, data_dir, staging_dir):
    local_zip = staging_dir / f"{name}.zip"
    if not local_zip.is_file():
        print(f"{name}: copying archive from Drive to {staging_dir}")
        _copy_atomically(drive_zip, local_zip)
    top_level = {folder.split("/")[0] for folder in EXPECTED_FOLDERS[name]}
    for folder in top_level:
        shutil.rmtree(data_dir / folder, ignore_errors=True)
    print(f"{name}: extracting to {data_dir}")
    shutil.unpack_archive(local_zip, extract_dir=data_dir)
    missing = [folder for folder in EXPECTED_FOLDERS[name] if not (data_dir / folder).is_dir()]
    if missing:
        raise RuntimeError(f"{name}: unexpected archive layout, missing {missing}")
    _marker(name, data_dir).touch()
    local_zip.unlink()


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train(base_dir, aggregation, run_name, extra_args="", data_dir=DEFAULT_DATA_DIR):
    """Train one run, resuming from ``last.pt`` when the run directory has one."""
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"Aggregation must be one of {AGGREGATIONS}, got {aggregation!r}")
    match = RUN_NAME_PATTERN.match(run_name or "")
    if match is None or match["aggregation"] != aggregation:
        raise ValueError(
            "The run name must follow <aggregation>_<strategy>_<description>_s<seed> "
            f"and start with '{aggregation}_', e.g. {aggregation}_l3_lr3e-4_s42; "
            f"got {run_name!r}"
        )
    data_dir = Path(data_dir)
    _require_folders(data_dir, EXPECTED_FOLDERS["gsv_xs"])
    extra = _split_extra_args(extra_args)
    run_dir = Path(base_dir) / "runs" / aggregation / run_name

    cli = [
        "--mode", "train",
        "--train-dir", str(data_dir / "gsv_xs/train"),
        "--data-root", str(data_dir),
        "--output-dir", str(run_dir),
        "--aggregation", aggregation,
        *extra,
    ]

    last_checkpoint = run_dir / "last.pt"
    if last_checkpoint.is_file():
        cli += ["--resume", str(last_checkpoint)]
    resolved = _resolve_args(cli)
    if int(match["seed"]) != resolved["seed"]:
        raise ValueError(
            f"The run name ends with s{match['seed']} but the run uses --seed {resolved['seed']}"
        )
    completed = _completed_epochs(run_dir)
    if last_checkpoint.is_file():
        if completed is not None and completed >= resolved["epochs"]:
            print(
                f"{run_name} has already completed {completed} epochs; "
                "set --epochs to a larger total to continue training "
                "(only possible with --scheduler none)."
            )
            return
        print(f"Resuming from {last_checkpoint} (completed epochs: {completed})")
    else:
        print(f"Starting a new run in {run_dir}")
    _launch(run_dir, "train", cli, resolved, "train.log")


def evaluate(base_dir, checkpoint, extra_args="", data_dir=DEFAULT_DATA_DIR):
    """Evaluate a checkpoint and write results.json next to it.

    ``checkpoint`` is either an absolute path or a path relative to
    ``<base_dir>/runs``, e.g. ``gem/gem_l3_lr3e-4_s42/best.pt``.
    """
    if not checkpoint:
        raise ValueError("Set the checkpoint to evaluate, e.g. gem/<run>/best.pt")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = Path(base_dir) / "runs" / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    run_dir = checkpoint.parent

    cli = [
        "--mode", "evaluate",
        "--data-root", str(data_dir),
        "--checkpoint", str(checkpoint),
        "--output-dir", str(run_dir),
        *_split_extra_args(extra_args),
    ]
    _launch_evaluation(run_dir, cli, data_dir)


def evaluate_pretrained(base_dir, crop_layer="conv5", extra_args="", data_dir=DEFAULT_DATA_DIR):
    """Evaluate ImageNet ResNet18 + GAP without fine-tuning.

    ``crop_layer`` is ``conv5`` (final convolutional feature map, 512-d),
    ``conv4`` (256-d) or ``both``.
    """
    if crop_layer not in ("conv4", "conv5", "both"):
        raise ValueError(f"The crop layer must be conv4, conv5 or both, got {crop_layer!r}")
    output_dir = Path(base_dir) / "runs" / "pretrained"
    for crop in ("conv4", "conv5") if crop_layer == "both" else (crop_layer,):
        cli = [
            "--mode", "evaluate",
            "--data-root", str(data_dir),
            "--eval-pretrained", crop,
            "--output-dir", str(output_dir),
            *_split_extra_args(extra_args),
        ]
        # main.py appends gap_<crop> to the output directory.
        _launch_evaluation(output_dir / f"gap_{crop}", cli, data_dir)


def _launch_evaluation(run_dir, cli, data_dir):
    resolved = _resolve_args(cli)
    _require_folders(
        Path(data_dir),
        [folder for name in resolved["eval_datasets"] for folder in EXPECTED_FOLDERS[name]],
    )
    _launch(run_dir, "evaluate", cli, resolved, "eval.log")
    print(f"Results saved to {run_dir / 'results.json'}")


def describe_runtime():
    """Print the GPU, the CPU count and the installed torch version."""
    versions = _package_versions()
    print(f"GPU: {_gpu_name() or 'none'}")
    print(f"CPU count: {os.cpu_count()}")
    print(f"torch {versions.get('torch')}, torchvision {versions.get('torchvision')}, "
          f"CUDA {versions.get('cuda')}")


def _require_folders(data_dir, folders):
    missing = [folder for folder in folders if not (data_dir / folder).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset folders under {data_dir}: {missing}; run the data cell first"
        )


def _split_extra_args(extra_args):
    extra = shlex.split(extra_args or "")
    for token in extra:
        flag = token.split("=", 1)[0]
        if flag in MANAGED_ARGS:
            raise ValueError(f"{flag} is set by the notebook and cannot be passed in the extra arguments")
    return extra


_RESOLVE_CODE = (
    "import json, sys\n"
    "sys.argv[0] = 'main.py'\n"
    "from parser import parse_args\n"
    "print(json.dumps(vars(parse_args(sys.argv[1:])), default=str))\n"
)


def _resolve_args(cli):
    """Parse ``cli`` with the parser of main.py and return the resolved values."""
    result = subprocess.run(
        [sys.executable, "-c", _RESOLVE_CODE, *cli],
        cwd=REPO_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = result.stderr.strip().splitlines()
        raise ValueError(message[-1] if message else "Invalid arguments for main.py")
    return json.loads(result.stdout)


def _completed_epochs(run_dir):
    history_path = run_dir / "training_history.json"
    if not history_path.is_file():
        return None
    history = json.loads(history_path.read_text()).get("history", [])
    return max((entry["epoch"] for entry in history), default=0)


# ---------------------------------------------------------------------------
# Process execution and environment records
# ---------------------------------------------------------------------------

def _launch(run_dir, mode, cli, resolved, log_name):
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "main.py", *cli]
    env_path = run_dir / "env.json"
    record = json.loads(env_path.read_text()) if env_path.is_file() else {"launches": []}
    launch = _environment(command, mode, resolved)
    record["launches"].append(launch)
    _write_json(env_path, record)

    print(f"Command: {launch['command']}", flush=True)
    log_path = run_dir / log_name
    try:
        return_code = _stream(command, log_path)
    except KeyboardInterrupt:
        return_code = "interrupted"
    launch["finished_at"] = _now()
    launch["return_code"] = return_code
    _write_json(env_path, record)

    if return_code == "interrupted":
        print("Interrupted. Run the cell again to resume from the last saved epoch.")
    elif return_code != 0:
        raise RuntimeError(f"main.py exited with code {return_code}; full log in {log_path}")


def _stream(command, log_path):
    """Run ``command``, echoing its output line by line and appending it to ``log_path``."""
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "a") as log:
        log.write(f"\n=== {_now()} {shlex.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.write(f"=== {_now()} interrupted\n")
            raise


def _environment(command, mode, resolved):
    versions = _package_versions()
    return {
        "mode": mode,
        "started_at": _now(),
        "command": shlex.join(command),
        "resolved_args": resolved,
        "gpu": _gpu_name(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": versions.get("torch"),
        "torchvision": versions.get("torchvision"),
        "cuda": versions.get("cuda"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }


def _gpu_name():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _package_versions():
    code = (
        "import json, torch, torchvision\n"
        "print(json.dumps({'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, 'cuda': torch.version.cuda}))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return json.loads(result.stdout) if result.returncode == 0 else {}


def _git(*args):
    result = subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path, data):
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)
