"""Identify the saved experiment and keep new run files separate."""
import hashlib
import json
import tempfile
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "checks/reference.json"
HEADS = Path("local-data/checkpoints")
PREDICTIONS = Path("local-data/test_predictions.csv")
FEATURES = Path("local-data/features")
RUNS = Path("local-data/runs")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_reference():
    for name, expected in json.loads(REFERENCE.read_text()).items():
        path = Path(name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or modified reference file: {path}")


def new_run(directory, prefix):
    if directory is None:
        RUNS.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix + "-", dir=RUNS))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def new_output(path, prefix, filename):
    output = Path(path) if path else new_run(None, prefix) / filename
    if output.exists() or output.is_symlink() or output.resolve() == PREDICTIONS.resolve():
        raise FileExistsError(f"Choose an unused output path, refusing to replace {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output
