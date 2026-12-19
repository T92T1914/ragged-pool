"""Build the CUDA companion's source distribution and check that it ships every evidence record.

The build runs the pinned setuptools backend on a copy of `cuda` without `setup.py`.
That file only declares the native extension and refuses any torch but 2.9.1+cu128,
and the records an sdist holds come from `MANIFEST.in`, so the check needs no CUDA
torch, no nvcc and no graphics card.
"""
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "cuda"
BUILD = "import sys\nfrom setuptools.build_meta import build_sdist\nprint(build_sdist(sys.argv[1]))\n"
LEFT_OUT = ("setup.py", "__pycache__", "*.egg-info", "build", "dist")


def build_sdist(source, dist):
    """Return the archive built from a copy of `source`, which stays untouched."""
    with tempfile.TemporaryDirectory() as work:
        copy = Path(work) / "cuda"
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns(*LEFT_OUT))
        result = subprocess.run([sys.executable, "-I", "-c", BUILD, str(dist)], cwd=copy,
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("sdist build failed\n" + result.stdout + result.stderr)
        name = result.stdout.strip().splitlines()[-1]
    return Path(dist) / name


def shipped_evidence(archive):
    with tarfile.open(archive) as source:
        names = [PurePosixPath(member.name) for member in source.getmembers() if member.isfile()]
    return {PurePosixPath(*name.parts[2:]).as_posix() for name in names
            if len(name.parts) > 2 and name.parts[1] == "evidence"}


def recorded_evidence(source):
    evidence = Path(source) / "evidence"
    return {path.relative_to(evidence).as_posix() for path in evidence.rglob("*") if path.is_file()}


class CudaSourceDistributionTests(unittest.TestCase):
    def test_companion_sdist_ships_every_evidence_record(self):
        expected = recorded_evidence(CUDA)
        self.assertTrue(expected)
        with tempfile.TemporaryDirectory() as dist:
            shipped = shipped_evidence(build_sdist(CUDA, dist))
        self.assertEqual(sorted(expected - shipped), [])
        self.assertEqual(shipped, expected)

    def test_a_record_the_manifest_leaves_out_is_reported(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "cuda"
            shutil.copytree(CUDA, source, ignore=shutil.ignore_patterns(*LEFT_OUT))
            manifest = source / "MANIFEST.in"
            lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
            dropped = next(line for line in lines if line.startswith("include evidence/"))
            manifest.write_text("".join(line for line in lines if line != dropped), encoding="utf-8")
            dist = Path(work) / "dist"
            dist.mkdir()
            shipped = shipped_evidence(build_sdist(source, dist))
            missing = sorted(recorded_evidence(source) - shipped)
        self.assertEqual(missing, [PurePosixPath(dropped.split()[1]).relative_to("evidence").as_posix()])


if __name__ == "__main__":
    unittest.main()
