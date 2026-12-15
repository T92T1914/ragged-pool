"""Count the host waits in one call of each admission path.

COMPLETE_CALL.md asks that the four byte status copy be the only host wait left
in a forward call on the parallel path. With torch.cuda.set_sync_debug_mode("warn")
every synchronization that passes through c10's CUDA functions writes one warning.
A call made through torch.ops writes that warning to the C++ error stream and
raises no Python warning, so the calls run in a child process and this script
counts the warning lines the child writes between two markers around each call.
The mode sees only synchronizations that pass through those functions. The
profiler timeline of the study is the check that no other wait remains.
"""
import argparse
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

WARNING = "called a synchronizing CUDA operation"
SERIAL, PARALLEL = 0, 1

# A block of the parallel check covers up to 2048 entries. A forward call on the
# first shape reads 1281, a grid of one block, and its backward call reads 2305,
# a grid of two. The second shape is at the documented bounds, a grid of 259
# blocks in forward and 267 in backward.
CHILD = r"""
import sys
import torch
import ragged_pool_cuda

SHAPES = {"singletons": ([1] * 128, 8), "full batch float32": ([32] * 128, 128)}
route_forward = torch.ops.ragged_pool_cuda._route_forward.default
route_backward = torch.ops.ragged_pool_cuda._route_backward.default
torch.cuda.set_device(0)
for name, (lengths, width) in SHAPES.items():
    generator = torch.Generator().manual_seed(72900)
    count = sum(lengths)
    values = ((torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * 6).float().cuda()
    logits = ((torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * 6).float().cuda()
    upstream = ((torch.rand(len(lengths), width, generator=generator, dtype=torch.float64) * 2 - 1) * 6).float().cuda()
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0).cuda()
    for admission in (0, 1):
        for operation in ("forward", "backward"):
            if operation == "forward":
                call = lambda: route_forward(values, logits, offsets, admission, 0)
            else:
                call = lambda: route_backward(upstream, values, logits, offsets, admission, 0)
            call()  # The first call loads the kernels outside the counted span.
            torch.cuda.synchronize()
            label = f"{name}|{count}|{width}|{len(lengths)}|{admission}|{operation}"
            print(f"BEGIN {label}", file=sys.stderr, flush=True)
            torch.cuda.set_sync_debug_mode("warn")
            call()
            torch.cuda.set_sync_debug_mode("default")
            print(f"END {label}", file=sys.stderr, flush=True)
            torch.cuda.synchronize()
print("CHILD DONE", flush=True)
"""


def admission_items(groups, count, width, backward):
    """The entries one admission reads, as COMPLETE_CALL.md counts them."""
    return (groups + 1) + count * width + count + (groups * width if backward else 0)


def admission_blocks(items):
    return max(1, min(512, -(-items // 2048)))


def count_waits():
    """Run the child and return one record for each call it made."""
    completed = subprocess.run([sys.executable, "-I", "-c", CHILD], capture_output=True, text=True,
                               timeout=600, check=False)
    if completed.returncode != 0 or "CHILD DONE" not in completed.stdout:
        raise AssertionError(f"The child exited {completed.returncode}: {completed.stderr[-2000:]}")
    records, current, lines = [], None, []
    for line in completed.stderr.splitlines():
        if line.startswith("BEGIN "):
            if current is not None:
                raise AssertionError(f"BEGIN inside {current}")
            current, lines = line[len("BEGIN "):], []
        elif line.startswith("END "):
            if current is None or line[len("END "):] != current:
                raise AssertionError(f"Unmatched {line}")
            name, count, width, groups, admission, operation = current.split("|")
            count, width, groups, admission = int(count), int(width), int(groups), int(admission)
            items = admission_items(groups, count, width, operation == "backward")
            records.append({"shape": name, "groups": groups, "items_read": items,
                            "parallel_grid_blocks": admission_blocks(items),
                            "admission": "parallel" if admission == PARALLEL else "serial",
                            "operation": operation,
                            "sync_warnings": sum(WARNING in text for text in lines),
                            "lines_between_markers": len(lines)})
            current = None
        elif current is not None:
            lines.append(line)
    if current is not None:
        raise AssertionError(f"No END for {current}")
    if len(records) != 8:
        raise AssertionError(f"Expected 8 calls, found {len(records)}")
    return records


def identity(wheel):
    import torch
    import ragged_pool_cuda as package
    installed = distribution("ragged-pool-cuda")
    imported = Path(package.__file__).resolve(strict=True)
    libraries = list(imported.parent.glob("_C*.pyd")) + list(imported.parent.glob("_C*.so"))
    if len(libraries) != 1:
        raise AssertionError("Expected one installed CUDA native library")
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if re.fullmatch(r"ragged_pool_cuda/_C[^/]*\.(pyd|so)", name)]
        if len(members) != 1 or archive.read(members[0]) != libraries[0].read_bytes():
            raise AssertionError("The installed native library differs from the --wheel file")
    properties = torch.cuda.get_device_properties(0)
    return {"package_version": installed.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "device": properties.name, "capability": [properties.major, properties.minor],
            "native_library_sha256": sha256(libraries[0].read_bytes()).hexdigest(),
            "wheel": {"name": wheel.name, "sha256": sha256(wheel.read_bytes()).hexdigest()}}


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON record path")
    parser.add_argument("--source-revision", required=True, help="Commit the wheel was built from")
    parser.add_argument("--wheel", type=Path, required=True, help="The installed wheel file")
    arguments = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", arguments.source_revision):
        parser.error("The source revision must be a complete lowercase SHA1 identifier")
    if arguments.output.exists() or arguments.output.is_symlink():
        parser.error("The output record must be new")
    if not arguments.wheel.is_file():
        parser.error("The wheel must be an existing file")
    records = count_waits()
    held = all(record["sync_warnings"] == 1 for record in records)
    record = {"record": "admission host waits", "source_revision": arguments.source_revision,
              "mode": 'torch.cuda.set_sync_debug_mode("warn")', "warning_text": WARNING,
              "expected_per_call": 1, "every_call_waited_once": held,
              "environment": identity(arguments.wheel), "calls": records}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=1, allow_nan=False) + "\n")
    if not held:
        raise SystemExit(f"A call did not wait on the host exactly once: {records}")
    print(f"SYNC CHECK PASSED, {len(records)} calls each waited on the host once, wrote {arguments.output}")


if __name__ == "__main__":
    main()
