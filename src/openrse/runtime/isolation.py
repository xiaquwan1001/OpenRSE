"""Run untrusted algorithm code with explicitly mounted files, offline, inside Linux Docker."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import json
import re
import stat
import subprocess
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from uuid import uuid4


class IsolationUnavailable(RuntimeError):
    """The selected isolation boundary could not start an isolated process."""


class Mount(NamedTuple):
    host: Path
    guest: str
    writable: bool = False


def validate_mount_tree(path):
    """A bind must never expose a host socket, device, junction or link to another object."""
    def verify(entry):
        info = entry.lstat()
        if (not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
                or getattr(info, "st_file_attributes", 0) & 1024):
            raise ValueError(f"Unsupported entry in isolation mount: {entry}")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise ValueError(f"Hard-linked file in isolation mount: {entry}")
    verify(path)
    if path.is_dir():
        for root, dirs, files in os.walk(path, followlinks=False, onerror=_raise):
            for name in dirs + files:
                verify(Path(root, name))


def _raise(exc):
    raise exc


def _guest_path(value):
    path = PurePosixPath(value)
    if (not path.is_absolute() or ".." in path.parts or str(path) != value or value.startswith("//")
            or any(c in value for c in (",", "\0", '"', "\n", "\r"))):
        raise ValueError(f"Invalid guest path: {value!r}")
    return path


def _docker_binary():
    # Candidate workers may run with an untrusted working directory. Never resolve a
    # Windows executable or relative PATH component from that directory.
    cwd = Path.cwd().resolve()
    for entry in os.get_exec_path():
        directory = Path(entry)
        if not directory.is_absolute() or directory.resolve() == cwd:
            continue
        path = directory / ("docker.exe" if os.name == "nt" else "docker")
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise IsolationUnavailable("Docker CLI is unavailable on the trusted host PATH.")


def resolve_image(image):
    docker = _docker_binary()
    if image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Invalid sandbox image identifier.")
    try:
        response = subprocess.run([docker, "image", "inspect", "--format", "{{.Id}}", image],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IsolationUnavailable("Docker engine did not respond.") from exc
    identifier = response.stdout.strip()
    if response.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", identifier):
        raise IsolationUnavailable(f"Could not resolve local image {image}: {response.stderr[-800:]}")
    return identifier


_current_images = ContextVar("openrse_isolation_images", default=None)
_local_runtime = ContextVar("openrse_local_runtime", default=None)
_WORKER_IMAGES = {"research": "OPENRSE_FROZEN_RESEARCH_IMAGE", "agent": "OPENRSE_FROZEN_AGENT_IMAGE"}


def _configured_images():
    research = os.environ.get("OPENRSE_SANDBOX_IMAGE", "openrse-research:cu128")
    return {"research": research, "agent": os.environ.get("OPENRSE_AGENT_IMAGE") or research}


@contextmanager
def image_scope(store):
    """Freeze tag resolution per run and reject incompatible resumes before any work."""
    configured = _configured_images()
    resolved = {tag: resolve_image(tag) for tag in set(configured.values())}
    pins = {role: resolved[tag] for role, tag in configured.items()}
    store.put_once("isolation_images", pins)
    if store.get("isolation_images") != pins:
        raise IsolationUnavailable("The selected source execution images changed since this run started.")
    token = _current_images.set(pins)
    try:
        yield pins
    finally:
        _current_images.reset(token)


def image_environment():
    pins = _current_images.get()
    return {name: pins[role] for role, name in _WORKER_IMAGES.items()} if pins else {}


def local_runtime_identity(python):
    """Probe the selected task interpreter, including one actual CUDA operation."""
    probe = """
import json, os, platform, sys, torch
assert torch.ones(1, device="cuda").item() == 1
print(json.dumps(dict(python=os.path.abspath(sys.executable), python_version=platform.python_version(),
                      torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                      platform=platform.system() + "/" + platform.machine(),
                      nccl_available=torch.distributed.is_available() and torch.distributed.is_nccl_available())))
"""
    try:
        completed = subprocess.run([python, "-I", "-B", "-c", probe], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=60)
        if completed.returncode:
            detail = completed.stderr.strip().splitlines()
            raise ValueError(detail[-1] if detail else f"exit code {completed.returncode}")
        return json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Local CUDA check failed for {python}: {exc}") from exc


@contextmanager
def execution_scope(store, scenario, local_runtime=None):
    """Keep the execution identity stable across parent/candidate jobs and resumed runs."""
    saved = store.get("config") or {}
    original = saved.get("scenario", {})
    previous = original.get("executor", "docker" if original.get("source_mode") == "source" else "local")
    if saved and previous != scenario.executor:
        raise ValueError("Run executor differs from its saved state")
    if scenario.executor == "docker":
        if store.get("local_runtime"):
            raise ValueError("A local run cannot resume with the Docker executor")
        with image_scope(store):
            yield
        return
    if store.get("isolation_images"):
        raise ValueError("A Docker run cannot resume with the local executor")
    runtime = local_runtime or local_runtime_identity(scenario.python)
    store.put_once("local_runtime", runtime)
    if store.get("local_runtime") != runtime:
        raise ValueError("Local task environment changed since this run started")
    token = _local_runtime.set(runtime)
    try:
        yield
    finally:
        _local_runtime.reset(token)


def local_runtime():
    return _local_runtime.get()


def _selected_image(role):
    pins = _current_images.get()
    if pins:
        return pins[role]
    inherited = os.environ.get(_WORKER_IMAGES[role])
    if inherited:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", inherited):
            raise IsolationUnavailable("Invalid frozen worker image identifier.")
        return inherited
    return _configured_images()[role]


def research_image():
    return _selected_image("research")


def agent_image():
    return _selected_image("agent")


def check_source_runtime(*, gpu):
    """Exercise both the real guest script entrypoint and requested compute device."""
    script = "import torch; print((torch.ones(1,device='cuda')+1).item())" if gpu else "import torch; print((torch.ones(1)+1).item())"
    try:
        result = run_isolated(["python", "-c", script], [], cwd="/tmp", gpu=gpu,
                              timeout=60, capture_output=True)
        if result.stdout.strip() != "2.0":
            raise ValueError("Unexpected compute device probe output.")
        run_isolated(["/bin/bash", "-c", "python -V"], [], cwd="/tmp", gpu=False,
                     image=agent_image(), timeout=30, capture_output=True)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        raise ValueError(f"Source isolation unavailable: {exc}") from exc


def gpu_device(device):
    """Map a logical gpu:N device to the host index accepted by Docker."""
    if not isinstance(device, str) or not re.fullmatch(r"gpu:(0|[1-9][0-9]*)", device):
        raise ValueError("GPU device must use the gpu:N form")
    index = int(device.split(":", 1)[1])
    if index > 63:
        raise ValueError("GPU device index is out of range")
    return index


def run_isolated(argv, mounts, *, cwd, gpu, env=None, timeout=None, capture_output=False, check=True, image=None,
                 device=None):
    """Mount only task material. A missing engine, image or GPU always fails closed."""
    if not argv or not all(isinstance(arg, str) and "\0" not in arg for arg in argv):
        raise ValueError("An explicit guest argument vector is required.")
    docker = _docker_binary()
    image = image or research_image()
    if image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Invalid sandbox image identifier.")
    name = "openrse-" + uuid4().hex
    flags = [docker, "run", "--pull=never", "--name", name, "--init",
             "--read-only", "--network", "none", "--cap-drop", "ALL",
             "--security-opt", "no-new-privileges", "--pids-limit", "512",
             "--shm-size", "1g", "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g,mode=1777",
             "--user", f"{os.getuid()}:{os.getgid()}" if os.name == "posix" else "0:0",
             "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1"]
    if gpu:
        if device is None:
            flags.extend(["--gpus", "all"])
        else:
            flags.extend(["--gpus", f"device={gpu_device(device)}"])
    elif device is not None:
        raise ValueError("A GPU device was requested for a CPU-only isolated run")
    mounted = set()
    for mount in mounts:
        guest = _guest_path(mount.guest)
        if len(guest.parts) < 2 or guest.parts[1] in {"dev", "proc", "sys", "etc", "usr", "bin", "var", "run", "lib", "opt", "sbin"} or guest in mounted:
            raise ValueError(f"Invalid isolation mount destination: {guest}")
        mounted.add(guest)
        path = Path(mount.host).absolute()
        if any(p.is_symlink() or (getattr(p.lstat(), "st_file_attributes", 0) & 1024) for p in (path, *path.parents)):
            raise ValueError("Mount path traverses a link or reparse point.")
        if path == Path(path.anchor):
            raise ValueError("A host filesystem root cannot be mounted.")
        validate_mount_tree(path)
        if any(c in str(path) for c in (",", '"', "\n", "\r")):
            raise ValueError("Unsupported character in isolation mount path.")
        mode = ",bind-recursive=disabled" if mount.writable else ",readonly,bind-recursive=disabled"
        flags.extend(["--mount", f"type=bind,src={path},dst={guest}{mode}"])
    _guest_path(cwd)
    for key, value in (env or {}).items():
        if not key.isidentifier() or not isinstance(value, str):
            raise ValueError("Invalid explicit guest environment.")
        flags.extend(["--env", f"{key}={value}"])
    # An in-container limit also bounds jobs whose controller is forcibly terminated.
    seconds = float(timeout) if timeout is not None else 86400
    if not 0 < seconds <= 604800:
        raise ValueError("Invalid isolation timeout.")
    image_id = resolve_image(image)
    flags.extend(["--workdir", cwd, "--entrypoint", "/usr/bin/timeout", image_id,
                  "--kill-after=3", "--", f"{seconds}s", *argv])
    try:
        result = subprocess.run(flags, capture_output=capture_output, text=True, encoding="utf-8",
                                errors="replace", timeout=seconds + 15)
        if result.returncode in {125, 126, 127}:
            # The CLI shares status codes with the guest. Consult the daemon, outside
            # the container, before attributing these codes to an environment failure.
            inspected = subprocess.run([docker, "inspect", "--format", "{{json .State}}", name],
                                       capture_output=True, text=True, timeout=15)
            state = json.loads(inspected.stdout) if inspected.returncode == 0 else {}
            if state.get("Status") != "exited" or state.get("Error") or state.get("ExitCode") != result.returncode:
                raise IsolationUnavailable("Docker could not start the isolated process: " + (result.stderr or "")[-2000:])
    finally:
        subprocess.run([docker, "rm", "--force", name], capture_output=True, timeout=15)
    result.image_id = image_id
    for mount in mounts:
        if mount.writable:
            validate_mount_tree(Path(mount.host))
    if check:
        result.check_returncode()
    return result
