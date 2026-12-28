"""Shared test utilities for notebooks 02 (YOLO detection) and 03 (YOLO segmentation).

* ``load_label_lib`` executes the notebook cell tagged ``yolo-label-lib`` (pure
  parsing/geometry code, no Ultralytics) so unit tests check the exact code the
  notebooks run.
* ``run_notebook`` executes a notebook with nbclient after injecting parameters
  below the cell tagged ``parameters`` (papermill convention), like the
  notebook 05 and 07 tests.
* ``offline_environment`` blocks non-loopback network access in the kernel via a
  ``sitecustomize`` module, hides every GPU and keeps Ultralytics settings in a
  temporary folder.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB02 = REPO_ROOT / "notebooks" / "02_train_yolo_object_detection.ipynb"
NB03 = REPO_ROOT / "notebooks" / "03_train_yolo_instance_segmentation.ipynb"
FIXTURE_SCRIPT = REPO_ROOT / "notebooks" / "fixtures" / "yolo_geometry" / "make_yolo_geometry_fixture.py"
TIMEOUT_PER_CELL = 900

NETBLOCK = textwrap.dedent('''
    """Offline test guard: refuse any network connection that is not loopback."""
    import socket

    _LOCAL = {"127.0.0.1", "::1", "localhost", "0.0.0.0", None, ""}
    _connect = socket.socket.connect
    _connect_ex = socket.socket.connect_ex
    _getaddrinfo = socket.getaddrinfo


    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL:
            raise OSError(f"offline test: network access to {address[0]!r} is blocked")


    def connect(self, address):
        _check(self, address)
        return _connect(self, address)


    def connect_ex(self, address):
        _check(self, address)
        return _connect_ex(self, address)


    def getaddrinfo(host, *args, **kwargs):
        if host not in _LOCAL:
            raise socket.gaierror(f"offline test: DNS lookup of {host!r} is blocked")
        return _getaddrinfo(host, *args, **kwargs)


    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
''')


def offline_environment(tmp_path: Path, monkeypatch) -> Path:
    guard_dir = tmp_path / "netblock"
    guard_dir.mkdir()
    (guard_dir / "sitecustomize.py").write_text(NETBLOCK, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(guard_dir)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    # "-1" hides every GPU like "", but survives on Windows, where an empty
    # environment value is dropped from child processes such as the kernel.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("IMAGESCV_NB_REPO_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics_config"))
    monkeypatch.setenv("YOLO_OFFLINE", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    return tmp_path


def load_fixture_module():
    spec = importlib.util.spec_from_file_location("make_yolo_geometry_fixture", FIXTURE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def label_lib_source(notebook: Path) -> str:
    import nbformat

    nb = nbformat.read(notebook, as_version=4)
    cells = [c for c in nb.cells if "yolo-label-lib" in c.metadata.get("tags", [])]
    assert len(cells) == 1, f"{notebook.name}: expected one cell tagged yolo-label-lib"
    return cells[0].source


def load_label_lib(notebook: Path = NB02) -> dict:
    """Execute the yolo-label-lib cell in a namespace with the imports it expects."""
    import numpy as np
    import yaml
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    import imagescv_nb  # notebooks/_shared, put on sys.path by conftest.py

    namespace = {"math": math, "np": np, "yaml": yaml, "Image": Image, "ImageDraw": ImageDraw,
                 "ImageFont": ImageFont, "ImageOps": ImageOps, "Path": Path, "nbh": imagescv_nb,
                 "__name__": "yolo_label_lib"}
    exec(compile(label_lib_source(notebook), f"{notebook.name}:yolo-label-lib", "exec"), namespace)
    return namespace


def run_notebook(notebook: Path, workdir: Path, params: dict):
    """Execute ``notebook`` with injected parameters; returns (stdout text, executed notebook)."""
    import nbclient
    import nbformat

    nb = nbformat.read(notebook, as_version=4)
    index = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    lines = [f"# Injected by tests ({Path(__file__).name})"] + [f"{k} = {v!r}" for k, v in params.items()]
    injected = nbformat.v4.new_code_cell("\n".join(lines))
    injected.metadata["tags"] = ["injected-parameters"]
    nb.cells.insert(index + 1, injected)
    run_dir = workdir / "run"
    run_dir.mkdir(exist_ok=True)
    client = nbclient.NotebookClient(nb, timeout=TIMEOUT_PER_CELL, kernel_name="python3",
                                     resources={"metadata": {"path": str(run_dir)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, workdir / f"executed_{notebook.stem}.ipynb")
    return notebook_text(nb), nb


def notebook_text(nb) -> str:
    text = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                text.append(output.get("text", ""))
            elif output.get("output_type") == "error":
                text.append("\n".join(output.get("traceback", [])))
    return "".join(text)


def python_has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


__all__ = ["REPO_ROOT", "NB02", "NB03", "FIXTURE_SCRIPT", "offline_environment", "load_fixture_module",
           "load_label_lib", "label_lib_source", "run_notebook", "notebook_text", "python_has", "sys"]
