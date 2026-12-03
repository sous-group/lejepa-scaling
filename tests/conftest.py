"""Test fixtures. The previous repository is used only as a comparison oracle, never at runtime."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # tests only; runtime modules import each other as plain top-level modules
REFERENCE = Path(os.environ.get('LE_VJEPA_SCALING_REFERENCE_REPO', '/path/to/your/reference-implementation'))


def load_reference(relative: str, module_name: str, prerequisites=()):
    """Load one file of the previous repository as a standalone module (comparison oracle)."""
    for pre_relative, pre_name in prerequisites:
        if pre_name not in sys.modules:
            load_reference(pre_relative, pre_name)
    path = REFERENCE / relative
    if not path.is_file():
        pytest.skip(f'reference source unavailable: {path}')
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def reference():
    return load_reference


@pytest.fixture(scope='session')
def torch_module():
    return pytest.importorskip('torch')


def pytest_addoption(parser):
    parser.addoption('--skip-heavy', action='store_true', help='skip multi-hundred-MB hashing checks')


@pytest.fixture
def heavy_ok(request):
    if request.config.getoption('--skip-heavy'):
        pytest.skip('heavy check skipped')
