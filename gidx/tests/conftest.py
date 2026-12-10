import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(__file__))

from make_run import make_run   # noqa: E402


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    """(folder, arrays) of a run with every file."""
    folder = tmp_path_factory.mktemp("run")
    return str(folder), make_run(str(folder))


@pytest.fixture()
def model(run):
    import gidx
    m = gidx.gid_model(run[0])
    yield m
    m.close()


@pytest.fixture()
def arrays(run):
    return run[1]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt
    plt.close("all")
