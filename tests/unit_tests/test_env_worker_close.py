# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``EnvWorker.close`` releases env-side hardware on shutdown.

Without it the run just ends and the worker is torn down, so the UR5e
``servoStop``/``stopScript``/``disconnect`` sequence never runs and the control
script stays live on the arm, locking it out of the next process.
"""

from unittest.mock import MagicMock

import pytest

from rlinf.workers.env.env_worker import EnvWorker

# Deliberately no sys.modules stubbing of gymnasium / rlinf.envs.wrappers here.
# test_overlap_env_bootstrap.py installs MagicMocks for those, which leaks into
# every later test file in the same session and breaks collection of the ones
# that need the real modules. EnvWorker imports fine without the stubs.


class _StubEnv:
    def __init__(self, boom: bool = False):
        self.closed = 0
        self._boom = boom

    def close(self):
        if self._boom:
            raise RuntimeError("controller offline")
        self.closed += 1


@pytest.fixture
def worker():
    """A bare EnvWorker: close() must not depend on init_worker having run."""
    w = object.__new__(EnvWorker)
    w.env_list = []
    w.eval_env_list = []
    w._logger = MagicMock()
    w._stacklevel = 1
    return w


def test_close_closes_train_and_eval_envs(worker):
    """Both lists: eval envs hold their own controller and camera handles."""
    train, evaluation = _StubEnv(), _StubEnv()
    worker.env_list = [train]
    worker.eval_env_list = [evaluation]

    assert worker.close() == 2
    assert train.closed == 1
    assert evaluation.closed == 1


def test_close_continues_after_a_failing_env(worker):
    """Aborting on the first bad handle would leave the rest connected."""
    boom, good = _StubEnv(boom=True), _StubEnv()
    worker.env_list = [boom, good]

    assert worker.close() == 1
    assert good.closed == 1


def test_close_on_a_worker_with_no_envs_is_a_noop(worker):
    """Shutdown can run before init_worker populated either list."""
    assert worker.close() == 0
