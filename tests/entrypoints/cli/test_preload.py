# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm preload` CLI subcommand (no GPU, no daemon)."""

import multiprocessing
import os
from types import SimpleNamespace

import pytest

from vllm.config import ParallelConfig
from vllm.distributed import parallel_state
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.cli import preload
from vllm.model_executor.model_loader.weight_cache.daemon import (
    _configure_custom_all_reduce,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import multiproc_executor


class _Spawn(Exception):
    pass


def _env_when_daemons_spawn(monkeypatch, tp_size: int) -> str | None:
    """Run `vllm preload` up to the point where it spawns the daemons and
    return `OMP_NUM_THREADS` as the daemons would inherit it."""
    parser = FlexibleArgumentParser()
    preload.PreloadSubcommand.add_cli_args(parser)
    args = parser.parse_args(
        ["--model", "facebook/opt-125m", "--tensor-parallel-size", str(tp_size)]
    )
    config = SimpleNamespace(
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size, distributed_executor_backend="mp"
        ),
        speculative_config=None,
    )
    seen: dict[str, str | None] = {}

    def get_context(method):
        seen["omp"] = os.environ.get("OMP_NUM_THREADS")
        raise _Spawn

    monkeypatch.setattr(EngineArgs, "create_engine_config", lambda *a, **k: config)
    monkeypatch.setattr(preload, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(multiprocessing, "get_context", get_context)
    # A CUDA-like platform and a fixed CPU budget, without touching torch.
    monkeypatch.setattr(
        multiproc_executor, "current_platform", SimpleNamespace(is_cpu=lambda: False)
    )
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", lambda: None)
    monkeypatch.setattr("vllm.utils.torch_utils.available_cpu_count", lambda: 16)
    monkeypatch.setattr(multiproc_executor.torch, "set_num_threads", lambda n: None)
    with pytest.raises(_Spawn):
        preload.PreloadSubcommand.cmd(args)
    return seen["omp"]


def test_daemons_get_their_share_of_the_cpus(monkeypatch):
    """Like engine workers, the daemons must not each size their torch thread
    pool to every core of the host."""
    for name in ("OMP_NUM_THREADS", "VLLM_OMP_NUM_THREADS_SET_BY_VLLM"):
        monkeypatch.setenv(name, "")  # so that the test's own change is undone
        monkeypatch.delenv(name)
    assert _env_when_daemons_spawn(monkeypatch, tp_size=4) == "4"  # 16 CPUs / 4


def test_an_explicit_omp_num_threads_wins(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("VLLM_OMP_NUM_THREADS_SET_BY_VLLM", "")
    monkeypatch.delenv("VLLM_OMP_NUM_THREADS_SET_BY_VLLM")
    assert _env_when_daemons_spawn(monkeypatch, tp_size=4) == "3"


@pytest.mark.parametrize("disabled", [True, False])
def test_daemons_honor_disable_custom_all_reduce(monkeypatch, disabled):
    """Engine workers set this before building their TP group; a daemon that
    does not always sets up custom all-reduce and its P2P IPC buffers."""
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", not disabled)
    _configure_custom_all_reduce(ParallelConfig(disable_custom_all_reduce=disabled))
    assert parallel_state._ENABLE_CUSTOM_ALL_REDUCE is not disabled
