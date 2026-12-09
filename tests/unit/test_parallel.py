import time
from pathlib import Path

import pytest

from spectrum.parallel import run_parallel


def square(x: int) -> int:
    return x * x


def fail_on_zero_else_sleep(job: tuple[int, str]) -> int:
    i, marker_dir = job
    if i == 0:
        raise ValueError("job 0 failed")
    time.sleep(0.5)
    Path(marker_dir, f"{i}.done").write_text("x")
    return i


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("chunksize", [1, 4])
def test_results_in_input_order(workers, chunksize):
    assert run_parallel(square, list(range(11)), workers, chunksize) == [x * x for x in range(11)]


def test_empty():
    assert run_parallel(square, [], workers=4) == []


def test_first_failure_cancels_pending_jobs(tmp_path):
    jobs = [(i, str(tmp_path)) for i in range(40)]
    start = time.perf_counter()
    with pytest.raises(ValueError, match="job 0 failed"):
        run_parallel(fail_on_zero_else_sleep, jobs, workers=2)
    elapsed = time.perf_counter() - start
    done = len(list(tmp_path.glob("*.done")))
    # Without cancellation all 39 sleeping jobs would run (~10 s on 2 workers); the bounds leave
    # room for slow process start-up on CI runners.
    assert done < 20
    assert elapsed < 8


def test_serial_failure_stops_immediately(tmp_path):
    jobs = [(i, str(tmp_path)) for i in range(5)]
    with pytest.raises(ValueError, match="job 0 failed"):
        run_parallel(fail_on_zero_else_sleep, jobs, workers=1)
    assert not list(tmp_path.glob("*.done"))
