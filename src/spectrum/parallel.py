from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait


def _map_chunk[T, R](fn: Callable[[T], R], chunk: list[T]) -> list[R]:
    return [fn(x) for x in chunk]


def run_parallel[T, R](
    fn: Callable[[T], R], items: Sequence[T], workers: int, chunksize: int = 1
) -> list[R]:
    """Map `fn` over `items` in order; on the first failure, cancel jobs not yet started."""
    if workers <= 1:
        return [fn(x) for x in items]
    chunks = [list(items[i : i + chunksize]) for i in range(0, len(items), chunksize)]
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = [ex.submit(_map_chunk, fn, c) for c in chunks]
        wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            if f.done() and not f.cancelled() and (err := f.exception()) is not None:
                raise err
        return [x for f in futures for x in f.result()]
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
