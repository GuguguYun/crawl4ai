"""MemoryAdaptiveDispatcher re-scores its waiting queue without draining it.

The dispatch loop calls `_update_queue_priorities` after every finished batch.
It used to take every waiting URL out of the priority queue with an awaited
`get()`, score it and put it back with an awaited `put()`, so a large
`arun_many()` spent time quadratic in the number of URLs there. It now
re-scores the heap in place. These tests pin what must not change: the order in
which URLs leave the queue, the fairness rule, the monitor updates, and that
every URL is crawled exactly once.
"""

import asyncio
import random
from types import SimpleNamespace

import pytest

import crawl4ai.async_dispatcher as dispatcher_module
from crawl4ai.async_configs import CrawlerRunConfig
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
from crawl4ai.models import CrawlResult

NOW = 1_000_000.0


@pytest.fixture
def frozen_clock(monkeypatch):
    monkeypatch.setattr(dispatcher_module, "time", SimpleNamespace(time=lambda: NOW))


def _random_items(n, seed, fairness_timeout, prefix="task"):
    rng = random.Random(seed)
    urls = [f"https://example.com/{i}" for i in range(n // 3)]
    items = []
    for i in range(n):
        retry_count = rng.choice([0, 0, 0, 1, 2, 3])
        wait = rng.choice(
            [rng.uniform(0, fairness_timeout), rng.uniform(0, 2 * fairness_timeout)]
        )
        # Stored priorities as the dispatcher writes them: a fresh URL, a
        # requeued one, or one already promoted by an earlier pass.
        priority = rng.choice([0, retry_count, -rng.uniform(0, 3 * fairness_timeout)])
        # Repeated URLs: ties are broken by the rest of the tuple (task_id).
        items.append(
            (priority, (rng.choice(urls), f"{prefix}-{i:05d}", retry_count, NOW - wait))
        )
    return items


def _drain(queue):
    out = []
    while not queue.empty():
        out.append(queue.get_nowait())
    return out


def _drain_score_refill(dispatcher):
    """What the dispatcher used to do: take every item out, score it, put it back."""
    rescored = []
    for _, (url, task_id, retry_count, enqueue_time) in _drain(dispatcher.task_queue):
        priority = dispatcher._get_priority_score(NOW - enqueue_time, retry_count)
        rescored.append((priority, (url, task_id, retry_count, enqueue_time)))
    rescored.sort(key=lambda x: x[0])
    for item in rescored:
        dispatcher.task_queue.put_nowait(item)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(5))
async def test_queue_hands_out_urls_in_the_same_order(frozen_clock, seed):
    items = _random_items(600, seed, fairness_timeout=600.0)
    reference = MemoryAdaptiveDispatcher(fairness_timeout=600.0)
    dispatcher = MemoryAdaptiveDispatcher(fairness_timeout=600.0)
    for item in items:
        reference.task_queue.put_nowait(item)
        dispatcher.task_queue.put_nowait(item)

    _drain_score_refill(reference)
    await dispatcher._update_queue_priorities()

    # Interleave pops and pushes, as the dispatch loop and requeues do.
    rng = random.Random(seed)
    extra = _random_items(100, seed, fairness_timeout=600.0, prefix="requeued")
    expected, actual = [], []
    while extra or not reference.task_queue.empty():
        if extra and (reference.task_queue.empty() or rng.random() < 0.2):
            item = extra.pop()
            reference.task_queue.put_nowait(item)
            dispatcher.task_queue.put_nowait(item)
        else:
            expected.append(reference.task_queue.get_nowait())
            actual.append(dispatcher.task_queue.get_nowait())

    assert len(actual) == 700
    assert actual == expected


@pytest.mark.asyncio
async def test_urls_waiting_past_the_fairness_timeout_go_first(frozen_clock):
    dispatcher = MemoryAdaptiveDispatcher(fairness_timeout=600.0)
    for item in [
        (0, ("https://a.example/", "t1", 0, NOW - 5)),
        (2, ("https://b.example/", "t2", 2, NOW - 10)),
        (1, ("https://c.example/", "t3", 1, NOW - 700)),
        (3, ("https://d.example/", "t4", 3, NOW - 900)),
    ]:
        dispatcher.task_queue.put_nowait(item)

    await dispatcher._update_queue_priorities()

    assert _drain(dispatcher.task_queue) == [
        (-900.0, ("https://d.example/", "t4", 3, NOW - 900)),
        (-700.0, ("https://c.example/", "t3", 1, NOW - 700)),
        (0, ("https://a.example/", "t1", 0, NOW - 5)),
        (2, ("https://b.example/", "t2", 2, NOW - 10)),
    ]


class _RecordingMonitor:
    def __init__(self, task_ids):
        self.stats = {task_id: {} for task_id in task_ids}
        self.wait_times = {}
        self.queue_statistics = None

    def update_task(self, task_id, wait_time=None, **kwargs):
        self.wait_times[task_id] = wait_time

    def update_queue_statistics(self, **kwargs):
        self.queue_statistics = kwargs


@pytest.mark.asyncio
async def test_monitor_gets_wait_times_and_queue_statistics(frozen_clock):
    monitor = _RecordingMonitor(["t1", "t2", "t3"])
    dispatcher = MemoryAdaptiveDispatcher(monitor=monitor)
    for priority, item in [
        (0, ("https://a.example/", "t1", 0, NOW - 30)),
        (0, ("https://b.example/", "t2", 0, NOW - 60)),
        (1, ("https://c.example/", "t3", 1, NOW - 90)),
        (0, ("https://d.example/", "untracked", 0, NOW - 120)),
    ]:
        dispatcher.task_queue.put_nowait((priority, item))

    await dispatcher._update_queue_priorities()

    assert monitor.wait_times == {"t1": 30.0, "t2": 60.0, "t3": 90.0}
    assert monitor.queue_statistics == {
        "total_queued": 4,
        "highest_wait_time": 120.0,
        "avg_wait_time": 75.0,
    }


@pytest.mark.asyncio
async def test_empty_queue_is_left_alone():
    monitor = _RecordingMonitor([])
    dispatcher = MemoryAdaptiveDispatcher(monitor=monitor)

    await dispatcher._update_queue_priorities()

    assert dispatcher.task_queue.empty()
    assert monitor.queue_statistics is None


class _FakeCrawler:
    def __init__(self):
        self.started = []

    async def arun(self, url, config=None, session_id=None):
        self.started.append(url)
        await asyncio.sleep(0)
        return CrawlResult(url=url, html="", success=True)


@pytest.fixture
def normal_memory(monkeypatch):
    monkeypatch.setattr(dispatcher_module, "get_true_memory_usage_percent", lambda: 10.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_every_url_is_crawled_once(normal_memory, stream):
    urls = [f"https://example.com/page/{i}" for i in range(300)]
    crawler = _FakeCrawler()
    dispatcher = MemoryAdaptiveDispatcher(max_session_permit=4, check_interval=0.01)

    if stream:
        results = [
            r
            async for r in dispatcher.run_urls_stream(urls, crawler, CrawlerRunConfig())
        ]
    else:
        results = await dispatcher.run_urls(urls, crawler, CrawlerRunConfig())

    assert sorted(r.url for r in results) == sorted(urls)
    assert sorted(crawler.started) == sorted(urls)
    assert dispatcher.task_queue.empty()
