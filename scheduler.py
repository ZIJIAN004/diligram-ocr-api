"""挡位感知的优先级并发调度器 + 全局有界工作线程池。

设计依据：
- 底层单个 WG（DSpark + GDN 静态捕获）实例在并发 8 时吞吐/时延性价比最优（p99 ~376 ms）。
- API 层通过优先级队列控制总并发不打穿引擎，同时让 speed_tier='fast' 在高峰期优先插队。
- 等待队列满时直接返回 429 rate_limited，保护 GPU 不雪崩。
"""
from __future__ import annotations

import asyncio
import heapq
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from schemas import APIError


@dataclass(order=True)
class _Waiter:
    priority: int
    seq: int
    future: asyncio.Future = field(compare=False)


class _ModelSlotPool:
    def __init__(self, max_concurrency: int, max_queue_size: int) -> None:
        self.max_concurrency = max(1, max_concurrency)
        self.max_queue_size = max(0, max_queue_size)
        self._in_flight = 0
        self._seq = 0
        self._waiters: list[_Waiter] = []

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def queued(self) -> int:
        return len(self._waiters)

    async def acquire(self, speed_tier: str) -> None:
        if self._in_flight < self.max_concurrency:
            self._in_flight += 1
            return

        if len(self._waiters) >= self.max_queue_size:
            raise APIError(
                429,
                "rate_limited",
                "服务繁忙，请求排队已达上限，请稍后重试",
                error_type="rate_limit_error",
            )

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        priority = 0 if speed_tier == "fast" else 1
        self._seq += 1
        waiter = _Waiter(priority=priority, seq=self._seq, future=fut)
        heapq.heappush(self._waiters, waiter)
        try:
            await fut
        except BaseException:
            # 客户端断连或取消时，如果槽位刚好已转交，归还槽位
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release()
            raise

    def release(self) -> None:
        while self._waiters:
            waiter = heapq.heappop(self._waiters)
            if not waiter.future.done():
                # 槽位直接转交给下一个最高优先级等待者，in_flight 保持不变
                waiter.future.set_result(None)
                return
        self._in_flight = max(0, self._in_flight - 1)


class PriorityScheduler:
    def __init__(
        self,
        max_concurrency: int = 8,
        max_queue_size: int = 32,
        worker_threads: int = 8,
    ) -> None:
        self.max_concurrency = max_concurrency
        self.max_queue_size = max_queue_size
        self._pools: dict[str, _ModelSlotPool] = {}
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, worker_threads),
            thread_name_prefix="diligram-ocr-worker",
        )

    def _pool(self, model: str) -> _ModelSlotPool:
        pool = self._pools.get(model)
        if pool is None:
            pool = _ModelSlotPool(self.max_concurrency, self.max_queue_size)
            self._pools[model] = pool
        return pool

    @asynccontextmanager
    async def slot(self, model: str, speed_tier: str) -> AsyncIterator[None]:
        pool = self._pool(model)
        await pool.acquire(speed_tier)
        try:
            yield
        finally:
            pool.release()

    def stats(self) -> dict[str, dict[str, int]]:
        return {
            model: {
                "in_flight": pool.in_flight,
                "queued": pool.queued,
                "max_concurrency": pool.max_concurrency,
                "max_queue_size": pool.max_queue_size,
            }
            for model, pool in self._pools.items()
        }

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
