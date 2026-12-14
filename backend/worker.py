"""Recover queued work from the catalog after restarts or interrupted delivery."""

from sqlalchemy import select
from . import service as s

if __name__ == "__main__":
    import time
    next_cleanup = 0
    while True:
        if time.monotonic() >= next_cleanup:
            s.maintain()
            next_cleanup = time.monotonic() + 60
        s.queue.set("vs:worker:heartbeat", "alive", ex=90)
        from .ml_integration import consume_results

        consume_results(block_ms=25)
        with s.engine.connect() as db:
            pending = db.scalars(
                select(s.jobs.c.id).where(s.jobs.c.status == "queued").limit(50)
            ).all()
        if pending:
            s.queue.sadd("vs:pending", *pending)
        for _ in range(10):
            item = s.queue.spop("vs:pending")
            if item is None:
                break
            s.process(item.decode())

        time.sleep(1)
