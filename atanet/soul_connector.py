"""ATANET v0 soul connector: the home side.

The home never listens. It dials out: to relays, or straight to a body in the
same space. When a body of this soul is paired and the end-to-end keys are up,
the connector opens an ordinary local TCP connection to the home service (the
program that already waits for bodies, default 127.0.0.1:48011) and pipes bytes
both ways. To the home service it looks exactly like a body that connected
locally, so the home service does not change.

If the home service closes the local connection, the connector drops the link,
so the body sees the session end and starts a new one.

    python -m atanet.soul_connector --key home.key --relay HOST:PORT [--direct HOST:PORT] [--home 127.0.0.1:48011]
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from .identity import Identity
from .node import Node, Path, Session

log = logging.getLogger("atanet.soul")

HOME_DEFAULT = ("127.0.0.1", 48011)


class SoulConnector:
    def __init__(
        self,
        soul: Identity,
        paths: list[Path],
        home: tuple[str, int] = HOME_DEFAULT,
        hb_interval: float = 10.0,
        hb_timeout: float = 30.0,
        backoff_min: float = 0.5,
        backoff_max: float = 30.0,
    ):
        self.node = Node(soul, "soul", soul.id, hb_interval=hb_interval, hb_timeout=hb_timeout,
                         name=f"soul:{soul.id[:8]}")
        self.node.on_session = self._on_session
        self.paths = paths
        self.home = home
        self.backoff = (backoff_min, backoff_max)
        self.pipes: dict[str, asyncio.Task] = {}
        self.sessions_seen = 0

    async def run(self) -> None:
        await self.node.run_paths(self.paths, *self.backoff)

    def close(self) -> None:
        for t in self.pipes.values():
            t.cancel()
        self.node.close()

    async def _on_session(self, s: Session) -> None:
        self.sessions_seen += 1
        old = self.pipes.pop(s.peer_id, None)
        if old:
            old.cancel()
        self.pipes[s.peer_id] = asyncio.create_task(self._pipe(s))

    async def _pipe(self, s: Session) -> None:
        """One body session <-> one local connection to the home service."""
        try:
            reader, writer = await asyncio.open_connection(*self.home)
        except OSError as e:
            log.warning("home service %s:%s unreachable: %s; dropping body %s", *self.home, e, s.peer_id[:8])
            s.close()
            return
        log.info("body %s -> home service %s:%s", s.peer_id[:8], *self.home)

        async def body_to_home():
            while True:
                writer.write(await s.recv())
                await writer.drain()

        async def home_to_body():
            while True:
                data = await reader.read(65536)
                if not data:
                    return
                await s.send(data)

        tasks = [asyncio.create_task(body_to_home()), asyncio.create_task(home_to_body())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            home_closed = tasks[1] in done and not s.closed.is_set()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
        if home_closed:
            log.info("home service closed the body %s; dropping the link so the body starts anew", s.peer_id[:8])
            s.close()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.soul_connector", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="soul key file")
    ap.add_argument("--relay", action="append", default=[], help="HOST:PORT of a relay (repeatable)")
    ap.add_argument("--direct", action="append", default=[], help="HOST:PORT of a body in the same space")
    ap.add_argument("--home", default=f"{HOME_DEFAULT[0]}:{HOME_DEFAULT[1]}", help="local home service")
    ap.add_argument("--tls", action="store_true", help="use TLS to relays")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    paths = [Path.parse("direct", d) for d in a.direct] + [Path.parse("relay", r) for r in a.relay]
    if a.tls:
        import ssl
        ctx = ssl.create_default_context()
        for p in paths:
            if p.kind == "relay":
                p.ssl = ctx
    if not paths:
        ap.error("give at least one --relay or --direct")
    host, _, port = a.home.rpartition(":")
    conn = SoulConnector(Identity.load(a.key), paths, home=(host, int(port)))
    print(f"ATANET soul {conn.node.me.id}", flush=True)
    try:
        asyncio.run(conn.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
