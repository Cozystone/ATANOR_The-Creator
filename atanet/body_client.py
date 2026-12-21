"""ATANET v0 reference body.

What a real body does, in Python: it holds its own key and the approval its soul
signed, dials out to relays (nothing is installed on the host it is plugged
into; the body carries its own uplink), and in the same space it can also accept
a direct link from its soul, with no relay and no internet.

The body protocol itself is not ATANET's business: a session gives bytes in and
bytes out. With --local, the reference body pipes each session to a local TCP
service that speaks the body protocol.

    python -m atanet.body_client --key body.key --cert body.cert.json --relay HOST:PORT [--listen HOST:PORT] [--local HOST:PORT]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from .identity import Identity, check_approval
from .node import Node, Path, Session

log = logging.getLogger("atanet.body")


class BodyClient:
    def __init__(
        self,
        body: Identity,
        cert: dict,
        relays: list[Path] = (),
        hb_interval: float = 10.0,
        hb_timeout: float = 30.0,
        backoff_min: float = 0.5,
        backoff_max: float = 30.0,
    ):
        reason = check_approval(cert, body_pub=body.pub)
        if reason:
            raise ValueError(f"approval does not fit this body: {reason}")
        self.node = Node(body, "body", cert["soul"], cert=cert, hb_interval=hb_interval,
                         hb_timeout=hb_timeout, name=f"body:{body.id[:8]}")
        self.node.on_session = self._on_session
        self.node.on_session_end = self._on_session_end
        self.relays = list(relays)
        self.backoff = (backoff_min, backoff_max)
        self.session: Session | None = None  # the newest live session carries the body
        self._changed = asyncio.Condition()
        self.direct_server: asyncio.base_events.Server | None = None

    async def _on_session(self, s: Session) -> None:
        async with self._changed:
            self.session = s
            self._changed.notify_all()

    async def _on_session_end(self, s: Session) -> None:
        async with self._changed:
            if self.session is s:
                self.session = None
            self._changed.notify_all()

    async def wait_session(self, timeout: float | None = None, other_than: Session | None = None) -> Session:
        """Wait for a live session (other than the given one)."""
        async def _wait():
            async with self._changed:
                await self._changed.wait_for(
                    lambda: self.session is not None and self.session is not other_than
                    and not self.session.closed.is_set())
                return self.session
        return await asyncio.wait_for(_wait(), timeout)

    async def listen_direct(self, host: str, port: int) -> int:
        """Accept direct links from our soul in the same space. Returns the port."""
        async def handle(reader, writer):
            await self.node.accept_direct(reader, writer)
        self.direct_server = await asyncio.start_server(handle, host, port)
        return self.direct_server.sockets[0].getsockname()[1]

    async def run(self) -> None:
        if self.relays:
            await self.node.run_paths(self.relays, *self.backoff)
        else:
            await asyncio.Event().wait()

    def close(self) -> None:
        if self.direct_server:
            self.direct_server.close()
        self.node.close()


async def pipe_sessions_to_local(body: BodyClient, local: tuple[str, int]) -> None:
    """For each session, connect to a local body-protocol service and pipe bytes."""
    last = None
    while True:
        s = await body.wait_session(other_than=last)
        last = s
        try:
            reader, writer = await asyncio.open_connection(*local)
        except OSError as e:
            log.warning("local %s:%s unreachable: %s", *local, e)
            s.close()
            continue

        async def up():
            while True:
                data = await reader.read(65536)
                if not data:
                    return
                await s.send(data)

        async def down():
            while True:
                writer.write(await s.recv())
                await writer.drain()

        tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atanet.body_client", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="body key file")
    ap.add_argument("--cert", required=True, help="approval signed by the soul")
    ap.add_argument("--relay", action="append", default=[], help="HOST:PORT of a relay (repeatable)")
    ap.add_argument("--listen", help="HOST:PORT to accept a direct link from the soul in the same space")
    ap.add_argument("--local", help="HOST:PORT of a local body-protocol service to pipe sessions to")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")
    with open(a.cert, encoding="ascii") as f:
        cert = json.load(f)
    body = BodyClient(Identity.load(a.key), cert, [Path.parse("relay", r) for r in a.relay])
    if not a.relay and not a.listen:
        ap.error("give at least one --relay or --listen")

    async def main():
        jobs = [body.run()]
        if a.listen:
            host, _, port = a.listen.rpartition(":")
            p = await body.listen_direct(host, int(port))
            print(f"direct links on {host}:{p}", flush=True)
        if a.local:
            host, _, port = a.local.rpartition(":")
            jobs.append(pipe_sessions_to_local(body, (host, int(port))))
        await asyncio.gather(*jobs)

    print(f"ATANET body {body.node.me.id} of soul {cert['soul']}", flush=True)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
