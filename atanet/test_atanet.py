"""ATANET v0 tests:  python -m pytest atanet

Fake soul <-> relay <-> fake body, all on this machine. Keys are made here and
never written to disk.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import statistics
import time

import pytest

from atanet import body_client, node, soul_connector
from atanet.body_client import BodyClient
from atanet.identity import Identity, approve_body, check_approval, id_of
from atanet.node import Path
from atanet.relay import Relay
from atanet.soul_connector import SoulConnector
from atanet.wire import (
    FrameWriter,
    Refused,
    T,
    client_handshake,
    encode,
    jdump,
    read_frame,
)

FAST = dict(hb_interval=0.2, hb_timeout=1.0)
BACKOFF = dict(backoff_min=0.05, backoff_max=0.2)


def run(coro, timeout: float = 30.0):
    return asyncio.run(asyncio.wait_for(coro, timeout))


async def eventually(pred, timeout: float = 5.0, step: float = 0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(step)
    return pred()


class FakeHome:
    """Stand-in for the existing home service: it waits for bodies and echoes what they say."""

    def __init__(self, close_after_first: bool = False):
        self.close_after_first = close_after_first
        self.connections = 0
        self.open = 0
        self.received: list[bytes] = []

    async def start(self) -> "FakeHome":
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def _handle(self, reader, writer):
        self.connections += 1
        self.open += 1
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                self.received.append(data)
                writer.write(data)
                await writer.drain()
                if self.close_after_first:
                    break
        except ConnectionError:
            pass
        finally:
            self.open -= 1
            writer.close()

    def close(self):
        self.server.close()


async def recv_exact(s, n: int, timeout: float = 5.0) -> bytes:
    buf = b""
    while len(buf) < n:
        buf += await asyncio.wait_for(s.recv(), timeout)
    return buf


@contextlib.asynccontextmanager
async def world(max_bodies: int = 1, relay_kw: dict | None = None, home_kw: dict | None = None,
                before_clients=None):
    """A soul, an approved body, the home service, a relay, the connector and the body client."""
    w = type("World", (), {})()
    w.soul = Identity.generate()
    w.body = Identity.generate()
    w.cert = approve_body(w.soul, w.body.pub)
    w.home = await FakeHome(**(home_kw or {})).start()
    w.relay = await Relay(max_bodies=max_bodies, **FAST, **(relay_kw or {})).start()
    w.relay_path = Path("relay", "127.0.0.1", w.relay.port)
    if before_clients:
        before_clients(w)
    w.conn = SoulConnector(w.soul, [w.relay_path], home=("127.0.0.1", w.home.port), **FAST, **BACKOFF)
    w.bc = BodyClient(w.body, w.cert, [w.relay_path], **FAST, **BACKOFF)
    w.tasks = [asyncio.create_task(w.conn.run()), asyncio.create_task(w.bc.run())]
    try:
        yield w
    finally:
        for t in w.tasks:
            t.cancel()
        w.conn.close()
        w.bc.close()
        await asyncio.gather(*w.tasks, return_exceptions=True)
        await w.relay.close()
        w.home.close()


# ---------------------------------------------------------------- wire and identity

def test_frame_and_identity_basics():
    async def go():
        r = asyncio.StreamReader()
        r.feed_data(encode(T.PING, b"abc") + encode(T.E2E, b"x" * 300))
        assert await read_frame(r) == (T.PING, b"abc")
        assert await read_frame(r) == (T.E2E, b"x" * 300)
    run(go())
    with pytest.raises(ValueError):
        encode(T.E2E, b"x" * 70000)

    soul, body = Identity.generate(), Identity.generate()
    assert soul.id == id_of(soul.pub) and len(soul.id) == 32
    assert Identity.from_seed(soul.seed()).id == soul.id
    cert = approve_body(soul, body.pub)
    assert check_approval(cert, soul_id=soul.id, body_pub=body.pub) is None
    assert check_approval(cert, body_pub=Identity.generate().pub) == "approval is for another body"
    tampered = dict(cert, issued=cert["issued"] + 1)
    assert check_approval(tampered) == "approval signature is invalid"


# ---------------------------------------------------------------- criterion 1: round trip, latency

def test_round_trip_through_relay_and_latency():
    async def go():
        async with world() as w:
            s = await w.bc.wait_session(5)
            await s.send(b"first words\n")
            assert await recv_exact(s, 12) == b"first words\n"
            assert w.home.received[0] == b"first words\n"

            rtts = []
            for i in range(200):
                msg = b"tick %05d\n" % i
                t0 = time.perf_counter()
                await s.send(msg)
                assert await recv_exact(s, len(msg)) == msg
                rtts.append((time.perf_counter() - t0) * 1000)
            med, p95 = statistics.median(rtts), sorted(rtts)[int(len(rtts) * 0.95)]
            print(f"\nround trip body->relay->soul->home->soul->relay->body: median {med:.2f} ms, p95 {p95:.2f} ms")
            assert med < 10.0
            assert w.relay.forwarded >= 400
    run(go())


# ---------------------------------------------------------------- criterion 2: no inbound port at home

def test_home_side_never_listens(monkeypatch):
    async def go():
        listened = []

        def block_listening(w):
            async def refuse(*a, **k):
                listened.append(a)
                raise AssertionError("the home side must not listen")
            # From here on nobody may open a listening socket: the home service and the
            # relay are already up; the connector and the body (relay mode) must not need one.
            monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "create_server", refuse)

        async with world(before_clients=block_listening) as w:
            s = await w.bc.wait_session(5)
            await s.send(b"hi\n")
            assert await recv_exact(s, 3) == b"hi\n"
        assert listened == []
    run(go())
    src = inspect.getsource(soul_connector) + inspect.getsource(node.Node.dial) + inspect.getsource(node.Node.run_paths)
    assert "start_server" not in src and "create_server" not in src


# ---------------------------------------------------------------- criterion 3: unplug and replug

def test_replug_repairs_to_the_same_soul():
    async def go():
        async with world() as w:
            s1 = await w.bc.wait_session(5)
            await s1.send(b"before\n")
            await recv_exact(s1, 7)
            soul_link = w.relay.souls[w.soul.id]

            # Unplug: the body vanishes.
            w.tasks[1].cancel()
            w.bc.close()
            assert await eventually(lambda: w.home.open == 0)
            assert await eventually(lambda: not w.relay.bodies)

            # Plug it in again somewhere: same key, same approval, a new process.
            w.bc = BodyClient(w.body, w.cert, [w.relay_path], **FAST, **BACKOFF)
            w.tasks[1] = asyncio.create_task(w.bc.run())
            s2 = await w.bc.wait_session(5)
            await s2.send(b"after\n")
            assert await recv_exact(s2, 6) == b"after\n"

            assert w.relay.souls[w.soul.id] is soul_link  # the soul never left
            assert w.conn.sessions_seen == 2
            assert w.home.connections == 2
    run(go())


def test_silent_body_is_dropped_by_heartbeat():
    async def go():
        async with world() as w:
            await w.bc.wait_session(5)
            w.tasks[1].cancel()
            w.bc.close()
            assert await eventually(lambda: not w.relay.bodies)
            # A body that registers and then falls silent (no answers to pings).
            r, wr = await asyncio.open_connection("127.0.0.1", w.relay.port)
            fw = FrameWriter(wr)
            await client_handshake(r, fw, w.body, "body", w.soul.id, cert=w.cert)
            assert await eventually(lambda: w.body.id in w.relay.bodies.get(w.soul.id, {}), 2)
            t0 = time.monotonic()
            assert await eventually(lambda: not w.relay.bodies, 5)
            assert time.monotonic() - t0 < 3.0
            soul_links = list(w.conn.node.links)
            assert soul_links and all(not link.sessions for link in soul_links)
            fw.close()
    run(go())


def test_home_service_hangs_up_then_body_starts_anew():
    async def go():
        async with world(home_kw={"close_after_first": True}) as w:
            s1 = await w.bc.wait_session(5)
            await s1.send(b"one\n")
            await recv_exact(s1, 4)
            s2 = await w.bc.wait_session(5, other_than=s1)
            await s2.send(b"two\n")
            assert await recv_exact(s2, 4) == b"two\n"
            assert w.home.connections >= 2
    run(go())


# ---------------------------------------------------------------- criterion 4: refusals

async def _try_register(port, me, role, soul_id, cert=None):
    r, wr = await asyncio.open_connection("127.0.0.1", port)
    fw = FrameWriter(wr)
    try:
        await client_handshake(r, fw, me, role, soul_id, cert=cert, timeout=3)
    finally:
        fw.close()


def test_unapproved_and_impostors_are_refused():
    async def go():
        relay = await Relay(**FAST).start()
        soul, body, stranger = Identity.generate(), Identity.generate(), Identity.generate()
        try:
            # A body with no approval.
            with pytest.raises(Refused, match="no approval"):
                await _try_register(relay.port, body, "body", soul.id)
            # A body whose approval was signed by someone else but claims our soul.
            forged = approve_body(stranger, body.pub)
            forged = dict(forged, soul=soul.id, soul_pub=soul.pub.hex())
            with pytest.raises(Refused, match="signature is invalid"):
                await _try_register(relay.port, body, "body", soul.id, forged)
            # A real approval, presented by a different key.
            good = approve_body(soul, body.pub)
            with pytest.raises(Refused, match="another body"):
                await _try_register(relay.port, stranger, "body", soul.id, good)
            # Someone registering as our soul with their own key.
            with pytest.raises(Refused, match="registers as itself"):
                await _try_register(relay.port, stranger, "soul", soul.id)

            # Someone claiming our soul's identity and key, without the private key.
            r, wr = await asyncio.open_connection("127.0.0.1", relay.port)
            fw = FrameWriter(wr)
            hello = {"v": 0, "role": "soul", "id": soul.id, "pub": soul.pub.hex(), "soul": soul.id,
                     "nonce": os.urandom(32).hex()}
            await fw.send(T.HELLO, jdump(hello))
            t, _ = await read_frame(r)
            assert t == T.CHALLENGE
            await fw.send(T.AUTH, jdump({"sig": stranger.sign(b"anything").hex()}))
            t, payload = await read_frame(r)
            assert t == T.ERR and b"authentication failed" in payload
            fw.close()

            # A claimed identity that is not the hash of the key.
            r, wr = await asyncio.open_connection("127.0.0.1", relay.port)
            fw = FrameWriter(wr)
            await fw.send(T.HELLO, jdump(dict(hello, pub=stranger.pub.hex())))
            t, payload = await read_frame(r)
            assert t == T.ERR and b"does not match" in payload
            fw.close()

            assert not relay.souls and not relay.bodies
        finally:
            await relay.close()
    run(go())


def test_revoked_body_is_refused():
    async def go():
        soul, body = Identity.generate(), Identity.generate()
        relay = await Relay(revoked=[body.id], **FAST).start()
        try:
            with pytest.raises(Refused, match="revoked"):
                await _try_register(relay.port, body, "body", soul.id, approve_body(soul, body.pub))
        finally:
            await relay.close()
    run(go())


# ---------------------------------------------------------------- criterion 5: the relay sees nothing

def test_relay_holds_no_secret_and_sees_only_ciphertext():
    async def go():
        seen = []
        marker = b"SENSE-VECTOR 0.125 0.250 0.500 PRIVATE"
        async with world(before_clients=lambda w: setattr(w.relay, "tap", seen.append)) as w:
            s = await w.bc.wait_session(5)
            await s.send(marker)
            assert await recv_exact(s, len(marker)) == marker
            assert w.home.received == [marker]
        blob = b"".join(seen)
        assert seen and marker not in blob and b"SENSE" not in blob
        # The relay is configured with public things only: its own key, policy, a revocation list.
        assert set(inspect.signature(Relay.__init__).parameters) == {
            "self", "identity", "max_bodies", "hb_interval", "hb_timeout", "handshake_timeout", "revoked", "ssl"}
    run(go())


# ---------------------------------------------------------------- criterion 6: no relay, no internet

def test_direct_link_in_the_same_space_without_relay():
    async def go():
        soul, body = Identity.generate(), Identity.generate()
        cert = approve_body(soul, body.pub)
        home = await FakeHome().start()
        bc = BodyClient(body, cert, relays=[], **FAST, **BACKOFF)
        port = await bc.listen_direct("127.0.0.1", 0)
        conn = SoulConnector(soul, [Path("direct", "127.0.0.1", port)], home=("127.0.0.1", home.port),
                             **FAST, **BACKOFF)
        task = asyncio.create_task(conn.run())
        try:
            s = await bc.wait_session(5)
            assert s.via == "direct"
            await s.send(b"no relay, no internet\n")
            assert await recv_exact(s, 22) == b"no relay, no internet\n"

            # A stranger soul cannot take the body over the direct link.
            stranger = Identity.generate()
            with pytest.raises(Refused, match="not my soul"):
                await _try_register(port, stranger, "soul", stranger.id)
            # And the soul refuses a body that is not its own, end to end.
            other = Identity.generate()
            other_bc = BodyClient(other, approve_body(stranger, other.pub), relays=[], **FAST)
            other_port = await other_bc.listen_direct("127.0.0.1", 0)
            with pytest.raises(Exception):
                await conn.node.dial(Path("direct", "127.0.0.1", other_port))
            other_bc.close()
        finally:
            task.cancel()
            conn.close()
            bc.close()
            await asyncio.gather(task, return_exceptions=True)
            home.close()
    run(go())


# ---------------------------------------------------------------- policy: one soul, many bodies later

def test_bodies_per_soul_is_a_policy():
    async def go():
        async with world(max_bodies=2) as w:
            s1 = await w.bc.wait_session(5)
            body2 = Identity.generate()
            bc2 = BodyClient(body2, approve_body(w.soul, body2.pub), [w.relay_path], **FAST, **BACKOFF)
            t2 = asyncio.create_task(bc2.run())
            try:
                s2 = await bc2.wait_session(5)
                await s1.send(b"left\n")
                await s2.send(b"right\n")
                assert await recv_exact(s1, 5) == b"left\n"
                assert await recv_exact(s2, 6) == b"right\n"
                assert w.home.connections == 2
            finally:
                t2.cancel()
                bc2.close()
                await asyncio.gather(t2, return_exceptions=True)
    run(go())


def test_reference_modules_have_clis():
    for mod in (body_client, soul_connector):
        assert callable(getattr(mod, "_main"))
