"""ATANET v1 tests:  python -m pytest atanet

A meeting server, a home, bodies and a stand-in home service, all on this machine,
over real UDP and TCP sockets. Keys are made here and never written to disk.
No small USB body needed: every body here is software.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import random
import statistics
import time

import pytest

from atanet import home as home_mod, node as node_mod
from atanet.body import Body
from atanet.home import Home
from atanet.identity import Identity, approve_body, check_approval, check_revocation, id_of, revoke_body
from atanet.link import ReplayWindow, Stream, parse_records, rec
from atanet.meet import MeetServer
from atanet.node import ServerInfo
from atanet.noise import Initiator, NoiseError, Responder
from atanet.pairing import make_bundle
from atanet import pulse

FAST = dict(ka_interval=0.2, dead_after=1.5, handshake_timeout=0.4, udp_host="127.0.0.1")


def run(coro, timeout: float = 40.0):
    return asyncio.run(asyncio.wait_for(coro, timeout))


async def eventually(pred, timeout: float = 5.0, step: float = 0.02) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(step)
    return pred()


async def recv_exact(s, n: int, timeout: float = 5.0) -> bytes:
    buf = b""
    while len(buf) < n:
        buf += await asyncio.wait_for(s.recv(), timeout)
    return buf


class FakeHomeService:
    """Stand-in for the existing home service: waits for bodies, echoes what they say."""

    def __init__(self, close_after_first: bool = False):
        self.close_after_first = close_after_first
        self.connections = 0
        self.open = 0
        self.received: list[bytes] = []

    async def start(self):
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


@contextlib.asynccontextmanager
async def world(breathe: str = "always", start_home: bool = True, start_body: bool = True, server_kw=None,
                before=None):
    w = type("World", (), {})()
    w.soul, w.body_id = Identity.generate(), Identity.generate()
    w.service = await FakeHomeService().start()
    w.meet = await MeetServer(dead_after=FAST["dead_after"], **(server_kw or {})).start("127.0.0.1")
    w.info = w.meet.info("127.0.0.1")
    w.bundle = make_bundle(w.soul, w.body_id.pub, [w.info])
    w.home = Home(w.soul, ServerInfo.from_dict(w.info), ("127.0.0.1", w.service.port), **FAST)
    w.body = Body(w.body_id, w.bundle, breathe=breathe, **FAST)
    if before:
        before(w)
    if start_home:
        await w.home.start()
    if start_body:
        await w.body.start()
    try:
        yield w
    finally:
        w.body.close()
        w.home.close()
        await asyncio.sleep(0.05)
        await w.meet.close()
        w.service.close()


# ---------------------------------------------------------------- pieces

def test_noise_ik_handshake_and_tamper():
    a, b = Identity.generate(), Identity.generate()
    ini, res = Initiator(a.noise_priv, b.noise_pub, b"p"), Responder(b.noise_priv, b"p")
    assert res.read_message_1(ini.write_message_1(b"hi")) == b"hi" and res.rs == a.noise_pub
    m2, rs_send, rs_recv = res.write_message_2(b"yo")
    payload, is_send, is_recv = ini.read_message_2(m2)
    assert payload == b"yo"
    assert rs_recv.decrypt_n(7, b"ad", is_send.encrypt_n(7, b"ad", b"x")) == b"x"
    assert is_recv.decrypt_n(0, b"", rs_send.encrypt_n(0, b"", b"y")) == b"y"
    # wrong responder key, or a flipped bit, fails
    ini2 = Initiator(a.noise_priv, Identity.generate().noise_pub, b"p")
    with pytest.raises(NoiseError):
        Responder(b.noise_priv, b"p").read_message_1(ini2.write_message_1(b"hi"))
    m1 = bytearray(Initiator(a.noise_priv, b.noise_pub, b"p").write_message_1(b"hi"))
    m1[40] ^= 1
    with pytest.raises(NoiseError):
        Responder(b.noise_priv, b"p").read_message_1(bytes(m1))


def test_replay_window_pulse_and_records():
    w = ReplayWindow()
    for n in (5, 3, 4, 10, 6):
        assert w.check(n)
        w.mark(n)
    assert not w.check(5) and not w.check(10) and w.check(7)
    soul, body = Identity.generate(), Identity.generate()
    blob = pulse.seal(body, soul.noise_pub, {"t": "here"})
    sender, pub, content = pulse.open_(soul, blob)
    assert sender == body.id and content == {"t": "here"}
    with pytest.raises(pulse.PulseError):
        pulse.open_(Identity.generate(), blob)
    assert parse_records(rec(1, b"a") + rec(2)) == [(1, b"a"), (2, b"")]
    rev = revoke_body(soul, body.id)
    assert check_revocation(rev) is None
    assert check_revocation(dict(rev, body=Identity.generate().id)) == "revocation signature is invalid"


def test_stream_survives_loss_and_reordering():
    async def go():
        a_out, b_out = [], []
        a = Stream(1, a_out.append, rto=0.02)
        b = Stream(1, b_out.append, rto=0.02)
        payload = os.urandom(200_000)
        sender = asyncio.create_task(a.send(payload))
        rng = random.Random(1)
        got = b""
        while len(got) < len(payload):
            await asyncio.sleep(0.005)
            a.tick()
            batch, a_out[:] = a_out[:], []
            rng.shuffle(batch)
            for r in batch:
                if rng.random() < 0.15:
                    continue  # lost
                b.on_segment(parse_records(r)[0][1])
            for r in b_out:
                if rng.random() > 0.15:
                    a.on_ack(parse_records(r)[0][1])
            b_out.clear()
            while not b.inbox.empty():
                got += b.inbox.get_nowait()
        await sender
        assert got == payload and a.retransmits > 0
    run(go())


# ---------------------------------------------------------------- the whole road

def test_round_trip_direct_path_and_latency():
    async def go():
        async with world() as w:
            s = await w.body.wait_session(5)
            await s.send(b"first words\n")
            assert await recv_exact(s, 12) == b"first words\n"
            assert await eventually(lambda: s.via == "direct", 3)  # the path upgraded itself
            rtts = []
            for i in range(200):
                msg = b"tick %05d\n" % i
                t0 = time.perf_counter()
                await s.send(msg)
                assert await recv_exact(s, len(msg)) == msg
                rtts.append((time.perf_counter() - t0) * 1000)
            med = statistics.median(rtts)
            print(f"\nround trip body->home->home service->home->body (direct): median {med:.2f} ms")
            assert med < 10.0
    run(go())


def test_relay_when_no_direct_path():
    async def go():
        def block_direct(w):
            # Nothing may pass between the home and the body except through the meeting server.
            def drop(addr, data, outgoing):
                return addr[1] != w.meet.udp.local[1]
            w.body.udp.drop = drop
        async with world(before=block_direct) as w:
            s = await w.body.wait_session(5)
            await asyncio.sleep(1.0)
            await s.send(b"through the server\n")
            assert await recv_exact(s, 19) == b"through the server\n"
            assert s.via == "relay" and w.meet.relayed > 0
    run(go())


def test_session_survives_address_change():
    async def go():
        async with world() as w:
            s = await w.body.wait_session(5)
            await s.send(b"before\n")
            await recv_exact(s, 7)
            old_port = w.body.udp.local[1]
            await w.body.roam()  # like moving from Wi-Fi to another network
            assert w.body.udp.local[1] != old_port
            for i in range(20):
                await s.send(b"after %02d\n" % i)
                assert await recv_exact(s, 9) == b"after %02d\n" % i
            assert w.body.session is s and w.home.sessions_seen == 1
            assert w.service.connections == 1  # the home service never noticed
    run(go())


def test_lossy_network_keeps_order():
    async def go():
        rng = random.Random(7)

        def lossy(w):
            w.body.udp.drop = lambda addr, data, outgoing: rng.random() < 0.10
        async with world(before=lossy) as w:
            s = await w.body.wait_session(8)
            payload = os.urandom(60_000)
            await s.send(payload)
            assert await recv_exact(s, len(payload), timeout=15) == payload
            assert s.life.retransmits > 0
    run(go(), timeout=60)


def test_tcp_fallback_when_udp_is_blocked():
    async def go():
        def no_udp(w):
            w.body.udp.drop = lambda addr, data, outgoing: True
        async with world(before=no_udp) as w:
            s = await w.body.wait_session(8)
            assert w.body.using_tcp
            await s.send(b"over tcp\n")
            assert await recv_exact(s, 9) == b"over tcp\n"
    run(go())


def test_home_never_listens():
    src = inspect.getsource(home_mod) + inspect.getsource(node_mod)
    assert "start_server" not in src and "create_server" not in src

    async def go():
        async with world() as w:
            await w.body.wait_session(5)
            # The home has one UDP socket on a port the system picked, and no TCP listener.
            assert w.home.udp.local[1] not in (48011, w.info["udp"], w.info["tcp"])
    run(go())


# ---------------------------------------------------------------- trust

def test_unapproved_impostor_and_revoked_bodies_are_refused():
    async def go():
        async with world(start_body=False) as w:
            await w.home.wait_server(3)
            stranger = Identity.generate()
            # A body approved by another soul, pointed at our home.
            other = Identity.generate()
            bad_bundle = dict(make_bundle(other, stranger.pub, [w.info]), home=w.bundle["home"])
            with pytest.raises(ValueError):
                Body(stranger, bad_bundle, **FAST)
            # A real approval presented by a different key.
            with pytest.raises(ValueError):
                Body(stranger, w.bundle, **FAST)
            # The real body, then revoked.
            await w.body.start()
            s = await w.body.wait_session(5)
            await s.send(b"ok\n")
            await recv_exact(s, 3)
            rev = w.home.revoke(w.body_id.id)
            assert check_revocation(rev) is None
            assert await eventually(lambda: s.closed.is_set(), 3)
            assert await eventually(lambda: w.body_id.id in w.meet.revoked, 3)
            await asyncio.sleep(1.0)
            assert w.body.session is None and w.body_id.id not in w.meet.by_id
    run(go())


def test_forged_registration_gets_no_answer():
    async def go():
        async with world(start_body=False) as w:
            await w.home.wait_server(3)
            # Someone claims to be a body of our soul with an approval they forged.
            mallory = Identity.generate()
            forged = approve_body(Identity.generate(), mallory.pub)
            forged = dict(forged, soul=w.soul.id, soul_pub=w.soul.pub.hex())
            assert check_approval(forged) is not None
            b = Body.__new__(Body)
            node_mod.Node.__init__(b, mallory, "body", w.soul.id, ServerInfo.from_dict(w.info), cert=forged, **FAST)
            b.home_id = w.soul.id
            await node_mod.Node.start(b)
            await asyncio.sleep(1.5)
            assert b.server_sess is None and mallory.id not in w.meet.by_id
            b.close()
    run(go())


def test_server_sees_only_ciphertext():
    async def go():
        seen = []
        marker = b"SENSE-VECTOR 0.125 0.250 PRIVATE"

        def force_relay(w):
            w.meet.tap = seen.append
            w.body.udp.drop = lambda addr, data, outgoing: addr[1] != w.meet.udp.local[1]
        async with world(before=force_relay) as w:
            s = await w.body.wait_session(5)
            await s.send(marker)
            assert await recv_exact(s, len(marker)) == marker
            w.body.pulse({"t": "note", "text": "PRIVATE-PULSE"})
            await asyncio.sleep(0.3)
        blob = b"".join(seen)
        assert seen and marker not in blob and b"PRIVATE" not in blob and b"SENSE" not in blob
    run(go())


# ---------------------------------------------------------------- pulse and breath

def test_pulse_mailbox_and_wake():
    async def go():
        async with world(breathe="on_wake", start_home=False) as w:
            # The home is away: the body's "here" pulse waits in the server's mailbox.
            assert await eventually(lambda: w.body.server_sess is not None, 3)
            await asyncio.sleep(0.3)
            assert w.meet.status()["mail"] >= 1
            await w.home.start()
            assert await eventually(lambda: w.body_id.id in w.home.bodies, 3)
            assert w.body.session is None  # not breathing: only pulses
            w.home.wake(w.body_id.id)
            s = await w.body.wait_session(5)
            await s.send(b"awake\n")
            assert await recv_exact(s, 6) == b"awake\n"
            w.home.sleep(w.body_id.id)
            assert await eventually(lambda: w.body.session is None, 3)
    run(go())


def test_body_unplugged_and_plugged_again():
    async def go():
        async with world() as w:
            s1 = await w.body.wait_session(5)
            await s1.send(b"one\n")
            await recv_exact(s1, 4)
            w.body.close()  # unplugged
            assert await eventually(lambda: not w.home.peers, 3)
            assert await eventually(lambda: w.service.open == 0, 3)
            w.body = Body(w.body_id, w.bundle, **FAST)  # plugged in again somewhere
            await w.body.start()
            s2 = await w.body.wait_session(5)
            await s2.send(b"two\n")
            assert await recv_exact(s2, 4) == b"two\n"
            assert w.home.sessions_seen == 2
    run(go())


def test_silent_body_is_ended():
    async def go():
        async with world() as w:
            await w.body.wait_session(5)
            for t in w.body._tasks:
                t.cancel()
            w.body.udp.drop = lambda addr, data, outgoing: True  # the body freezes
            t0 = time.monotonic()
            assert await eventually(lambda: not w.home.peers, 5)
            assert time.monotonic() - t0 < FAST["dead_after"] + 1.5
    run(go())


def test_home_service_hangs_up_then_body_starts_anew():
    async def go():
        async with world() as w:
            w.service.close_after_first = True
            s1 = await w.body.wait_session(5)
            await s1.send(b"one\n")
            await recv_exact(s1, 4)
            s2 = await w.body.wait_session(5, other_than=s1)
            w.service.close_after_first = False
            await s2.send(b"two\n")
            assert await recv_exact(s2, 4) == b"two\n"
    run(go())
