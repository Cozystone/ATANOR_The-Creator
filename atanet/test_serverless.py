"""ATANET without any server of ours (design 17):  python -m pytest atanet

A small DHT runs on this machine in place of the public Mainline DHT; nothing here
touches the public internet. Homes and bodies have no meeting server.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from atanet import rendezvous as rdv
from atanet.body import Body
from atanet.dht import Dht, bdecode, bencode, check_item, signed_bytes, small_dht
from atanet.home import Home
from atanet.identity import Identity
from atanet.meet import MeetServer
from atanet.pairing import make_bundle
from atanet.test_atanet import FAST, FakeHomeService, eventually, recv_exact, run

QUICK = dict(FAST, rdv_interval=0.3)


def free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@contextlib.asynccontextmanager
async def serverless(breathe="always", use_dht=True, lan=None, start_home=True, bridge=False, before=None):
    w = type("World", (), {})()
    w.nodes = await small_dht(6) if use_dht else []
    boot = [w.nodes[0].addr] if use_dht else []
    w.soul, w.body_id = Identity.generate(), Identity.generate()
    w.service = await FakeHomeService().start()
    w.bundle = make_bundle(w.soul, w.body_id.pub, servers=[], dht=boot)
    w.bridge = await MeetServer(dead_after=FAST["dead_after"]).start("127.0.0.1") if bridge else None
    w.home = Home(w.soul, None, ("127.0.0.1", w.service.port), bodies=[w.body_id.id], lan=lan,
                  bridge=w.bridge.info("127.0.0.1") if bridge else None, dht_bootstrap=boot, **QUICK)
    w.body = Body(w.body_id, w.bundle, breathe=breathe, lan=lan, **QUICK)
    if before:
        before(w)
    if start_home:
        await w.home.start()
    await w.body.start()
    try:
        yield w
    finally:
        w.body.close()
        w.home.close()
        await asyncio.sleep(0.05)
        if w.bridge:
            await w.bridge.close()
        for n in w.nodes:
            n.close()
        w.service.close()


# ---------------------------------------------------------------- pieces

def test_bencode_and_signed_records():
    assert bdecode(bencode({"a": [1, b"x"], "b": {"c": -2}})) == {b"a": [1, b"x"], b"b": {b"c": -2}}
    sk = Ed25519PrivateKey.generate()
    from cryptography.hazmat.primitives import serialization
    k = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    sig = sk.sign(signed_bytes(b"", 7, b"v"))
    assert check_item(k, b"", 7, b"v", sig)
    assert not check_item(k, b"", 8, b"v", sig) and not check_item(k, b"", 7, b"w", sig)

    async def go():
        nodes = await small_dht(4)
        try:
            node = nodes[0].dht
            token = node._token(("127.0.0.1", 1))
            ok = {b"k": k, b"seq": 7, b"sig": sig, b"v": b"v", b"token": token}
            assert node._store(ok, ("127.0.0.1", 1)) is None
            assert node._store({**ok, b"v": b"forged"}, ("127.0.0.1", 1))[0] == 206
            older = {b"k": k, b"seq": 6, b"sig": sk.sign(signed_bytes(b"", 6, b"o")), b"v": b"o", b"token": token}
            assert node._store(older, ("127.0.0.1", 1))[0] == 302
        finally:
            for n in nodes:
                n.close()
    run(go())


def test_family_records_are_private_and_change_daily():
    soul, body, stranger = Identity.generate(), Identity.generate(), Identity.generate()
    secret = rdv.family_secret(soul)
    blob = rdv.make_record(secret, "home", soul, ("203.0.113.5", 4000), "20261221", wake=[body.id])
    rec = rdv.open_record(secret, "home", blob, "20261221", expect_id=soul.id)
    assert rec["addr"] == ("203.0.113.5", 4000) and rec["wake"] == [body.id]
    with pytest.raises(rdv.RendezvousError):  # another family cannot read it
        rdv.open_record(rdv.family_secret(stranger), "home", blob, "20261221")
    with pytest.raises(rdv.RendezvousError):  # a family member cannot pretend to be the home
        forged = rdv.make_record(secret, "home", body, ("203.0.113.9", 1), "20261221")
        rdv.open_record(secret, "home", forged, "20261221", expect_id=soul.id)
    # the public name changes every day, and differs per name
    assert rdv.name_pub(secret, "home", "20261221") != rdv.name_pub(secret, "home", "20261222")
    assert rdv.name_pub(secret, "home", "20261221") != rdv.name_pub(secret, f"body:{body.id}", "20261221")
    assert soul.pub not in blob and soul.id.encode() not in blob


# ---------------------------------------------------------------- no server at all

def test_home_and_body_meet_through_the_dht_alone():
    async def go():
        async with serverless() as w:
            s = await w.body.wait_session(8)
            assert w.body.server is None and w.home.server is None
            await s.send(b"no server at all\n")
            assert await recv_exact(s, 17) == b"no server at all\n"
            assert s.via == "direct"
            # what the DHT keeps is unreadable: no identity, no address in clear
            stored = b"".join(item["v"] for n in w.nodes for item in n.dht.items.values())
            assert stored and w.soul.id.encode() not in stored and w.soul.pub not in stored
    run(go())


def test_same_network_without_dht_or_server():
    async def go():
        port = free_udp_port()
        async with serverless(use_dht=False, lan=("127.0.0.1", port)) as w:
            s = await w.body.wait_session(8)
            await s.send(b"same room\n")
            assert await recv_exact(s, 10) == b"same room\n"
    run(go())


def test_bridge_home_when_no_direct_path():
    async def go():
        def block_direct(w):
            def drop(addr, data, outgoing):
                return addr[1] == w.home.udp.local[1]  # nothing passes straight between body and home
            w.body.udp.drop = drop
        async with serverless(bridge=True, before=block_direct) as w:
            s = await w.body.wait_session(10)
            await s.send(b"over the bridge\n")
            assert await recv_exact(s, 16) == b"over the bridge\n"
            assert s.via == "relay" and w.bridge.relayed > 0
    run(go(), timeout=60)


def test_pulses_are_carried_until_the_home_appears():
    async def go():
        async with serverless(start_home=False) as w:
            await asyncio.sleep(0.5)
            w.body.pulse({"t": "note", "n": 1})
            assert len(w.body.carry) >= 2  # "here" and the note wait in the body
            await w.home.start()
            await w.body.wait_session(8)
            assert await eventually(lambda: w.home.bodies.get(w.body_id.id, {}).get("last", {}).get("t") == "note", 3)
            assert not w.body.carry
    run(go())


def test_wake_a_sleeping_body_without_a_server():
    async def go():
        async with serverless(breathe="on_wake") as w:
            await asyncio.sleep(1.2)
            assert w.body.session is None  # asleep: it only publishes where it is
            w.home.wake(w.body_id.id)
            s = await w.body.wait_session(8)
            await s.send(b"woke\n")
            assert await recv_exact(s, 5) == b"woke\n"
    run(go())
