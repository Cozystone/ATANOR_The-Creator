"""Astra (OpenAI Codex) — optional CPU paired-rollout check.

Run python -m tools.bench.astra_placement_check from the repository root.
Wrap identical, already constructed rooms in separate contexts with the same
seed and lane order. Only subsequent _place calls are isolated. Initial layout,
other world randomness and action sampling are outside this check. Use one
thread per room. The default simulator is untouched.
"""
from contextlib import contextmanager
import torch


@contextmanager
def independent_placements(room, seed):
    """Preserve the sampler while giving each lane its own draw sequence."""
    if room.g.device.type != "cpu":
        raise ValueError("CPU rooms only")
    original = room._place
    override = vars(room).get("_place")
    streams = [
        torch.Generator().manual_seed((int(seed) * 2654435761 + i) % (2**32))
        for i in range(room.n)
    ]

    def place(indices, kind):
        shared = room.g
        try:
            for index in indices:
                room.g = streams[index.item()]
                original(index.reshape(1), kind)
        finally:
            room.g = shared

    room._place = place
    try:
        yield room
    finally:
        if override is None:
            del room._place
        else:
            room._place = override


def check():
    from contextlib import ExitStack
    from tools import og3_room as env

    env.DEV = "cpu"
    for isolate in (False, True):
        rooms = [env.Room(torch.zeros(32, dtype=torch.long),
                          torch.Generator().manual_seed(1112)) for _ in range(2)]
        assert torch.equal(rooms[0].map, rooms[1].map)
        generators = [r.g for r in rooms]
        with ExitStack() as stack:
            if isolate:
                for room in rooms:
                    stack.enter_context(independent_placements(room, 1112))
            for lane, room in enumerate(rooms):
                indices = torch.arange(lane, room.n)
                room._remove(indices, 0)
                room._place(indices, 0)
                room._place(indices[:0], 0)
            changed = (rooms[0].where[1:] != rooms[1].where[1:]).flatten(1).any(1)
            print("isolated", isolate, "affected neighbours", changed.sum().item())
            assert bool(changed.any()) != isolate
        for room, generator in zip(rooms, generators):
            assert room.g is generator and "_place" not in vars(room)


if __name__ == "__main__":
    check()
