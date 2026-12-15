"""Optional CPU ray sharing for the persistent push benchmark.

Astra (OpenAI Codex). Run python tools/bench/astra_push_rays.py to check.
Only geometric queries within the current frame are shared. Each lane
retains its own colours, observations, actions and physics. No cache survives
the call. Use with the unmodified CPU Room.cast under inference only.
"""
from contextlib import contextmanager
import copy
import time

import numpy as np

if __package__:
    from .astra_push_world import World, O, t
else:
    from astra_push_world import World, O, t


def _bytes(x):
    return x.detach().contiguous().numpy().view(np.uint8).reshape(len(x), -1)


@contextmanager
def shared_rays(room):
    """Temporarily group identical map, position and angle rows for vision."""
    if "cast" in vars(room) or type(room).cast is not O.Room.cast:
        raise ValueError("expected the original Room.cast")
    original = type(room).cast

    def cast(ang, step=0.05, far=12.0, through=()):
        if ang.device.type != "cpu" or ang.shape[1] < 2 or room.n < 2:
            return original(room, ang, step, far, through)
        data = np.concatenate([_bytes(room.map), _bytes(room.pos), _bytes(ang)], axis=1)
        keys = data.view(np.dtype((np.void, data.shape[1]))).reshape(-1)
        _, idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if len(idx) == room.n:
            return original(room, ang, step, far, through)
        sub = copy.copy(room)
        sub.n = len(idx)
        sub.map = room.map[idx]
        sub.pos = room.pos[idx]
        result = original(sub, ang[idx], step, far, through)
        return tuple(v[inverse] for v in result)

    room.cast = cast
    try:
        yield room
    finally:
        del room.cast


@t.no_grad()
def check():
    for dispersed in (False, True):
        left, right = World(350200, 128), World(350200, 128)
        g = t.Generator().manual_seed(350201)
        times = [0., 0.]
        with shared_rays(right.r):
            for tick in range(24):
                images = []
                for j in (tick % 2, 1 - tick % 2):
                    start = time.perf_counter()
                    images.append((left, right)[j].r.picture())
                    times[j] += time.perf_counter() - start
                assert t.equal(*images)
                action = t.randint(5, (128,), generator=g) if dispersed else t.full((128,), (4, 3, 2, 1)[tick % 4])
                for a, b in zip(left.step(action), right.step(action)):
                    assert t.equal(a, b)
                for name in ("map", "pos", "head", "store", "alive"):
                    assert t.equal(getattr(left.r, name), getattr(right.r, name))
        assert "cast" not in vars(right.r)
        print("exact", "diverse" if dispersed else "shared", "seconds (original, grouped)", times)


if __name__ == "__main__":
    check()
