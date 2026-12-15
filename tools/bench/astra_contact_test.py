"""Synthetic checks. Run python tools/bench/astra_contact_test.py."""
import unittest

import torch

from astra_contact_audit import paired, predictions


class ContactAuditTest(unittest.TestCase):
    def test_window_and_death(self):
        a = torch.tensor([[1, 0, 1], [1, 0, 0], [0, 0, 0]])
        b = a.clone()
        b[0, 2] = 2
        r = torch.tensor([[1, 0, 0], [1, 0, 0], [0, 0, 0]])
        live = torch.tensor([[True]*3, [True, False, False], [False]*3])
        args = (a, b, r, 0*r, live, live)
        self.assertEqual(paired(*args, start=0, window=2),
                         dict(assigned=3, evidence=2, stable=[1, 1, 0, 0],
                              changed=[1, 0, 1, 0], joint=1))
        self.assertEqual(paired(*args, start=0, window=1)["joint"], 0)
        b[1, 2] = 3
        with self.assertRaises(ValueError):
            paired(*args, start=0)

    def test_opportunity_before_repeat(self):
        z = torch.tensor([[3, 0, 3, 3], [3, 0, 0, 0]])
        item = z.clone()
        item[:, 1] = 3
        near = torch.zeros(2, 4, 5)
        near[0, 2, 4] = 1
        self.assertEqual(predictions(z, near, item, 0)["harm"],
                         dict(first=2, repeat=dict(n=1, positive=1),
                              opportunity=dict(n=2, positive=0)))


if __name__ == "__main__":
    unittest.main()
