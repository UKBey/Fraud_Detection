import tempfile
import unittest
from pathlib import Path

import pandas as pd
from features.ieee_cis_features import add_history_features


class HistoryTest(unittest.TestCase):
    def test_strict_history_and_missing_identifiers(self):
        frame = pd.DataFrame({"TransactionID": [1, 2, 3, 4, 5], "TransactionDT": [1, 1, 2, 3, 4],
                              "TransactionAmt": [5, 7, 3, 2, 1], "card1": [10, 10, 10, None, None],
                              "P_emaildomain": ["x", "x", "x", None, None]})
        with tempfile.TemporaryDirectory() as directory:
            add_history_features(frame, Path(directory), True)
        self.assertEqual(frame.card_previous_count.tolist(), [0, 0, 2, 0, 0])
        self.assertEqual(frame.card_previous_amount.tolist(), [0, 0, 12, 0, 0])
        self.assertEqual(frame.pair_previous_count.tolist(), [0, 0, 2, 0, 0])
        self.assertNotEqual(frame._card.iloc[3], frame._card.iloc[4])
        self.assertNotEqual(frame._peer.iloc[3], frame._peer.iloc[4])


if __name__ == "__main__":
    unittest.main()
