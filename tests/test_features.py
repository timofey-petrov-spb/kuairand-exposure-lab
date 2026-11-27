import unittest

import pandas as pd

from features import DAY_MS, UTC_PLUS_8_MS, build, lookup_history


class HistoryTest(unittest.TestCase):
    def fixture(self):
        rows = []
        for day in range(10):
            for user, clicked in ((2, 0), (1, 1)):
                # Deliberate raw date and hour inconsistencies. Feature time
                # is derived from the event timestamp instead of these fields.
                rows.append(dict(user_id=user, video_id=8, date=20220422, hourmin=1234,
                                 timestamp=(19000 + day) * DAY_MS - UTC_PLUS_8_MS + user,
                                 clicked=clicked, tab=1))
        return pd.DataFrame(rows[::-1])

    def test_same_and_future_outcomes_cannot_change_current_features(self):
        raw = self.fixture()
        cutoff = (19000 + 5) * DAY_MS - UTC_PLUS_8_MS
        intervention = raw.copy()
        mask = intervention['timestamp'] >= cutoff
        intervention.loc[mask, 'clicked'] = 1 - intervention.loc[mask, 'clicked']
        reference, info = build(raw)
        changed, _ = build(intervention)
        evaluated_prefix = reference['timestamp'] < cutoff + DAY_MS
        features = info['model_features'] + ['hist_ctr']
        pd.testing.assert_frame_equal(reference.loc[evaluated_prefix, features],
                                      changed.loc[evaluated_prefix, features])
        self.assertEqual(reference.groupby('split').size().to_dict(),
                         {'train': 12, 'validation': 4, 'test': 4})
        self.assertTrue((reference.iloc[:2]['hist_ctr'] == 0.1).all())
        self.assertTrue((reference.iloc[2:]['item_seen'] == 1).all())

    def test_recent_window_respects_gaps_and_excludes_present(self):
        exposures = pd.DataFrame({'video_id': [1, 1, 1, 1, 2],
                                  'day': [1, 4, 4, 8, 8], 'clicked': [1, 0, 1, 0, 1]})
        count, positive = lookup_history(exposures, ['video_id'], window=3)
        self.assertEqual(count.tolist(), [0, 1, 1, 0, 0])
        self.assertEqual(positive.tolist(), [0, 1, 1, 0, 0])
