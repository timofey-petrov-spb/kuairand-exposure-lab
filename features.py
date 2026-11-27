"""Build next-day historical features for KuaiRand random exposures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PRIOR_WEIGHT = 20
INITIAL_RATE = 0.10
DAY_MS = 86_400_000
UTC_PLUS_8_MS = 28_800_000
SOURCE_TYPES = {
    'user_id': 'int32', 'video_id': 'int32', 'date': 'int32',
    'hourmin': 'int16', 'timestamp': 'int64', 'clicked': 'int8', 'tab': 'int16',
}


def daily_counts(frame, keys):
    return (frame.groupby([*keys, 'day'], sort=True, observed=True)['clicked']
            .agg(impressions='size', successes='sum').reset_index())


def past_totals(daily, keys, columns=('impressions', 'successes')):
    totals = daily.groupby(keys, sort=False)[list(columns)].cumsum() if keys else daily[list(columns)].cumsum()
    # Integer subtraction removes each day in full, including simultaneous rows.
    return daily.assign(**{column: totals[column] - daily[column] for column in columns})


def lookup_history(frame, keys, window=None):
    daily = daily_counts(frame, keys)
    if window is None:
        history = past_totals(daily, keys)
    else:
        history = pd.concat([daily.assign(day=daily['day'] + lag)
                             for lag in range(1, window + 1)], ignore_index=True)
        history = history.groupby([*keys, 'day'], sort=False, as_index=False)[
            ['impressions', 'successes']].sum()
    aligned = frame[[*keys, 'day']].merge(history, on=[*keys, 'day'], how='left', validate='many_to_one')
    return aligned['impressions'].fillna(0).to_numpy(), aligned['successes'].fillna(0).to_numpy()


def smoothed_rate(exposures, successes, reference):
    return ((successes + PRIOR_WEIGHT * reference) / (exposures + PRIOR_WEIGHT)).astype('float32')


def build(frame):
    required = set(SOURCE_TYPES)
    if not required <= set(frame.columns) or frame.empty or not frame['clicked'].isin((0, 1)).all():
        raise ValueError('Expected nonempty normalized KuaiRand binary exposures.')
    if frame[list(required)].isna().any().any():
        raise ValueError('Normalized exposures should have complete identifiers and time fields.')
    frame = frame.sort_values('timestamp', kind='stable').reset_index(drop=True).copy()
    # The dataset's date/hourmin fields disagree with its timestamps in some
    # rows. Use timestamp alone, with UTC+08:00 as the declared day convention.
    clock = frame['timestamp'].to_numpy(dtype=np.int64) + UTC_PLUS_8_MS
    frame['day'] = (clock // DAY_MS).astype('int32')
    observed = np.sort(frame['day'].unique())
    if len(observed) < 10:
        raise ValueError('At least 10 distinct dates are required for chronological 60/20/20 split.')
    validation_day, test_day = observed[len(observed) * 60 // 100], observed[len(observed) * 80 // 100]
    frame['split'] = np.select([frame['day'] < validation_day, frame['day'] < test_day],
                               ['train', 'validation'], default='test')
    boundaries = frame.groupby('split')['timestamp'].agg(['min', 'max'])
    if not (boundaries.loc['train', 'max'] < boundaries.loc['validation', 'min']
            and boundaries.loc['validation', 'max'] < boundaries.loc['test', 'min']):
        raise ValueError('Platform dates do not separate the supplied event timestamps.')

    out = frame[['split', 'user_id', 'timestamp', 'clicked']].copy()
    n, clicks = lookup_history(frame, [])
    global_ctr = smoothed_rate(n, clicks, INITIAL_RATE)
    out['global_prior_ctr'] = global_ctr

    def add_history(keys, name, reference, window=None):
        exposure, positive = lookup_history(frame, keys, window)
        rate = smoothed_rate(exposure, positive, reference)
        out[f'{name}_ctr'] = rate
        out[f'{name}_log_n'] = np.log1p(exposure).astype('float32')
        return rate

    tab_ctr = add_history(['tab'], 'tab', global_ctr)
    item_ctr = add_history(['video_id'], 'item', global_ctr)
    out['hist_ctr'] = item_ctr  # The fixed historical item baseline.
    out['item_seen'] = (out['item_log_n'] > 0).astype('int8')
    add_history(['user_id'], 'user', global_ctr)
    add_history(['user_id', 'tab'], 'user_tab', tab_ctr)
    add_history(['video_id', 'tab'], 'item_tab', tab_ctr)
    add_history(['video_id'], 'item_last_3d', item_ctr, window=3)

    phase = (clock % DAY_MS) * (2 * np.pi / DAY_MS)
    out['hour_sin'] = np.sin(phase).astype('float32')
    out['hour_cos'] = np.cos(phase).astype('float32')
    # IDs, target, raw tab, absolute time, and duplicate baseline column are metadata.
    excluded = {'split', 'user_id', 'timestamp', 'clicked', 'hist_ctr'}
    model_features = [name for name in out.columns if name not in excluded]
    frame['normalized_date'] = (pd.to_datetime(frame['day'], unit='D')
                                .dt.strftime('%Y%m%d').astype('int32'))
    frame_info = frame.groupby('split').agg(
        rows=('clicked', 'size'), users=('user_id', 'nunique'),
        first_date=('normalized_date', 'min'), last_date=('normalized_date', 'max'),
    )
    return out, {
        'model_features': model_features,
        'history': 'Only earlier dates formed from event timestamps at UTC+08:00. Within-day event and click labels are excluded.',
        'logged_context': 'time of day from event timestamp; tab used only as a key for historical rates',
        'earlier_holdout_feedback': 'Past days of validation/test update history, model weights stay fixed.',
        'prior_weight': PRIOR_WEIGHT, 'empty_day_one_prior': INITIAL_RATE,
        'item_recent_days': 3, 'split_rule': 'first 60% of distinct logged dates for train, next 20% validation, last 20% test',
        'splits': frame_info.to_dict(orient='index'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args()
    source = pd.read_csv(args.input, usecols=list(SOURCE_TYPES), dtype=SOURCE_TYPES)
    features, manifest = build(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    compression = {'method': 'gzip', 'compresslevel': 1, 'mtime': 1} if args.output.suffix == '.gz' else None
    features.to_csv(args.output, index=False, compression=compression, float_format='%.8g')
    args.manifest.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest['splits'], ensure_ascii=False))


if __name__ == '__main__':
    main()
