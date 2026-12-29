"""Independent implementation of the source calibration rules in Section VI.G."""
from collections import defaultdict
from statistics import mean


def capture_times(sensor_hz, duration_s=60):
    """Nominal 10 fps acquisition gate with an integer sensor clock."""
    if sensor_hz <= 0 or duration_s <= 0:
        raise ValueError("Positive sensor frequency and duration required")
    stride = (sensor_hz + 9) // 10
    return [i / sensor_hz for i in range(0, sensor_hz * duration_s, stride)]


def fit(rows):
    """Estimate mean sizes before radio transmission. GOP order starts at 1."""
    samples = defaultdict(list)
    for row in rows:
        if row["capture"] not in ("A", "B", "C"):
            raise ValueError("Only calibration captures A-C are permitted")
        rate, length, pos, order, size = (int(row[name]) for name in
            ("bitrate_kbps", "gop_length", "picture_position", "gop_order", "encoded_bytes"))
        if min(rate, length, pos, order, size) <= 0 or pos > length:
            raise ValueError("Invalid source sample")
        samples[rate, length, pos, min(order, 5)].append(size)
    return {k: mean(v) for k, v in samples.items() if len(v) >= 5}


def predict(table, rate, length, pos, order, baseline_bytes):
    """Nearest eligible order within a stratum. Ties favor earlier GOPs."""
    orders = [i for i in range(1, 6) if (rate, length, pos, i) in table]
    if not orders:
        return baseline_bytes
    nearest = min(orders, key=lambda i: (abs(i - min(order, 5)), i))
    return table[rate, length, pos, nearest]
