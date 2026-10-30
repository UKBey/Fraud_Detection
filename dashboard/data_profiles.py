"""Dataset-level temporal summaries without reading model results."""
import csv
from collections import defaultdict
from pathlib import Path

_CACHE = {}


def profile(root, dataset):
    root = Path(root)
    if dataset == 'paysim_no_balance':
        dataset = 'paysim'
    paths = ([root / "output/data/paysim/splits" / f"{name}.csv" for name in ("train", "validation", "test")] if dataset == "paysim" else
             [root / "datasets/ieee_cis/train_transaction.csv"] if dataset == "ieee_cis" else
             [root / "datasets/eliptic/elliptic_txs_classes.csv", root / "datasets/eliptic/elliptic_txs_features.csv"])
    if not all(path.is_file() for path in paths):
        return {"splits": [], "timeline": []}
    key = (dataset, *((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths))
    if key in _CACHE:
        return _CACHE[key]
    if dataset == "paysim":
        splits, timeline = [], defaultdict(lambda: [0, 0])
        for name, path in zip(("train", "validation", "test"), paths):
            total = fraud = 0
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                step_index, label_index = header.index("step"), header.index("isFraud")
                for row in reader:
                    step, label = int(row[step_index]), int(row[label_index])
                    if label not in (0, 1):
                        raise ValueError("Geçersiz PAYSim etiketi.")
                    total += 1
                    fraud += label
                    timeline[step][0] += 1
                    timeline[step][1] += label
            splits.append({"split": name, "transaction_count": total, "fraud_count": fraud,
                           "fraud_rate_percent": round(100 * fraud / total, 4) if total else None})
        result = {"splits": splits, "timeline": [{"step": step, "transaction_count": total, "fraud_count": fraud} for step, (total, fraud) in sorted(timeline.items())]}
        _CACHE[key] = result
        return result
    entries = []
    if dataset == "ieee_cis":
        with paths[0].open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                entries.append((int(float(row["TransactionDT"])), int(row["isFraud"])))
        if not entries:
            raise ValueError("IEEE-CIS veri dosyası boş.")
        times = sorted(step for step, _ in entries)
        train_cut, val_cut = times[int(len(times) * .70)], times[int(len(times) * .85)]
        def split(step):
            return "train" if step < train_cut else "validation" if step < val_cut else "test"
        bucket = lambda step: step // 86400
    else:
        labels = {}
        with paths[0].open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["class"] not in ("1", "2", "unknown"):
                    raise ValueError("Geçersiz Elliptic sınıfı.")
                labels[row["txId"]] = None if row["class"] == "unknown" else int(row["class"] == "1")
        with paths[1].open(encoding="utf-8", newline="") as stream:
            for line in stream:
                tx, step, _ = line.split(",", 2)
                if tx not in labels:
                    raise ValueError("Elliptic işlem etiketi bulunamadı.")
                entries.append((int(step), labels[tx]))
        def split(step):
            if dataset == "elliptic_pre":
                return "train" if step <= 28 else "validation" if step <= 34 else "test" if step <= 42 else None
            return "train" if step <= 34 else "validation" if step <= 42 else "test" if step <= 49 else None
        bucket = lambda step: step
    split_counts = defaultdict(lambda: [0, 0, 0])
    timeline = defaultdict(lambda: [0, 0, 0])
    for step, label in entries:
        group = split(step)
        if group is None:
            continue
        for counts in (split_counts[group], timeline[bucket(step)]):
            counts[0] += 1
            counts[1] += label == 1
            counts[2] += label is None
    splits = []
    for name in ("train", "validation", "test"):
        total, fraud, unknown = split_counts[name]
        known = total - unknown
        splits.append({"split": name, "transaction_count": total, "fraud_count": fraud, "unknown_count": unknown,
                       "fraud_rate_percent": round(100 * fraud / known, 3) if known else None})
    result = {"splits": splits, "timeline": [{"step": step, "transaction_count": total, "fraud_count": fraud, "unknown_count": unknown} for step, (total, fraud, unknown) in sorted(timeline.items())]}
    _CACHE[key] = result
    return result
