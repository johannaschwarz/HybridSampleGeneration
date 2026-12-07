"""Scores of one iteration: generator evaluation, outliers, IC-LPIPS and the size guard."""
from __future__ import annotations

import contextlib
import io
import itertools
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from hybrid_sample_generator.evaluation.service import evaluate_study

ROI_METRICS = ("roi_Contrast", "roi_Homogeneity", "roi_Energy", "roi_Correlation")
CUTOUT_METRICS = ("Contrast", "Homogeneity", "Energy", "Correlation")


def iqr_limits(values) -> dict:
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not len(values):
        return {"min": None, "max": None}
    q1, q3 = np.percentile(values, [25, 75])
    return {"min": float(q1 - 1.5 * (q3 - q1)), "max": float(q3 + 1.5 * (q3 - q1))}


def run_evaluation(config) -> tuple[dict, pd.DataFrame]:
    """Run evaluate_study and return its results plus one row per pair and metric."""
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        results = evaluate_study(config)
    frame = pd.read_csv(config.study.paths.metric_diffs_csv)
    rows = []
    for record in frame.itertuples():
        for metric, value in json.loads(record.metric_diffs).items():
            rows.append({"pair_id": record.pair_id, "real_anomaly_id": record.real_anomaly_id,
                         "synthetic_anomaly_id": record.synthetic_anomaly_id,
                         "calculator": record.feature_calculator, "metric": metric, "value": float(value)})
    return results, pd.DataFrame(rows)


def outlier_summary(diffs: pd.DataFrame, limits: dict, metrics) -> dict:
    """Share of pairs outside the frozen limits in at least one metric, plus per-metric medians."""
    part = diffs[diffs.metric.isin(metrics)]
    pairs = sorted(part.pair_id.unique())
    flagged = set()
    per_metric = {}
    for metric in metrics:
        rows = part[part.metric == metric]
        low, high = limits.get(metric, {}).get("min"), limits.get(metric, {}).get("max")
        outside = rows[((rows.value < low) if low is not None else False) | ((rows.value > high) if high is not None else False)]
        flagged |= set(outside.pair_id)
        per_metric[metric] = {"median_abs_diff": float(rows.value.median()) if len(rows) else None,
                              "outliers": int(len(outside))}
    return {"pairs": len(pairs), "outlier_pairs": len(flagged),
            "outlier_rate": (len(flagged) / len(pairs)) if pairs else None,
            "outlier_pair_ids": sorted(flagged), "per_metric": per_metric}


def pair_badness(diffs: pd.DataFrame, limits: dict, metrics) -> dict:
    """Per pair: largest diff relative to its metric's upper limit (>1 means outlier)."""
    part = diffs[diffs.metric.isin(metrics)]
    score = defaultdict(float)
    for row in part.itertuples():
        high = limits.get(row.metric, {}).get("max")
        if high:
            score[row.synthetic_anomaly_id] = max(score[row.synthetic_anomaly_id], row.value / high)
    return dict(score)


def mask_area_ratios(repository, store) -> list[float]:
    """Synthetic mask area / real mask area (cutout space) per synthetic anomaly."""
    ratios = []
    for synthetic in repository.list_synthetic_anomalies():
        real = repository.get_real_anomaly(synthetic.real_anomaly_id)
        real_area = np.count_nonzero(store.load_array(real.segmentation_path) > 0)
        synthetic_area = np.count_nonzero(store.load_array(synthetic.segmentation_path) > 0)
        if real_area:
            ratios.append(synthetic_area / real_area)
    return ratios


class ICLPIPS:
    """Intra-cluster LPIPS: mean pairwise LPIPS between variations of the same real anomaly."""

    def __init__(self):
        import lpips
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    def _tensor(self, array):
        # Cutouts are z-score normalised; map [-3, 3] linearly to LPIPS' [-1, 1].
        array = np.clip(np.asarray(array, dtype=np.float32), -3, 3) / 3
        array = array.reshape(-1, *array.shape[-2:])
        if array.shape[0] == 1:
            array = np.repeat(array, 3, axis=0)
        return self.torch.from_numpy(array[:3])[None].to(self.device)

    def __call__(self, repository, store) -> dict:
        groups = defaultdict(list)
        for synthetic in repository.list_synthetic_anomalies():
            groups[synthetic.real_anomaly_id].append(store.load_array(synthetic.image_path))
        values = {}
        with self.torch.no_grad():
            for real_id, images in groups.items():
                if len(images) < 2:
                    continue
                tensors = [self._tensor(image) for image in images]
                distances = [float(self.model(a, b).item()) for a, b in itertools.combinations(tensors, 2)]
                values[real_id] = float(np.mean(distances))
        return {"ic_lpips": float(np.mean(list(values.values()))) if values else None,
                "groups": len(values), "per_real_anomaly": values}
