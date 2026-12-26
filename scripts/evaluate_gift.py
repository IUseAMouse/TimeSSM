"""GIFT-Eval of TimeSSM-2 through `timessm.forecast`, the procedure behind its published scores.

The 97 configs, their split and their metrics are those of the official harness, transcribed in gift.py. A
multivariate config is read by items: the variates of a series are the targets of one item. At each test window,
every item of the config goes to `timessm.forecast` in one call, with the declared frequency and season of the
config, the sign-flip average and the rules of `timessm.rules`.

    hf download Salesforce/GiftEval --repo-type dataset --local-dir <GIFT-Eval root>
    python scripts/evaluate_gift.py --gift <GIFT-Eval root> --out <folder>    # MASE 0.6901, CRPS 0.4687

Writes per_config.json (a config in it is not read again), all_results.csv in the format of the leaderboard and
summary.json (the geometric mean of the ratios to the official Seasonal Naive). The published run read the items
by batches of 64 rows on one A100 40GB; another batch size pads the items differently and can move the last digits.
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import gift
import timessm
from timessm.frequency import gift_season

logger = logging.getLogger("gift")

CSV_HEADER = ("dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],"
              "eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],eval_metrics/sMAPE[0.5],eval_metrics/MSIS,"
              "eval_metrics/RMSE[mean],eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],"
              "eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates")


def csv_row(config: str, name: str, m: dict) -> str:
    """The point forecast is the median: MSE[mean] is MSE[0.5]. MSIS needs the 95% interval, outside the nine
    quantiles 0.1 to 0.9."""
    return (f"{config},{name},{m['MSE']},{m['MSE']},{m['MAE']},{m['MASE']},{m['MAPE']},{m['sMAPE']},nan,"
            f"{m['RMSE']},{m['NRMSE']},{m['ND']},{m['CRPS']},,")


def evaluate_config(model, config: str, data: gift.ConfigData, batch_rows: int) -> dict:
    """The metrics of one config over its scored instances (a variate with a target and something observed in
    the context the model reads)."""
    windows = defaultdict(dict)                 # windows left to the end of the series -> item -> its variates
    for one in gift.iter_test_instances(data.series, data.h, data.windows, data.n_variates):
        k = (len(data.series[one.series_idx]) - len(one.context)) // data.h
        windows[k].setdefault(one.series_idx // data.n_variates, []).append(one)
    freq, season = config.split("/")[1], gift_season(config) or 0
    acc = gift.MetricAccumulator()
    for k in sorted(windows, reverse=True):     # the oldest window first
        items = list(windows[k].values())
        fans = timessm.forecast(model, [np.stack([one.context for one in item]) for item in items], data.h,
                                freq=freq, season=season, quantile_levels=gift.QUANTILE_LEVELS,
                                batch_rows=batch_rows)
        for item, fan in zip(items, fans):
            for one, f in zip(item, fan):
                if one.scored and np.isfinite(one.context[-model.input_length:]).any():
                    acc.add(one.target, f[:, f.shape[1] // 2], f, gift.seasonal_error(one.context, data.m))
    return {"config": config, "prediction_length": data.h, "seasonality": data.m, "windows": data.windows,
            "n_series": len(data.series), "n_instances": acc.n_instances, "model": acc.result()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="IUseAMouse/TimeSSM-2", help="a Hugging Face id or a local directory")
    ap.add_argument("--revision", default=None, help="the revision of the Hugging Face repository")
    ap.add_argument("--gift", type=Path, required=True, help="the GIFT-Eval snapshot (Salesforce/GiftEval)")
    ap.add_argument("--out", type=Path, required=True, help="folder of the result files (resumed)")
    ap.add_argument("--name", default="TimeSSM-2", help="model name written in the results")
    ap.add_argument("--configs", default="", help="comma-separated configs to keep")
    ap.add_argument("--batch-rows", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = timessm.from_pretrained(a.model, device=a.device, revision=a.revision)
    keep = set(a.configs.split(",")) - {""}
    configs = [c for c in gift.GIFT_CONFIGS if not keep or c in keep]
    a.out.mkdir(parents=True, exist_ok=True)
    per = a.out / "per_config.json"
    results = json.loads(per.read_text()) if per.exists() else {}
    for i, config in enumerate(configs):
        if config in results:
            continue
        t0 = time.monotonic()
        data = gift.load_config(a.gift, config, multivariate=True)
        results[config] = r = evaluate_config(model, config, data, a.batch_rows)
        per.write_text(json.dumps(results, indent=1))
        logger.info(f"[{i + 1}/{len(configs)}] {config}: MASE {r['model']['MASE']:.3f} CRPS {r['model']['CRPS']:.3f} "
                    f"({r['n_instances']} instances, {time.monotonic() - t0:.0f}s)")
    rows = [CSV_HEADER] + [csv_row(c, a.name, results[c]["model"]) for c in gift.GIFT_CONFIGS if c in results]
    (a.out / "all_results.csv").write_text("\n".join(rows) + "\n")
    summary = {"model": a.name, "n_configs": len(results),
               "vs_official_seasonal_naive": gift.aggregate({c: r["model"] for c, r in results.items()},
                                                            gift.official_seasonal_naive())}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    s = summary["vs_official_seasonal_naive"]
    logger.info(f"MASE {s['geomean_MASE_ratio']:.4f} CRPS {s['geomean_CRPS_ratio']:.4f} ({s['n_configs_CRPS']} configs)")


if __name__ == "__main__":
    main()
