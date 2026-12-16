"""End-to-end run: raw Excel -> cleaned data -> RFM -> segments -> tables and figures.

    python scripts/run_pipeline.py [--k 4]
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_segmentation import data, model, plots, rfm as rfm_mod  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="number of segments")
    ap.add_argument("--data", default=str(data.DEFAULT_PATH))
    args = ap.parse_args()

    out_fig, out_rep, out_mod = ROOT / "figures", ROOT / "reports", ROOT / "models"
    for d in (out_rep, out_mod):
        d.mkdir(exist_ok=True)

    clean, log = data.clean_transactions(data.load_raw(args.data))
    print("Cleaning:", json.dumps(log, indent=2))

    rfm = rfm_mod.build_rfm(clean)
    scan = model.scan_k(rfm)
    print(scan.round(3).to_string(index=False))
    seg = model.fit_segments(rfm, k=args.k)
    prof = model.profile(seg.rfm)
    print(prof.to_string())
    print({k: round(v, 3) for k, v in seg.metrics.items()})

    plots.rfm_distributions(rfm, out_fig / "rfm_distributions.png")
    plots.model_selection(scan, args.k, out_fig / "elbow.png")
    plots.segment_scatter(seg.rfm, out_fig / "segments.png")
    plots.segment_profiles(seg.rfm, out_fig / "profiles.png")

    scan.round(4).to_csv(out_rep / "k_scan.csv", index=False)
    prof.to_csv(out_rep / "segment_profile.csv")
    seg.rfm.to_csv(out_rep / "customer_segments.csv")
    (out_rep / "metrics.json").write_text(
        json.dumps({"cleaning": log, "k": args.k, **seg.metrics}, indent=2, default=float)
    )
    joblib.dump(seg.pipeline, out_mod / "segmentation_pipeline.joblib")


if __name__ == "__main__":
    main()
