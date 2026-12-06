"""
Score speaker-change predictions against an annotation file.
 
    python evaluate_speaker_change.py predictions.json annotations.json
        [--tolerance 1.0] [--bridge-gap-sec 0] [--annotated-end 186.5] [--out report.json]
 
* Reference changes come from the same derive_activity_changes() used for
  training, so training and scoring share one definition.
* Predictions are already de-duplicated events (the detector peak-decodes),
  so they are NOT merged into groups again.
* Only the annotated part of the recording is scored; predictions after the
  last annotated segment are ignored instead of counted as false positives.
* Matching is one-to-one: each prediction can explain only one reference change.
"""
 
import argparse
import json
from pathlib import Path
 
import speaker_change_core as core
 
 
def read_prediction_times(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    items = data["predictions"] if isinstance(data, dict) else data
    return sorted(float(p["time_sec"]) for p in items)
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    parser.add_argument("annotations")
    parser.add_argument("--tolerance", type=float, default=core.MATCH_TOLERANCE_SEC)
    parser.add_argument("--bridge-gap-sec", type=float, default=0.0)
    parser.add_argument("--annotated-end", type=float)
    parser.add_argument("--out")
    args = parser.parse_args()
 
    segments = core.load_segments(args.annotations)
    end = args.annotated_end or max(s[1] for s in segments)
 
    truth = [t for t in core.derive_activity_changes(segments, None, args.bridge_gap_sec)
             if t <= end]
 
    # A change within 1 s of either end cannot be seen by a 2 s window.
    lo, hi = core.WINDOW_SEC / 2, end - core.WINDOW_SEC / 2
    truth = [t for t in truth if lo <= t <= hi]
    pred = [t for t in read_prediction_times(args.predictions) if t <= end]
 
    m = core.match_events(pred, truth, args.tolerance)
 
    print(f"Scored region: 0-{end:.1f}s | tolerance {args.tolerance}s")
    print(f"Reference changes {len(truth)} | predicted events {len(pred)}")
    print(f"TP {m['tp']}  FP {m['fp']}  FN {m['fn']}")
    print(f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
 
    matched_t = {ti for _, ti, _ in m["matches"]}
    matched_p = {pi for pi, _, _ in m["matches"]}
 
    print("\nMatched:")
    for pi, ti, err in sorted(m["matches"], key=lambda x: truth[x[1]]):
        print(f"  truth {truth[ti]:8.3f}  pred {pred[pi]:8.3f}  error {err:.3f}s")
    print("Missed reference changes:", [round(t, 3) for i, t in enumerate(truth) if i not in matched_t])
    print("Unmatched predictions:  ", [round(t, 3) for i, t in enumerate(pred) if i not in matched_p])
 
    if args.out:
        report = {k: v for k, v in m.items() if k != "matches"}
        report.update({
            "tolerance_sec": args.tolerance,
            "scored_until_sec": end,
            "reference_changes_sec": truth,
            "predicted_events_sec": pred,
            "matches": [{"truth": truth[ti], "pred": pred[pi], "error_sec": err}
                        for pi, ti, err in m["matches"]],
        })
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nSaved:", args.out)
 
 
if __name__ == "__main__":
    main()
 
