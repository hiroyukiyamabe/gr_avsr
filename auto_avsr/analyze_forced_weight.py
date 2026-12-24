"""Analyse the forced-weight test (CLAUDE.md section 5.3).

Written and committed before any real run; every choice below is pre-registered
and must not change after results exist. Reads the forced runs written by
eval_forced_weight.py and the section 5.1 reference rows in exp/per_utt_sweep/.

Runs (handover Task 4): R1 static A, R2 gated A, R3 gated B at -10 dB, R4 gated A
at clean; R5 static M and R6 gated M at -10 dB (approved 2026-12-24). Variant M feeds
each arm's own clean train-split audio-feature mean in place of its audio features.

Measure per run, against the same arm's section 5.1 run at -10 dB:
  delta = CER(forced) - CER(reference), in points, CER = summed edits / summed
  reference length over the 400 test utterances. The point estimate is the
  full-sample delta. 95 % CI: percentile of a paired bootstrap, B = 10,000
  utterance resamples from np.random.default_rng(0), one resample shared by all
  runs; the bootstrap median is reported beside it.
  Rule: drop if delta <= -0.5 and the CI excludes 0; worse if delta >= +0.5 and
  the CI excludes 0; otherwise "no clear change".
Descriptive only: the share of the gap to VSR closed, (ref - forced) / (ref - 26.36),
and the delta against the arm's section 5.1 run at every SNR level.

Writes <dir>/summary.md and summary.json; refuses to overwrite.

Usage (from auto_avsr/):
  python analyze_forced_weight.py --dir exp/forced_weight
"""
import argparse
import csv
import json
import os

import numpy as np

B = 10_000
SEED = 0
THRESHOLD = 0.5  # pt, CLAUDE.md section 8
VSR_CER = 26.36  # section 2.5, the separately trained VSR model
REF_SNR = -10
CLEAN = 999999
SNRS = (999999, 20, 15, 10, 5, 0, -5, -10)
STATIC, GATED = "rohan_avsr_3448_static", "rohan_avsr_3448_gated"
CKPT = {STATIC: "f543646f", GATED: "6f0291cb"}
WHITE_SHA256 = "b031f778cc3b1f7b5617ae21718ec0e950006e77731407b6d8597163055a0e50"
# run: (arm, variant, force_gate, snr)
RUNS = {
    "R1": (STATIC, "A", [0.5, 0.0], REF_SNR),
    "R2": (GATED, "A", [0.5, 0.0], REF_SNR),
    "R3": (GATED, "B", [1.0, 0.0], REF_SNR),
    "R4": (GATED, "A", [0.5, 0.0], CLEAN),
    "R5": (STATIC, "M", [0.5, 0.5], REF_SNR),
    "R6": (GATED, "M", [0.5, 0.5], REF_SNR),
}
VERDICT_RUNS = ("R1", "R2", "R3")
M_RUNS = {"R5": "R1", "R6": "R2"}  # M run -> the same arm's variant A run
# Handover Task 5 (updated handover, after 212a7df), variant M: read per arm and only
# where A did not drop; any other combination gets no reading.
M_READINGS = {
    "m_drops": 'M drops: the zeroed input was the problem, not the missing information.',
    "both_no_change": 'A and M both show no clear change: first-order input statistics are not the cause. The remaining explanations are the video encoder and the downstream layers.',
    "both_worse": 'A and M both worse: consistent with the −10 dB audio still carrying useful information.',
}
# Handover Task 5 reading table (updated handover, after 212a7df), texts verbatim, in
# order; the first matching row applies. A tuple = any of these verdicts; "*" = any
# verdict. A combination that matches no row is reported as it is, without a reading.
READINGS = [
    (('drop', 'drop', 'drop'),
     'The layers after the gate can use video alone, and the gate can reach that state. Consistent with the gate’s learned policy being the bottleneck; augmented training is the next test.'),
    (('drop', 'drop', ('no clear change', 'worse')),
     'Removing audio helps, but the gate’s own extreme does not work as trained. Undecided between the sum-to-one design and the unfamiliar 2× video scale.'),
    (('drop', 'no clear change', '*'),
     'Fixed 50/50 fusion hurts at −10 dB. The gated arm is undecided between unfamiliar input, a weaker video encoder, and the downstream layers.'),
    ((('no clear change', 'worse'), 'drop', '*'),
     'The gated model’s later layers can use video alone. The static arm is undecided.'),
    (('no clear change', 'no clear change', '*'),
     'Undecided between unfamiliar input, a weaker AVSR video encoder, and the downstream layers. Variant M narrows it.'),
    (('worse', 'worse', '*'),
     'Either the −10 dB audio still carries useful information, or zeroed audio is unfamiliar input. Variant M helps separate the two. Do not describe this as “leaning on audio”.'),
]


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n_frames", "edit_distance", "ref_len"):
            r[k] = int(r[k])
        for k in ("gate_w_audio_mean", "gate_w_audio_min", "gate_w_audio_max"):
            r[k] = float(r[k])
    return rows


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load(args):
    runs, refs = {}, {}
    for name, (arm, variant, _, snr) in RUNS.items():
        stem = os.path.join(args.dir, arm, f"{variant}_snr_{snr}")
        runs[name] = {"rows": read_rows(stem + ".csv"), "meta": read_json(stem + "_meta.json")}
    for arm in (STATIC, GATED):
        for snr in SNRS:
            stem = os.path.join(args.per_utt_dir, arm, f"snr_{snr}")
            refs[arm, snr] = {"rows": read_rows(stem + ".csv"), "meta": read_json(stem + "_meta.json")}
    return runs, refs


def integrity(runs, refs, n):
    report = []

    def check(ok, msg):
        if not ok:
            raise SystemExit(f"INTEGRITY FAILURE: {msg}")
        report.append(msg)

    base = refs[STATIC, REF_SNR]["rows"]
    utts = [r["utt_id"] for r in base]
    check(len(utts) == n and len(set(utts)) == n, f"{n} unique utterances in the reference")
    for key, ref in refs.items():
        rows = ref["rows"]
        check([r["utt_id"] for r in rows] == utts and [r["ref_len"] for r in rows] == [r["ref_len"] for r in base],
              f"reference {key[0]} snr {key[1]}: same utterances, order and ref_len")
        check(ref["meta"]["checkpoint_sha256"].startswith(CKPT[key[0]]), f"reference {key[0]} snr {key[1]}: checkpoint {CKPT[key[0]]}")
    for name, run in runs.items():
        arm, variant, gate, snr = RUNS[name]
        rows, m = run["rows"], run["meta"]
        ref = refs[arm, snr]
        tag = f"{name} ({arm} {variant} snr {snr})"
        check(len(rows) == n and [r["utt_id"] for r in rows] == utts, f"{tag}: {n} rows, same utterances and order")
        check([r["ref_len"] for r in rows] == [r["ref_len"] for r in base], f"{tag}: same ref_len per utterance")
        check([r["n_frames"] for r in rows] == [r["n_frames"] for r in ref["rows"]], f"{tag}: same n_frames as the reference")
        check(m["checkpoint_sha256"] == ref["meta"]["checkpoint_sha256"], f"{tag}: same checkpoint as the reference ({m['checkpoint_sha256'][:8]})")
        check(m["git"]["dirty"] is False and m["smoke"] is False and m["limit_test_batches"] is None,
              f"{tag}: clean git tree, not a smoke run, full test set")
        check(m["forced_variant"] == variant and m["force_gate"] == gate, f"{tag}: variant {variant}, force_gate {gate}")
        if variant == "M":
            check(m["force_audio_feat"] is not None and m["force_audio_feat_smoke"] is False
                  and m["force_audio_feat_checkpoint_sha256"] == m["checkpoint_sha256"],
                  f"{tag}: full train-split audio-feature mean from this arm's own checkpoint")
        else:
            check(m["force_audio_feat"] is None, f"{tag}: audio features not replaced")
        check(m["snr_target"] == snr and m["noise_seed"] == 0 and m["noise_sha256"] == WHITE_SHA256,
              f"{tag}: snr_target {snr}, noise_seed 0, NoiseX-92 white")
        check(m["fusion_gate_freeze"] is (arm == STATIC), f"{tag}: fusion_gate_freeze = {arm == STATIC}")
        check(m["dataset_root"] == ref["meta"]["dataset_root"] and m["test_file"] == ref["meta"]["test_file"],
              f"{tag}: same dataset root and test file as the reference")
        check(abs(sum(r["edit_distance"] for r in rows) / sum(r["ref_len"] for r in rows) - m["cer_logged"]) < 1e-6,
              f"{tag}: rows reproduce the logged CER")
        # Same input and same gate as the reference: the override changes nothing upstream.
        check([r["audio_sha1"] for r in rows] == [r["audio_sha1"] for r in ref["rows"]], f"{tag}: audio input identical to the reference")
        if variant != "M":  # under M the gate's own output is computed from the mean audio feature
            check([r["gate_w_audio_mean"] for r in rows] == [r["gate_w_audio_mean"] for r in ref["rows"]],
                  f"{tag}: gate's own output identical to the reference, per utterance")
        check(abs(m["gate_w_audio_logged_forced"] - gate[1]) < 1e-6, f"{tag}: logged aggregate gate_w_audio is the forced {gate[1]}")
    for name in ("R1", "R5"):
        check(all(r["gate_w_audio_mean"] == r["gate_w_audio_min"] == r["gate_w_audio_max"] == 0.5 for r in runs[name]["rows"]),
              f"{name}: every gate column of the static arm reads exactly 0.5")
    check(runs["R5"]["meta"]["force_audio_feat_sha256"] != runs["R6"]["meta"]["force_audio_feat_sha256"],
          "R5 and R6 use different mean files (one per arm)")
    r2, r4 = runs["R2"]["rows"], runs["R4"]["rows"]
    check([a["edit_distance"] for a in r2] == [b["edit_distance"] for b in r4],
          "identity check: R4 (clean) and R2 (-10 dB) have the same edit distance on every utterance")
    differ = sum(a["audio_sha1"] != b["audio_sha1"] for a, b in zip(r2, r4))
    check(differ > n / 2, f"R4 and R2 audio inputs differ on most utterances ({differ}/{n})")
    return report


def cer(edits, ref_len):
    return 100.0 * edits.sum() / ref_len.sum()


def measures(runs, refs, n):
    idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    ref_len = np.array([r["ref_len"] for r in refs[STATIC, REF_SNR]["rows"]])
    len_b = ref_len[idx].sum(axis=1)
    edits = lambda rows: np.array([r["edit_distance"] for r in rows])
    out = {}
    for name, (arm, variant, gate, snr) in RUNS.items():
        ef = edits(runs[name]["rows"])
        er = edits(refs[arm, REF_SNR]["rows"])
        boot = 100.0 * (ef[idx].sum(axis=1) - er[idx].sum(axis=1)) / len_b
        lo, hi = np.percentile(boot, [2.5, 97.5])
        c_f, c_r = cer(ef, ref_len), cer(er, ref_len)
        d = c_f - c_r
        if d <= -THRESHOLD and hi < 0:
            verdict = "drop"
        elif d >= THRESHOLD and lo > 0:
            verdict = "worse"
        else:
            verdict = "no clear change"
        by_snr = {}
        for s in SNRS:
            es = edits(refs[arm, s]["rows"])
            b = 100.0 * (ef[idx].sum(axis=1) - es[idx].sum(axis=1)) / len_b
            l2, h2 = np.percentile(b, [2.5, 97.5])
            by_snr[s] = {"ref_cer": cer(es, ref_len), "delta": c_f - cer(es, ref_len), "ci_lo": l2, "ci_hi": h2}
        out[name] = {
            "arm": arm, "variant": variant, "force_gate": gate, "snr": snr,
            "cer_forced": c_f, "cer_ref": c_r, "delta": d, "ci_lo": lo, "ci_hi": hi,
            "boot_median": float(np.median(boot)), "verdict": verdict,
            "gap_to_vsr_closed": (c_r - c_f) / (c_r - VSR_CER),
            "better_worse_tie": [int((ef < er).sum()), int((ef > er).sum()), int((ef == er).sum())],
            "delta_by_ref_snr": by_snr,
        }
    return out


def reading(m):
    obs = tuple(m[r]["verdict"] for r in VERDICT_RUNS)
    for pattern, text in READINGS:
        if all(p == "*" or o == p or (isinstance(p, tuple) and o in p) for p, o in zip(pattern, obs)):
            return obs, pattern, text
    return obs, None, None


def m_reading(m):
    out = {}
    for mr, ar in M_RUNS.items():
        a, v = m[ar]["verdict"], m[mr]["verdict"]
        if a == "drop":
            key = None
        elif v == "drop":
            key = "m_drops"
        elif a == v == "no clear change":
            key = "both_no_change"
        elif a == v == "worse":
            key = "both_worse"
        else:
            key = None
        out[mr] = {"arm": m[mr]["arm"], "A": a, "M": v, "reading": M_READINGS.get(key)}
    return out


def snr_label(s):
    return "clean" if s == CLEAN else f"{s} dB"


def write_markdown(path, checks, m, obs, pattern, text, mread):
    L = ["# Forced-weight test: summary", "",
         "Generated by `analyze_forced_weight.py` (pre-registered; CLAUDE.md section 5.3). "
         "Checkpoints: the section 5.1 twins `model_avg_10.pth` (static f543646f, gated 6f0291cb). "
         "Noise: NoiseX-92 white (`white_16k.wav`), `decode.noise_seed=0`.", "",
         "Scope: one checkpoint and one training seed per arm, one noise type. The forced CER is a "
         "diagnostic, never a system result, and 26.36 % comes from a different model.", "",
         f"## Integrity checks (all {len(checks)} passed)", ""]
    L += [f"- {c}" for c in checks]
    L += ["", "## Runs against each arm's section 5.1 run at -10 dB", "",
          f"Delta = forced - reference, CER pt; 95 % paired-bootstrap CI (B = {B}, rng({SEED})); "
          f"rule: drop / worse needs |delta| >= {THRESHOLD} pt and a CI excluding 0.", "",
          "| run | arm | variant (w_video, w_audio) | SNR | forced CER | reference CER | delta [95 % CI] | bootstrap median | better / worse / tie | verdict | gap to VSR closed (descriptive) |",
          "|---|---|---|---|---:|---:|---|---:|---|---|---:|"]
    for name, r in m.items():
        bwt = " / ".join(map(str, r["better_worse_tie"]))
        L.append(f"| {name} | {r['arm']} | {r['variant']} ({r['force_gate'][0]}, {r['force_gate'][1]}) | {snr_label(r['snr'])} | "
                 f"{r['cer_forced']:.2f} | {r['cer_ref']:.2f} | {r['delta']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | "
                 f"{r['boot_median']:+.2f} | {bwt} | {'(identity check)' if name == 'R4' else r['verdict']} | "
                 f"{100 * r['gap_to_vsr_closed']:.0f} % |")
    L += ["", "R4 is compared with the gated reference at -10 dB like the others; its role is the identity "
          "check against R2 (above).", "",
          "## Reading (handover Task 5 table)", "",
          f"Observed: R1 {obs[0]}, R2 {obs[1]}, R3 {obs[2]}.", ""]
    L += ["| R1 static A | R2 gated A | R3 gated B | Reading | observed |", "|---|---|---|---|---|"]
    for pat, txt in READINGS:
        cells = [" or ".join(p) if isinstance(p, tuple) else ("any" if p == "*" else p) for p in pat]
        L.append(f"| {' | '.join(cells)} | {txt} | {'**this one**' if pat == pattern else ''} |")
    L += ["", f"**Reading:** {text}" if text else
          "**No reading:** the observed combination matches no row of the table and is reported as it is.", ""]
    L += ["## Variant M (handover Task 5)", "",
          "| arm | A verdict | M verdict | reading |", "|---|---|---|---|"]
    for mr, x in mread.items():
        L.append(f"| {x['arm']} ({M_RUNS[mr]} / {mr}) | {x['A']} | {x['M']} | "
                 f"{x['reading'] or 'no reading: reported as it is'} |")
    L += ["", "The mean is over clean ROHAN train audio; training audio had babble mixed in, so it is not "
          "the mean of what the encoder saw in training.", ""]
    L += ["## Delta against the arm's section 5.1 run at every SNR (descriptive)", "",
          "Forced CER does not depend on the SNR (audio weight 0, or a constant audio feature under M); this compares it with the arm's unforced curve.", "",
          "| run | " + " | ".join(snr_label(s) for s in SNRS) + " |", "|---|" + "---|" * len(SNRS)]
    for name in VERDICT_RUNS + tuple(M_RUNS):
        r = m[name]
        L.append(f"| {name} | " + " | ".join(
            f"{v['delta']:+.2f} [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] (ref {v['ref_cer']:.2f})"
            for v in (r["delta_by_ref_snr"][s] for s in SNRS)) + " |")
    L += ["", "The logged aggregate `gate_w_audio` of each forced run is the forced value; the CSV gate "
          "columns are the gate's own output before the override.", ""]
    with open(path, "x", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="exp/forced_weight")
    ap.add_argument("--per-utt-dir", default="exp/per_utt_sweep")
    ap.add_argument("--expect-n", type=int, default=400)
    args = ap.parse_args()
    out_md, out_json = os.path.join(args.dir, "summary.md"), os.path.join(args.dir, "summary.json")
    for p in (out_md, out_json):
        if os.path.exists(p):
            raise SystemExit(f"refusing to overwrite {p}")

    runs, refs = load(args)
    checks = integrity(runs, refs, args.expect_n)
    m = measures(runs, refs, args.expect_n)
    obs, pattern, text = reading(m)
    mread = m_reading(m)
    write_markdown(out_md, checks, m, obs, pattern, text, mread)
    with open(out_json, "x", encoding="utf-8") as f:
        json.dump({"checks": checks, "runs": m, "observed": obs, "reading": text, "variant_m": mread}, f, indent=2, default=float)
    print(open(out_md, encoding="utf-8").read())


if __name__ == "__main__":
    main()
