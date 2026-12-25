# Results: Tamura Reproduction + Dynamic-Fusion Study

Final numbers as of 2026-07-12 (extended SNR sweep added 2026-10-08, §2.1;
ASR/VSR under the same sweep 2026-10-22, §2.2; seeded per-utterance twin sweep
with paired bootstrap and gate diagnostic 2026-10-23, §2.3; strong-form gate
test with chunk-wise corruption 2026-10-23, §2.4; forced-weight diagnostic
2026-12-24, §2.6).
Reproduction target: Kondo & Tamura, "Audio-Visual Speech Recognition Based on
Cross-Lingual Transfer Learning" (APSIPA ASC 2025),
framework (c) — English front-ends from the 3,448 h Auto-AVSR checkpoints,
fine-tuned; everything else trained from scratch on Japanese ROHAN4600 data.
All CER in % on our 400-sentence test split, `model_avg_10.pth` checkpoints,
white-noise evals (NoiseX-92, held out from training). Full experimental log:
`REPRODUCTION_PLAN.md`.

## 1. Main reproduction table (framework (c))

| Row | Condition | Ours | Paper | Verdict / note |
|---|---|---:|---:|---|
| ASR (16 kHz) | clean | **3.87** | 3.88 | exact reproduction |
| ASR (16 kHz) | white 10 dB | **26.09** | 26.02 | near-exact |
| ASR (16 kHz) | white 5 dB | **43.42** | 40.13 | close; high-variance regime |
| VSR (25 fps) | clean | **26.36** | 19.70 | gap isolated to video data (§3) |
| AVSR static | clean | **3.13** | 2.78 ⁽¹⁾ | matches 16 kHz-adjusted expectation ~3.2–3.3 ⁽²⁾ |
| AVSR static | white 10 dB | **10.79** | 11.95 ⁽¹⁾ | at/better than paper ⁽³⁾ |
| AVSR static | white 5 dB | **15.73** | 16.11 ⁽¹⁾ | matched |

**Superseded for reporting (2026-11-22):** the noisy rows above are from
unseeded evals. The same rows on one fixed-seed evaluation are in §2.5: ASR
10 dB 26.14, 5 dB 43.22; AVSR static 10 dB 10.64, 5 dB 15.40. Verdicts unchanged.

⁽¹⁾ Paper's AVSR is 19,200 Hz-only; ours runs 16,000 Hz (see deviations, §5).
⁽²⁾ Adjustment via the paper's own ASR 16 k vs 19.2 k penalty (3.88 vs 3.34).
⁽³⁾ Direction consistent with the paper's ASR rows: 16 kHz is the more
noise-robust rate (their ASR @ 10 dB: 26.02 @ 16 k vs 34.74 @ 19.2 k).

**Relative multimodal gains reproduce:** clean ASR→AVSR −19 % rel. (paper −17 %);
10 dB −59 % rel. (paper −54 %); 5 dB −64 % rel. (paper −60 %). The 10→5 dB
degradation asymmetry also reproduces: AVSR +4.9 pt vs ASR +17.3 pt (paper:
+4.2 vs +14.1).

## 2. Dynamic-fusion twin study (blind per-frame gate, Option A)

Twin runs identical in every respect (16 kHz, `max_frames` 800, 40 epochs,
3,448 h AV front-ends) except `fusion_gate_freeze`.

Noisy numbers in this table are the July 2026 evals (`eval.py`). The October
re-eval of the same checkpoints (§2.1) gives slightly different noisy CERs
because eval noise is unseeded — the 10 dB winner flips. Read both tables
together; neither set of sub-0.5 pt gaps is significant.
**Superseded for twin comparisons (2026-10-23) by §2.3**, where both arms see
identical seeded noise and every gap carries a paired-bootstrap interval. The
numbers below are kept as the July record.

| Condition | AVSR static (frozen gate) | AVSR gated | gate_w_audio (gated) |
|---|---:|---:|---:|
| clean | **3.13** | 3.52 | 0.537 |
| white 10 dB | 10.79 | **10.70** | 0.489 |
| white 5 dB | **15.73** | 16.28 | 0.443 |

**Verdict: ~~mechanism confirmed, benefit absent~~ utterance-level response
confirmed (§2.3); per-frame interpretation not validated (§2.4); benefit
absent.** (Corrected 2026-10-24: "mechanism confirmed" overclaimed under
CLAUDE.md §5 once the per-frame reading failed in §2.4.) The gate re-weights exactly as
designed — its audio weight falls monotonically with SNR with no SNR
supervision (static arm reads 0.5 exactly, the frozen-gate sanity check) — but
recognition ties at 10 dB (Δ0.09) and static wins clean (+0.39) and 5 dB
(+0.55). Interpretation: noise-augmented training already makes static fusion
robust; stationary white noise gives per-frame gating nothing temporal to
exploit; and even 5 dB audio out-informs clean video (AVSR 15.7 vs VSR 26.4),
so down-weighting audio has a price. **Future work:** non-stationary noise
(held-out babble), utterance-level gating. (SNR ≤ 0 dB: done, §2.1.
Chunk-wise, eval-only white noise and video corruption: done 2026-10-23,
§2.4. Static is still better, by 0.9 pt under audio chunks.)

### 2.1 Extended white-noise sweep (2026-10-08): clean → −10 dB

Same two `model_avg_10.pth` checkpoints, same eval settings as above
(`rohan_avsr_fixed`, 16 kHz, NoiseX-92 white via `eval_sweep.py`), extended to
eight levels. CSVs: `auto_avsr/exp/snr_sweep_rohan_avsr_3448_{static,gated}.csv`;
plot: `auto_avsr/exp/snr_sweep_white_8lvl.png`; log:
`auto_avsr/exp/white_sweep_8lvl.log` (all 16 evals, each delimited by
`=== <timestamp> <exp> snr=<snr> ===` / `=== exit <code> ===`; the
`NativeCommandError` "triton not found" lines are benign stderr).
CSV columns: `snr_target` (999999 = clean), `cer` (fraction, ×100 for %),
`gate_w_audio` (audio gate weight averaged over all test-set frames, `lightning_av.py`;
0.5 = frozen gate).

To reproduce (PowerShell, from `auto_avsr\`, venv active; ~12 min/eval,
~3.2 h total). `eval_sweep.py` **appends** to `exp/snr_sweep_<exp_name>.csv`,
so rename the existing CSVs first:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$log = "exp\white_sweep_8lvl.log"
foreach ($exp in "rohan_avsr_3448_static", "rohan_avsr_3448_gated") {
  foreach ($snr in 999999, 20, 15, 10, 5, 0, -5, -10) {
    "=== $(Get-Date -Format s) $exp snr=$snr ===" | Out-File -Append -Encoding utf8 $log
    python eval_sweep.py +experiment=rohan_avsr_fixed exp_dir=exp exp_name=$exp `
      pretrained_model_path=exp/$exp/model_avg_10.pth transfer_frontend=false `
      +data.num_workers=2 decode.snr_target=$snr `
      decode.noise_filename=../noise_datasets/white_16k.wav *>> $log
    "=== exit $LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
  }
}
python plot_snr_sweep.py --baseline exp/snr_sweep_rohan_avsr_3448_static.csv `
  --gated exp/snr_sweep_rohan_avsr_3448_gated.csv --out exp/snr_sweep_white_8lvl.png
```

Expect noisy CERs to differ by a few tenths from the table (unseeded noise,
finding 2); clean must reproduce exactly (3.13 / 3.52).

| SNR (white) | AVSR static | AVSR gated | Δ (gated − static) | gate_w_audio (gated) |
|---|---:|---:|---:|---:|
| clean | **3.13** | 3.52 | +0.39 | 0.537 |
| 20 dB | 5.60 | **5.36** | −0.24 | 0.538 |
| 15 dB | 7.91 | **7.37** | −0.54 | 0.522 |
| 10 dB | **10.48** | 10.73 | +0.25 | 0.489 |
| 5 dB | **15.77** | 16.14 | +0.37 | 0.443 |
| 0 dB | **23.21** | 24.10 | +0.89 | 0.392 |
| −5 dB | 30.08 | **29.94** | −0.14 | 0.359 |
| −10 dB | 32.57 | **32.04** | −0.53 | 0.346 |

Reference: VSR (video only) 26.36 %.

**Findings.**

1. **Still no gated benefit at low SNR.** The winner alternates 4–4 across
   the eight levels; the mean Δ is +0.06 pt. The largest gap (static +0.89 at
   0 dB) is a single level, unreplicated.
2. **Eval noise is not seeded.** `AddNoise` draws a random offset into the
   noise file per utterance, so re-evaluating the same checkpoint changes
   noisy CERs: static 10 dB 10.79 → 10.48, 5 dB 15.73 → 15.77. Clean is
   bit-for-bit repeatable (3.13 / 3.52, gate 0.537), confirming the noise
   draw is the only eval-side randomness. At 10 dB the twin verdict *flipped*
   between July (gated ahead by 0.09) and October (static ahead by 0.25):
   gaps of ≲ 0.5 pt are not interpretable. Training-run variance (one seed
   per arm) is unmeasured and also affects clean.
3. **Fusion is worse than video alone below ~0 dB.** Both arms cross the VSR
   level (26.36 %) between 0 and −5 dB and plateau near 32 % at −10 dB: a
   ~6 pt "fallback gap" that neither fusion recovers.
4. **The gate detects but cannot act.** Its audio weight keeps falling with
   SNR but saturates near 0.35 (audio still enters at 2 × 0.35 = 0.7× scale).
   Likely causes, from the architecture: the gate sees the same inputs as the
   fusion MLP (no new information); scaling shrinks noisy features but does
   not remove them; the fusion MLP is the last stage before CTC and the
   decoder, so there is no video-only path around it; and training (babble,
   −5…20 dB, ~~audio always present~~) never rewarded relying on video alone.
   (Corrected 2026-10-24: the inherited train-time `AdaptiveTimeMask` zeroes
   up to 0.4 s per second of audio before `AddNoise`, so those spans become
   babble, or silence when the utterance is clean. Audio was present in every
   utterance, not in every frame.)
   The last point is a hypothesis; a forced-weight eval (pin w_a = 0 at
   −10 dB) would test it.

**Implications for follow-up work:** seed the eval noise per utterance ID so
both arms see identical noise, then report paired bootstrap intervals (**done
2026-10-23, §2.3**); a
reliability-gated *visual-only* path (cf. router-gated cross-attention,
arXiv 2508.18734) or modality dropout targets the fallback gap directly.

### 2.2 Single-modality references under the same sweep (2026-10-22)

ASR and VSR `model_avg_10.pth` checkpoints (`rohan_asr_3448`,
`rohan_vsr_3448`) evaluated under the same eight white-noise levels and eval
settings as §2.1 (`eval_sweep.py`, `white_16k.wav`, fixed dataset). CSVs:
`auto_avsr/exp/snr_sweep_rohan_{asr,vsr}_3448.csv`; combined plot (all four
branches): `auto_avsr/exp/snr_sweep_white_8lvl_all.png`; log:
`auto_avsr/exp/unimodal_sweep_8lvl.log`. AVSR columns are from §2.1.
**Superseded for reporting (2026-11-22):** unseeded noise; the same table on
one seed-0 evaluation is §2.5. The unseeded ASR CSV was renamed to
`snr_sweep_rohan_asr_3448_unseeded_2026-10-22.csv`; `snr_sweep_rohan_asr_3448.csv`
now holds the seeded run.

| SNR (white) | ASR | VSR | AVSR static | AVSR gated | static − best single | ASR → AVSR static (rel.) |
|---|---:|---:|---:|---:|---:|---:|
| clean | 3.87 | 26.36 | **3.13** | 3.52 | −0.74 | −19 % |
| 20 dB | 9.78 | 26.36 | 5.60 | **5.36** | −4.18 | −43 % |
| 15 dB | 15.99 | 26.36 | 7.91 | **7.37** | −8.08 | −51 % |
| 10 dB | 26.01 | 26.36 | **10.48** | 10.73 | −15.53 | −60 % |
| 5 dB | 43.15 | 26.36 | **15.77** | 16.14 | −10.59 | −63 % |
| 0 dB | 73.89 | 26.36 | **23.21** | 24.10 | −3.15 | −69 % |
| −5 dB | 91.36 | **26.36** | 30.08 | 29.94 | +3.72 | −67 % |
| −10 dB | 95.60 | **26.36** | 32.57 | 32.04 | +6.21 | −66 % |

"Best single" = min(ASR, VSR) at that level; negative = fusion beats both
single-modality systems.

**Findings.**

1. **VSR is noise-invariant, now measured.** It scores 26.36 % at all eight
   levels, bit-identical. This is expected: the eval noise is added to audio
   only, and the video-only dataset path never loads audio
   (`datamodule/av_dataset.py`). The VSR line is a fixed reference.
2. **ASR collapses, crossing VSR at ~10 dB.** 3.87 → 95.60 %. At 10 dB, ASR
   (26.01) and VSR (26.36) tie; below that, audio alone is worse than video
   alone.
3. **Fusion beats both modalities from clean to 0 dB.** The largest gain over
   the better single modality is at 10 dB (−15.5 pt), exactly where the two
   single-modality systems tie, the classic complementarity point. AVSR
   crosses the VSR line between 0 and −5 dB, about 10 dB lower than ASR does.
4. **Below 0 dB, fusion is worse than video alone (fallback gap).** At
   −10 dB the audio stream is nearly uninformative (ASR 95.6 %), yet AVSR
   static is 6.2 pt worse than VSR. The gate recovers only 0.5 pt of that
   (gated 32.04). A reliability-aware fusion should do no worse than the
   better single modality, and both arms fail this below 0 dB. This confirms
   §2.1 finding 3 against the paired VSR eval. The relative ASR→AVSR gain
   flattens at −5/−10 dB only because ASR is saturating near 100 %.
5. **ASR rows of §1 hold.** Clean is bit-identical (3.87). The noisy re-evals
   (10 dB 26.09 → 26.01, 5 dB 43.42 → 43.15) are within the unseeded-noise
   spread noted in §2.1.

### 2.3 Per-utterance twin sweep, seeded noise (2026-10-23)

Phase 2c, **weak form** (CLAUDE.md §5.1): utterance-level gate weight against
target SNR, plus paired bootstrap of the twin CER gap. Inference only, same two
frozen `model_avg_10.pth` checkpoints as §2.1 (static sha256 `f543646f…`, gated
`6f0291cb…`), `rohan_avsr_fixed`, 16 kHz, NoiseX-92 white (`white_16k.wav`,
held out from training), eight levels, `decode.noise_seed=0`. Static arm
evaluated with `fusion_gate_freeze=true` (its training setting), gated with
`false`; nothing else differs.

**What changed vs §2.1.** (1) Eval noise is seeded: the crop offset into the
noise file is a fixed function of (`noise_seed`, utterance ID), so both arms
see bit-identical noisy audio (verified by a SHA-1 of the model's audio input,
400/400 utterances at every level), and each utterance uses the **same crop at
every SNR** (only the scale changes). Training noise is untouched (still
random). (2) `eval_sweep_utt.py` logs one row per (arm, SNR, utterance) plus
per-frame traces for 8 utterances fixed before the run (length quantiles; list
in `configs/decode/default.yaml`). It wraps the unchanged `test_step`, so
aggregates come from the same code: clean CER and gate are **bit-identical** to
§2.1 (static 0.031336478888988495, gated 0.03524336591362953 / 0.5370424389839172).

Outputs: `auto_avsr/exp/per_utt_sweep/` — `<exp_name>/snr_<snr>.csv` (columns
`utt_id, n_frames, gate_w_audio_mean/std/min/max, edit_distance, ref_len,
audio_sha1`), `*_traces.json`, `*_meta.json` (checkpoint + noise hashes,
logged and row-summed aggregates, eval log dir), `summary.md`/`summary.json`
(all tables below + 132 integrity checks), plots `gate_vs_snr_per_utt.png`,
`gate_traces.png`, `delta_cer_bootstrap.png`; log `per_utt_sweep.log`.

To reproduce (PowerShell, from `auto_avsr\`, venv active; ~15 min/eval, ~4 h).
The script refuses to overwrite, so move `exp\per_utt_sweep` first:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$log = "exp\per_utt_sweep\per_utt_sweep.log"
$arms = @(@("rohan_avsr_3448_static", "true"), @("rohan_avsr_3448_gated", "false"))
foreach ($snr in 999999, 20, 15, 10, 5, 0, -5, -10) {
  foreach ($arm in $arms) {
    $exp = $arm[0]; $frz = $arm[1]
    "=== $(Get-Date -Format s) $exp snr=$snr ===" | Out-File -Append -Encoding utf8 $log
    python eval_sweep_utt.py +experiment=rohan_avsr_fixed exp_dir=exp exp_name=$exp `
      pretrained_model_path=exp/$exp/model_avg_10.pth transfer_frontend=false `
      model.audiovisual_backbone.fusion_gate_freeze=$frz `
      +data.num_workers=2 decode.snr_target=$snr decode.noise_seed=0 `
      decode.noise_filename=../noise_datasets/white_16k.wav *>> $log
    "=== exit $LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
  }
}
python analyze_per_utt_sweep.py --dir exp/per_utt_sweep
```

**Integrity (all passed, `summary.md`).** 400 utterances per run; static arm
exactly 0.5 at every frame of every utterance (rows and traces); identical
audio across arms; noise applied at every finite level; rows sum exactly to the
logged totals; eval `hparams.yaml` of the two arms differ only in `exp_name`,
`pretrained_model_path`, `fusion_gate_freeze`, and across levels only in
`snr_target`.

**CER, seeded noise.** Δ = gated − static (pt); 95 % CI from a paired
bootstrap over utterances (B = 10,000, same resample for both arms).

| SNR (white) | AVSR static | AVSR gated | Δ | 95 % CI | utts gated better / worse / tie | gate_w_audio (gated) |
|---|---:|---:|---:|---|---|---:|
| clean | **3.13** | 3.52 | +0.39 | [+0.09, +0.69] | 61 / 89 / 250 | 0.537 |
| 20 dB | 5.46 | 5.36 | −0.10 | [−0.52, +0.34] | 117 / 95 / 188 | 0.538 |
| 15 dB | 8.00 | **7.24** | −0.77 | [−1.25, −0.30] | 151 / 107 / 142 | 0.522 |
| 10 dB | 10.64 | 10.40 | −0.24 | [−0.76, +0.29] | 146 / 137 / 117 | 0.489 |
| 5 dB | **15.40** | 16.30 | +0.90 | [+0.25, +1.55] | 140 / 176 / 84 | 0.443 |
| 0 dB | **23.19** | 24.11 | +0.92 | [+0.08, +1.73] | 153 / 191 / 56 | 0.392 |
| −5 dB | 30.11 | 30.13 | +0.02 | [−0.73, +0.78] | 153 / 147 / 100 | 0.359 |
| −10 dB | 32.85 | 32.21 | −0.64 | [−1.44, +0.15] | 172 / 147 / 81 | 0.346 |

Bold = the CI excludes 0. Eval logs: static `lightning_logs/version_54, 56, …, 68`,
gated `version_55, 57, …, 69` (clean → −10 dB).

**Gate vs target SNR (gated arm; utterance-mean audio weight over 400 utterances).**

| SNR | mean | sd between utts | p5–p95 | median within-utt sd |
|---|---:|---:|---|---:|
| clean | 0.539 | 0.020 | 0.509–0.571 | 0.123 |
| 20 dB | 0.539 | 0.020 | 0.507–0.571 | 0.094 |
| 15 dB | 0.523 | 0.020 | 0.491–0.555 | 0.091 |
| 10 dB | 0.490 | 0.018 | 0.462–0.519 | 0.089 |
| 5 dB | 0.443 | 0.016 | 0.417–0.472 | 0.077 |
| 0 dB | 0.392 | 0.014 | 0.369–0.415 | 0.058 |
| −5 dB | 0.358 | 0.012 | 0.340–0.378 | 0.052 |
| −10 dB | 0.345 | 0.011 | 0.328–0.364 | 0.054 |

**Findings.**

1. **Twin CER: still no consistent gated benefit.** With identical noise and
   paired intervals, four of eight gaps exclude zero, in both directions:
   static is better clean (+0.39), at 5 dB (+0.90) and 0 dB (+0.92); gated is
   better at 15 dB (−0.77). The other four include zero. These signs agree
   with every earlier unseeded eval of the same level (5 dB: July +0.55 and
   October +0.37; 0 dB: October +0.89; 15 dB: October −0.54), so they are
   probably not artefacts of this one noise draw. The 10 dB sign has now
   flipped three times (July −0.09, October +0.25, now −0.24; CI spans 0). The intervals cover test-utterance sampling for one
   noise draw and one training seed per arm only. Neither noise-draw variance
   (the seeded aggregates moved up to 0.4 pt vs §2.1, e.g. static 5 dB 15.77 →
   15.40) nor training-seed variance is included, so the true uncertainty is
   wider. With eight levels, about one CI would exclude zero by chance at 95 %.
2. **Weak form: the utterance-level gate weight is ordered by target SNR.**
   For **every** one of the 400 utterances, the mean audio weight is strictly
   higher at the higher SNR of each adjacent pair from −10 to 20 dB (100 % of
   utterances, all six pairs). This is a paired comparison under the same-crop
   design, so only the noise scale differs within an utterance. The level
   explains 95.4 % of the variance of utterance means (η²); per-utterance
   Spearman ρ across the 8 levels has median 0.976, min 0.929. Separation
   *across* utterances (unpaired AUC) is high in the middle (−5↔0: 0.97,
   0↔5: 0.99, 5↔10: 0.97) and weak at the ends (−10↔−5: 0.79, 15↔20: 0.72).
   20 dB and clean are indistinguishable (paired 46 %, AUC 0.50): the response
   saturates above ~20 dB and flattens below −5 dB. Pooled gate means match
   §2.1 to three decimals; white noise is stationary, so the noise draw barely
   moves them.
3. **The gate varies within utterances, more than between them.** The median
   per-utterance sd of the per-frame weight (0.05–0.12) is 4–6× the
   between-utterance sd of the means (0.01–0.02) at every level. It is
   largest on clean speech (0.12; trace ranges ≈ 0.32–0.80) and shrinks as SNR falls (0.05 at
   −10 dB, where the weight stays low throughout). In the traces
   (`gate_traces.png`), some stretches of each utterance converge to
   ≈ 0.40–0.45 at every SNR, while other stretches fan out by SNR. **Not
   verified:** these may be pauses or non-speech frames versus speech, but no
   speech-activity or segmental-SNR reference was computed. (**Verified
   2026-10-23, §2.4 Part A:** they are pauses. The across-level sd is
   0.03–0.05 in non-speech vs 0.12–0.14 in speech frames.)
4. **Scope.** This is the weak form only: one stationary noise type at a
   fixed target SNR per utterance. It shows that the utterance-mean weight
   tracks the utterance's noise level; it does **not** validate a per-frame
   reliability interpretation. Finding 3 shows the per-frame weight moves for
   reasons the target SNR does not explain. The strong form (per-frame weight
   against segmental SNR, or against a known per-frame corruption mask)
   remains open. (**Done 2026-10-23, §2.4: FAIL under the pre-registered
   rule.** Finding 3's converging stretches are pauses, §2.4 Part A.)

### 2.4 Strong-form gate test: speech activity and chunk-wise corruption (2026-10-23)

Phase 2c, **strong form** (CLAUDE.md §5.2). Inference only, with the same two
frozen `model_avg_10.pth` checkpoints as §2.3 (static sha256 `f543646f…`,
gated `6f0291cb…`). `rohan_asr_3448` and `rohan_vsr_3448` `model_avg_10.pth`
serve as single-modality references. Every corruption setting, mask rule,
threshold and analysis choice was committed before the first real run
(`dba2502`). All Part B runs ran at `4f0c3eb` with a clean tree. The full
pre-registration is in the REPRODUCTION_PLAN.md strong-form entry.

**Verdict (pre-registered rule): FAIL.** The per-frame gate weight is **not**
validated as a reliability indicator. As CLAUDE.md §5.2 prescribes, the gate
is reported as reliability-sensitive at the utterance level only (§2.3).

The rule failed in two places. (1) The placebo control is not ≈ 0 for either
measure: random masks with no corruption already give an inside-vs-outside
difference. (2) For video, only 65 % of utterances have the expected sign
(the rule needs ≥ 75 %). The audio measure meets the CI and sign criteria and
fails on the placebo only.

A post-hoc check (below, not part of the verdict) traces the placebo offset to
chunk placement versus utterance-edge silence. The placebo-corrected and
chunk-locked readouts (descriptive, pre-registered outputs) show a local
response of the per-frame weight to corruption. They were not the decision
rule and do not overturn it.

#### Part A: speech activity and segmental SNR on the §2.3 traces (no GPU)

The 8 §2.3 trace utterances, gated arm, all 8 levels (`analyze_gate_partA.py`).
Each model input was rebuilt from (`noise_seed` 0, utterance ID) through
`AudioTransform`/`AddNoise` and matches the logged `audio_sha1` in 128/128
cases (8 utterances × 8 levels × 2 arms). Frame length equals video frames
equals label length for every utterance. The static traces are exactly 0.5.

- **VAD:** on clean audio, a frame is speech iff its energy ≥ utterance max − 30 dB. The threshold was fixed before looking; −20 and −40 dB are sensitivity checks only.
- **Segmental SNR:** computed per 640-sample frame from the noise actually added.
- **Outputs:** `auto_avsr/exp/per_utt_sweep/partA_summary.md`/`.json`, `partA_frames.csv`, `partA_traces.png`.

| SNR (white) | median w, non-speech | median w, speech | speech − non-speech (median; > 0 in) | Spearman ρ(w, segmental SNR), median [min, max] |
|---|---:|---:|---|---|
| clean | 0.443 | 0.639 | +0.194 (8/8) | +0.709 [+0.605, +0.734] ⁽¹⁾ |
| 20 dB | 0.471 | 0.610 | +0.131 (8/8) | +0.657 [+0.575, +0.721] |
| 15 dB | 0.464 | 0.589 | +0.120 (8/8) | +0.604 [+0.562, +0.702] |
| 10 dB | 0.445 | 0.549 | +0.096 (8/8) | +0.545 [+0.462, +0.659] |
| 5 dB | 0.423 | 0.474 | +0.043 (8/8) | +0.292 [+0.153, +0.546] |
| 0 dB | 0.404 | 0.389 | −0.017 (2/8) | −0.241 [−0.556, +0.038] |
| −5 dB | 0.393 | 0.333 | −0.061 (0/8) | −0.627 [−0.695, −0.517] |
| −10 dB | 0.389 | 0.307 | −0.081 (0/8) | −0.733 [−0.795, −0.613] |

⁽¹⁾ Clean has no noise, so this is ρ against frame speech energy.

**Findings (Part A).**

1. **The converging stretches of §2.3 finding 3 are pauses.** Take each
   frame's weight and compute its sd across the 8 levels. That sd is
   0.115–0.136 in speech frames and 0.026–0.045 in non-speech frames, per
   utterance. The per-utterance AUC (sd higher in speech) is 0.93–0.98.
   Non-speech weight stays within 0.38–0.49 at every level.
2. **In speech, the weight follows the utterance's noise level, in both
   directions.** Speech-frame weight runs from 0.31 (−10 dB) to 0.64 (clean).
   The speech − non-speech difference changes sign between 0 and 5 dB. This
   holds at all three VAD thresholds (−20/−30/−40 dB: −0.077/−0.081/−0.080 at
   −10 dB, +0.174/+0.194/+0.173 clean).
3. **The per-frame weight does not track segmental SNR monotonically.** At
   ≤ 0 dB the correlation is negative: within an utterance, speech frames have
   the higher segmental SNR but get the *lower* audio weight. Descriptively,
   the weight behaves like speech activity × utterance noise level. In pauses
   it sits near 0.4; in speech it moves up or down with the noise level.
4. **Scope (as pre-registered).** Under stationary white noise, segmental SNR
   is driven by speech energy, so it is confounded with speech activity.
   Part A cannot separate reliability from speech activity.

#### Part B: chunk-wise corruption with known per-frame masks

`decode.chunk_condition` adds seeded, eval-only corruption in the test
transforms. Draws are a function of (`noise_seed` 0, utterance ID, stream)
only. With the flag off, the pipelines are bit-identical to HEAD, including
RNG consumption.

- **Chunks:** per stream, 1–3 chunks of 10–25 frames (0.4–1.0 s) with a uniform start.
- **Audio:** NoiseX-92 white (`white_16k.wav`) at −5 dB relative to the whole clean utterance, added inside the chunks only, before `_instance_layer_norm`.
- **Video:** on the 88×88 mouth crop, each chunk is either Gaussian blur (σ = 4, kernel 25) or an occluder (p = ½ each).
  - The occluder is an object from the eval half of the NatOcc COCO set, 35×35 px.
  - It sits at the centre (42, 36) ± (20, 10) px, fixed for the whole chunk.
- **Eval-only from now on:** white noise, blur and the eval-half occluders.
- **Analysis:** boundary exclusion k = 2, the primary reading.
- **Coverage:** audio and video each corrupt 20 % of frames on average (0.207 / 0.200).
  - Frame categories: audio-only 15.8 %, video-only 15.0 %, both 4.0 %, neither 65.2 %.
  - The two streams overlap in 223/400 utterances.
  - Video-corrupted frames: 6,907 occluded, 6,391 blurred.

Runs:

- AVSR static and gated × {placebo, audio_chunks, video_chunks, both_chunks}.
- ASR × {placebo, audio_chunks}.
- VSR × {placebo, video_chunks}.
- Placebo draws and logs the both_chunks masks but corrupts nothing.

Outputs are in `auto_avsr/exp/chunk_sweep/`:

- Per run, `<exp_name>/<condition>/`: rows CSV, `frames.npz` (per-frame `gate_w_audio` and both masks for all 400 utterances) and `meta.json`.
- `summary.md`/`summary.json`: all tables below and 198 integrity checks.
- Plots: `gate_chunk_measures.png`, `gate_chunk_locked.png`, `gate_chunk_traces.png`.
- Log: `chunk_sweep.log`.

To reproduce, use the commands in the REPRODUCTION_PLAN.md strong-form
entry (~3 h).

**Integrity (all 198 passed).**

- All 12 runs used the same masks.
- The static arm reads exactly 0.5 at every frame in all four conditions.
- The twins saw bit-identical audio and video inputs (SHA-1, 400/400) in every condition.
- Corruption is applied only where the condition says.
- VSR video equals AVSR video.
- Placebo is bit-identical to the §2.3 clean run (inputs, edits, CER 0.031336478888988495 / 0.03524336591362953, gate 0.5 / 0.5370424389839172).
- ASR/VSR placebo equals §2.2 clean (3.87 / 26.36).
- Eval `hparams.yaml` of the twins differ only in `exp_name`, `pretrained_model_path` and `fusion_gate_freeze`; across conditions they differ only in `chunk_condition`.
- Every run used the same git HEAD with `dirty == false`.

**Gate response (gated arm).**

- **Measures:** dA = mean w in audio-only-corrupted frames − mean w in
  uncorrupted ("neither") frames, per utterance; expected < 0. dV = the same
  for video-only frames; expected > 0.
- **Statistics:** median [95 % bootstrap CI, B = 10,000]. "Share" is the
  share of utterances with the expected sign. AUC is the pooled frame AUC in
  the expected direction (0.5 = none).
- **Placebo:** the placebo run read with the same masks.
- **Corrected:** the per-utterance difference-in-differences against the
  placebo (same utterance, same frames), so effects present in both runs
  cancel.

| condition | measure | k | run: median [CI] | share | AUC | placebo: median [CI] | share | corrected: median [CI] | share |
|---|---|---:|---|---:|---:|---|---:|---|---:|
| audio_chunks | dA | 2 | **−0.078** [−0.082, −0.072] | 95 % | 0.675 | +0.037 [+0.024, +0.051] | 36 % | −0.115 [−0.131, −0.104] | 82 % |
| audio_chunks | dA | 0 | −0.072 [−0.075, −0.066] | 96 % | 0.662 | +0.030 [+0.023, +0.042] | 36 % | −0.104 [−0.114, −0.091] | 83 % |
| video_chunks | dV | 2 | **+0.058** [+0.042, +0.073] | 65 % | 0.604 | +0.029 [+0.013, +0.039] | 57 % | +0.027 [+0.024, +0.030] | 93 % |
| video_chunks | dV | 0 | +0.051 [+0.033, +0.064] | 65 % | 0.596 | +0.022 [+0.009, +0.036] | 57 % | +0.024 [+0.022, +0.027] | 93 % |
| both_chunks | dA | 2 | −0.069 [−0.075, −0.064] | 89 % | 0.658 | +0.051 [+0.036, +0.061] | 36 % | −0.118 [−0.134, −0.103] | 79 % |
| both_chunks | dV | 2 | +0.053 [+0.031, +0.075] | 65 % | 0.597 | +0.028 [+0.003, +0.045] | 56 % | +0.027 [+0.023, +0.030] | 86 % |

Bold = the two decision measures. **Rule (k = 2).** Each decision measure
must meet three criteria:

- Its CI excludes 0 on the expected side.
- At least 75 % of utterances have the expected sign.
- The placebo is ≈ 0: its CI includes 0, or |placebo median| ≤ 0.2 × |run median|.

How each measure scored:

- **dA** passes the first two criteria. It fails the third: the placebo is
  +0.037 with a CI excluding 0, and 0.037 > 0.2 × 0.078 = 0.016.
- **dV** passes the CI criterion but fails the share criterion (65 %) and the
  placebo criterion (+0.029, CI excluding 0).

Per-utterance n at k = 2: 400 (audio_chunks, video_chunks), 388 / 379
(both_chunks dA / dV). The k = 0 rows for both_chunks are in `summary.md`.

**Why the placebo is not ≈ 0 (POST HOC, exploratory; not pre-registered, not
part of the verdict).** `posthoc_chunk_placebo.py` reads the gated placebo
frames. Uniform chunk starts rarely cover the first and last ~10 frames of an
utterance, which are mostly leading and trailing silence, where the clean gate
weight is low (Part A).

| distance from the nearest utterance edge | 0–4 frames | 5–9 | 10–24 | ≥ 25 |
|---|---:|---:|---:|---:|
| median w (gated placebo = clean input) | 0.409 | 0.398 | 0.478 | 0.581 |
| P(frame inside any mask) | 0.094 | 0.209 | 0.364 | 0.404 |

The uncorrupted ("neither") frames are therefore enriched with low-weight
silence, and w(chunk) − w(neither) > 0 without any corruption. Restricting to
frames ≥ 25 from both edges (four-category reading, k = 0) shrinks the
placebo:

- dA: +0.045 → +0.011.
- dV: +0.027 → +0.006.

The corrupted runs then read dA −0.111 (audio_chunks) and dV +0.038
(video_chunks). The residual placebo offset (~+0.01) is unexplained; pauses
inside the utterance are a plausible but untested cause.

**Descriptive readouts (pre-registered outputs, not the decision rule).**

1. **Chunk-locked response** (`gate_chunk_locked.png`; mean w(condition) −
   w(placebo) on the same frames, aligned to the chunk onset or offset).
   - Audio chunks:
     - The weight starts falling ~2 frames before onset (−0.025 at t = −2).
     - It reaches −0.105 by frame +3 and holds at −0.10 to −0.12 through the chunk.
     - It recovers within ~3 frames after the offset.
     - A residual of ≈ −0.02 remains outside the chunks: an utterance-wide shift on top of the local response.
   - Video chunks: the weight rises to a plateau of +0.03 over ~5 frames, with a residual of ≈ +0.003 outside.
   - The 1–3-frame spill at each edge matches the encoders' context mixing. The pre-registered k = 2 exclusion is about the right width.
2. **The audio response is ~4× the video response** (corrected −0.115 vs
   +0.027). The two corruptions are not matched in severity: chunk corruption
   costs ASR +30 pt (3.87 → 34.00) and VSR +10 pt (26.36 → 36.50). The ratio
   says nothing about the gate's relative sensitivity at equal damage.
3. **Both streams corrupted** (both_chunks, frames in both masks, k = 2): the
   both − neither difference is −0.048 [−0.058, −0.039] (placebo +0.071). The
   gate moves toward video, so the audio corruption dominates.
4. **By video type** (video_chunks, k = 2): blur +0.084 [+0.055, +0.112]
   (placebo +0.039), occlusion +0.054 [+0.026, +0.072] (placebo +0.037).
5. **Traces** (`gate_chunk_traces.png`, the 8 §2.3 trace utterances).
   - In speech, the response appears as a step inside the chunk.
   - In pauses (w ≈ 0.35–0.45), neither corruption moves the weight visibly. Examples: the ROHAN4600_3191 video chunk at 3.8–4.5 s and the ROHAN4600_4174 audio chunk at 0.1–0.5 s.
   - This was seen in 8 utterances and not quantified. It is consistent with Part A.

**CER (%).** Δ in pt, with a paired bootstrap 95 % CI over utterances
(B = 10,000, one resample shared by all rows). ASR and VSR each ran under
the same corruption of their own stream; the condition used is in
parentheses. "Best single" = the better of those two.

| condition | AVSR static | AVSR gated | gated − static [CI] | gated better / worse / tie | ASR | VSR | static − best single [CI] | gated − best single [CI] |
|---|---:|---:|---|---|---:|---:|---|---|
| placebo (clean) | 3.13 | 3.52 | +0.39 [+0.10, +0.69] | 61 / 89 / 250 | 3.87 (placebo) | 26.36 (placebo) | −0.74 [−1.14, −0.36] vs ASR | −0.35 [−0.80, +0.08] |
| audio_chunks | **11.69** | 12.57 | +0.88 [+0.33, +1.45] | 123 / 161 / 116 | 34.00 (audio_chunks) | 26.36 (placebo) | −14.67 [−15.76, −13.60] vs VSR | −13.79 [−14.89, −12.69] |
| video_chunks | 3.60 | 4.00 | +0.41 [+0.07, +0.75] | 67 / 92 / 241 | 3.87 (placebo) | 36.50 (video_chunks) | −0.28 [−0.68, +0.11] vs ASR | +0.13 [−0.33, +0.59] |
| both_chunks | **13.60** | 14.55 | +0.95 [+0.35, +1.57] | 124 / 167 / 109 | 34.00 (audio_chunks) | 36.50 (video_chunks) | −20.40 [−21.69, −19.12] vs ASR | −19.44 [−20.77, −18.15] |

Bold = better arm with |Δ| ≥ 0.5 pt and a CI excluding 0. The placebo row
reproduces the §2.3 clean result bit for bit. Eval logs
(`auto_avsr/lightning_logs/`):

- AVSR static: version_70 / 72 / 74 / 76 (placebo, audio, video, both).
- AVSR gated: version_71 / 73 / 75 / 77.
- ASR: version_78 / 79 (placebo, audio).
- VSR: version_80 / 81 (placebo, video).

**Findings (Part B CER).**

1. **Under chunk-wise audio corruption, the gated arm is worse.** Chunk-wise
   corruption is the non-stationary case that per-frame gating was meant to
   exploit (§2, future work).
   - Static is better by +0.88 pt [+0.33, +1.45] (audio_chunks) and +0.95 pt [+0.35, +1.57] (both_chunks). Both gaps exceed 0.5 pt with CIs excluding 0.
   - The video_chunks (+0.41) and clean (+0.39) gaps are below 0.5 pt and are not called, even though their CIs exclude 0 (CLAUDE.md §8).
   - (Annotated 2026-10-24, from the POST HOC interaction block below.) The level gap holds, but a corruption-specific harm beyond the clean offset is not established: net of the +0.39 pt clean gap, the interaction is +0.49 (audio_chunks) and +0.56 (both_chunks), with CIs spanning 0, and +0.02 (video_chunks). See CLAUDE.md §8, the 0.5 pt rule.
   - The intervals cover test-utterance sampling only. There is one training seed per arm, and ~~neither arm saw chunk-wise corruption in training (babble, one SNR per utterance)~~ neither arm saw *this* corruption (white noise, blur, occlusion) in training. Both did see chunk-wise, per-stream zeroing from the inherited `AdaptiveTimeMask`, plus babble at one SNR per utterance. (Corrected 2026-10-24: the train transforms in `datamodule/transforms.py` apply `AdaptiveTimeMask` to both streams independently.)
2. **No arm is worse than the better single modality in any condition.**
   - Fusion beats it by 14–20 pt under audio and both-stream corruption.
   - Under video corruption, both arms tie clean ASR (CIs span 0).
3. **Video chunks cost fusion ~0.5 pt** (static 3.13 → 3.60, gated 3.52 →
   4.00), although they cost VSR 10 pt. **Audio chunks cost fusion
   8.6–9.1 pt** (static 3.13 → 11.69, gated 3.52 → 12.57).

**Is the gated arm worse because of the corruption? (POST HOC, exploratory;
not pre-registered, not part of any verdict; added 2026-10-24.)** The raw
twin gaps above include the gated arm's clean offset (+0.39 pt).
`posthoc_cer_interaction.py` subtracts it per condition:
I(c) = [gated − static](c) − [gated − static](placebo), in CER pt, with
CER = Σ edits / Σ ref_len. The paired bootstrap uses B = 10,000 utterance
resamples from `np.random.default_rng(0)`, with one resample shared by all
arms and conditions. It reads only the twins' `rows.csv` (n = 400).

| condition | gated − static | interaction I(c) [95 % CI] |
|---|---:|---|
| placebo (clean) | +0.39 [+0.09, +0.69] | (reference) |
| audio_chunks | +0.88 | +0.49 [−0.09, +1.08] |
| video_chunks | +0.41 | +0.02 [−0.30, +0.33] |
| both_chunks | +0.95 | +0.56 [−0.08, +1.21] |

- No interaction has a CI excluding 0. The two audio-bearing conditions sit at about 0.5 pt but are not established.
- The CI covers test-utterance sampling only, not training-seed variance.
- The clean-gap CI differs from the main table in the second decimal (+0.09 vs +0.10) because the bootstrap seed differs: `rng(0)` here, `BOOTSTRAP_SEED + 1` in `analyze_chunk_sweep.py`.
- Output: `auto_avsr/exp/chunk_sweep/posthoc_cer_interaction.md`.
- Command (from `auto_avsr\`, CPU only): `python posthoc_cer_interaction.py --dir exp/chunk_sweep`.

**Scope of claims.**

- **What this test supports:** an utterance-level reliability interpretation of the gate (§2.3).
- **What it does not support:** a per-frame one.
- **Why it failed:** the control failed, and for video so did the consistency criterion. The per-frame weight does change locally where corruption is applied (descriptive readouts 1–5), but the pre-registered test cannot certify that. Per CLAUDE.md §5.2 it is not re-scored with a different rule.
- **What happens next:** CLAUDE.md requires the test to be repeated unchanged after chunk-wise training augmentation, and this result is that run's pre-augmentation baseline.
- **Open caveat for the repeat:** the placebo offset comes from mask placement against the clean gate's speech/pause pattern, so it is expected to recur in the repeat regardless of what the gate learns. ~~Whether to amend the rule before that run is an open decision. Nothing has been changed.~~ (Decided 2026-12-18: for the repeat only, the placebo-corrected measure is primary and the as-registered rule is reported beside it; CLAUDE.md §5.2 amendment, `analyze_chunk_sweep_amended.py`. The verdict above is unchanged: FAIL.)
- **The video response is not generalisation to an unseen corruption family** (added 2026-10-24). The train-time `AdaptiveTimeMask(10, 25)` zeroes up to 10 of every 25 video frames before `Normalize`, so blanked video frames are a training analogue of chunk corruption. dV therefore cannot be read as the gate generalising to a new kind of corruption. The eval types (white noise, blur, eval-half occluders) are still disjoint from time masking, so CLAUDE.md §4 holds.

**Divergences from CLAUDE.md §5.2 (all recorded in the plan entry before
the runs).**

- ASR/VSR placebo runs were added, as clean per-utterance single-modality references.
- The dirty-tree check ignores untracked eval logs under `auto_avsr/lightning_logs/`, because each run writes one.
- ASR receives raw-length audio, while AVSR audio is cut to 640 × video frames before the transform. The seeded `AddNoise` crop offset and reference power depend on length, so ASR gets the same noise file, SNR rule and chunk spans but a different noise realisation inside the chunks. This is a near-identical input, not a bit-identical one.
- "Holds clearly" and "placebo ≈ 0" were made operational as the rule above.
- The occluder split is by image, not by category: the two halves share COCO categories. (Decided 2026-12-18: kept, as a documented limitation.) 15 category names occur in both halves, and 52 of the 64 eval occluders belong to one of them. No image is shared, but after training on the train half, robustness to the eval occluders is robustness to unseen *images*, not to unseen *object categories*.

### 2.5 One seeded evaluation for every row (2026-11-22)

**Why.** §1, §2.1 and §2.2 come from unseeded evals: each run drew its own
noise crop, so their static and gated columns were scored on different noise,
and the same condition carried up to three numbers (e.g. static 10 dB: 10.79
in §1, 10.48 in §2.1, 10.64 in §2.3). This section puts every row on the
**same fixed-seed evaluation** (`decode.noise_seed=0`). It supersedes the noisy
rows of §1 and the absolute columns of §2.1/§2.2 for reporting; those tables
are kept as the record of the earlier runs.

**What was run.** Only the ASR arm is new: inference only, `rohan_asr_3448`
`model_avg_10.pth` (sha256 `24f147ad…`), `eval_sweep.py`,
`+experiment=rohan_asr_fixed`, 16 kHz, NoiseX-92 white (`white_16k.wav`),
`decode.noise_seed=0`, eight levels. Eval logs `lightning_logs/version_82–89`
(clean → −10 dB); all exit 0; logged `hparams.yaml` checked: checkpoint, fixed
dataset root, `noise_seed: 0`, noise file and `snr_target` as intended, runs
differ only in `snr_target`. CSV `auto_avsr/exp/snr_sweep_rohan_asr_3448.csv`
(the 2026-10-22 unseeded CSV was renamed to
`snr_sweep_rohan_asr_3448_unseeded_2026-10-22.csv`); log
`auto_avsr/exp/asr_seeded_sweep_8lvl.log`. Static and gated are the §2.3 runs
(seed 0, version_54–69), not re-run: the seeded eval is deterministic, so a
re-run would reproduce them. VSR receives no audio, so it is unchanged.
**Sanity check:** ASR clean reproduces the unseeded value bit-for-bit
(0.0387432835996151).

**Input identity.** Static and gated see bit-identical noisy audio (§2.3,
SHA-1 per utterance). ASR gets the same noise file, seed and SNR rule but raw-
length audio, while AVSR audio is cut to 640 × video frames first; the crop
offset and reference power depend on length, so ASR's noise realisation
differs slightly (near-identical, not bit-identical; same caveat as §2.4).

| SNR (white) | ASR | VSR | AVSR static | AVSR gated | Δ gated − static ⁽ᵃ⁾ | 95 % CI ⁽ᵃ⁾ | gate_w_audio (gated) ⁽ᵇ⁾ | ASR (unseeded, §2.2) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| clean | 3.87 | 26.36 | 3.13 | 3.52 | +0.39 | [+0.09, +0.69] | 0.537 | 3.87 |
| 20 dB | 9.76 | 26.36 | 5.46 | 5.36 | −0.10 | [−0.52, +0.34] | 0.538 | 9.78 |
| 15 dB | 15.98 | 26.36 | 8.00 | 7.24 | −0.77 | [−1.25, −0.30] | 0.522 | 15.99 |
| 10 dB | 26.14 | 26.36 | 10.64 | 10.40 | −0.24 | [−0.76, +0.29] | 0.489 | 26.01 |
| 5 dB | 43.22 | 26.36 | 15.40 | 16.30 | +0.90 | [+0.25, +1.55] | 0.443 | 43.15 |
| 0 dB | 73.81 | 26.36 | 23.19 | 24.11 | +0.92 | [+0.08, +1.73] | 0.392 | 73.89 |
| −5 dB | 91.07 | 26.36 | 30.11 | 30.13 | +0.02 | [−0.73, +0.78] | 0.359 | 91.36 |
| −10 dB | 95.49 | 26.36 | 32.85 | 32.21 | −0.64 | [−1.44, +0.15] | 0.346 | 95.60 |

⁽ᵃ⁾ From §2.3 (paired bootstrap over utterances, B = 10,000). Δ is computed
from unrounded CERs, so at 15 dB it reads −0.77 while the rounded columns
give 7.24 − 8.00 = −0.76 (exact −0.765).
⁽ᵇ⁾ Logged frame-weighted mean over the test set (as in §2.1), not the
utterance mean of the §2.3 gate table (0.539, 0.539, 0.523, …).

**Reproduction rows on the seeded eval** (replace §1's noisy rows when
reporting): ASR white 10 dB **26.14** (paper 26.02), 5 dB **43.22** (paper
40.13); AVSR static white 10 dB **10.64** (paper 11.95), 5 dB **15.40**
(paper 16.11). Clean rows unchanged (ASR 3.87, VSR 26.36, AVSR static 3.13).
Relative ASR → AVSR static gains: clean −19 %, 10 dB −59 %, 5 dB −64 % (same
as §1 after rounding); 10 → 5 dB degradation AVSR +4.8 pt vs ASR +17.1 pt.

**Findings.**

1. **ASR moved by at most 0.28 pt** (−5 dB: 91.36 → 91.07) between the
   unseeded and seeded draws; at 10 dB +0.14 (26.01 → 26.14). None of the
   §2.2 findings change: ASR still crosses VSR at ~10 dB (26.14 vs 26.36),
   fusion still beats both single modalities from clean to 0 dB (static −
   best single: −0.74, −4.30, −7.98, −15.51, −10.96, −3.17), and below 0 dB
   static is still worse than VSR (+3.75 at −5 dB, +6.49 at −10 dB; gated
   +3.77 / +5.85).
2. **Every row now comes from one evaluation**, and every Δ equals the
   difference of its two columns (up to the 15 dB rounding note). Twin-gap
   interpretation is unchanged from §2.3 finding 1: no consistent gated
   benefit; clean +0.39 is below the 0.5 pt threshold and is not called a
   static win despite its CI excluding 0.
3. **Scope.** One noise seed and one training seed per arm. The CI covers
   utterance sampling (each utterance has its own noise crop, so it absorbs
   much of the noise-draw variation) but not training-seed variance.

### 2.6 Forced-weight test (2026-12-24)

**Question** (CLAUDE.md §5.3, pre-registered in `212a7df`; readings
corrected and variant M approved in `71e4704`, both before any run): at
−10 dB white noise, does CER improve when audio is removed from fusion?

**What was run.** Inference only, on the §2.3 twins `model_avg_10.pth`,
unchanged (static sha256 `f543646f…`, gated `6f0291cb…`). The models were
loaded with `+experiment=rohan_avsr_fixed`, so the dataset root is
`rohan_preprocessed_fixed`. Noise is NoiseX-92 white (`white_16k.wav`, sha256
`b031f778…`) with `decode.noise_seed=0`. A forward hook in
`eval_forced_weight.py` replaces the gate output with constant weights
(w_video, w_audio), and `E2E.fuse` then scales each stream by 2·w. No model
code changed.

- **Variant A** is (0.5, 0): audio removed, video at the 1× scale the static
  arm was trained on. This is the primary variant.
- **Variant B** is (1.0, 0), the gate's own extreme, with video at 2×. Gated
  arm only.
- **Variant M** is (0.5, 0.5), with the audio encoder output replaced by its
  per-dimension mean over the clean ROHAN train split (3,800 utterances,
  636,701 frames). Each arm uses a mean computed with its own encoder, by
  `compute_audio_feat_mean.py`.

All runs used a clean tree at `33e6e5f` and exited with code 0. Every logged
`hparams.yaml` and `_meta.json` was checked against the run table:
checkpoint, dataset root, `snr_target`, noise file and seed, `force_gate`,
variant, gate freeze and mean path. Across all 158 hparams keys, the six runs
differ only in the intended keys. The analysis is
`analyze_forced_weight.py`, committed before the runs, and all 120 of its
integrity checks passed. Outputs are in `auto_avsr/exp/forced_weight/`
(`summary.md`, `summary.json`, per-run CSV, traces and meta files, and
`forced_weight.log`).

**Result.** Each run is compared with the same arm's §2.3 run at −10 dB
(static 32.85 %, gated 32.21 %). Δ = forced − reference, in CER points. The CI
is a 95 % paired bootstrap over the 400 test utterances (B = 10,000, rng(0),
CER as summed edits over summed reference length). Δ is the full-sample
difference, and the bootstrap median is given beside it.

| run | arm | variant (w_v, w_a) | SNR | eval log | forced CER | ref. CER | Δ [95 % CI] | boot. median | utts better / worse / tie | verdict | gap to VSR closed ⁽ᵃ⁾ |
|---|---|---|---|---|---:|---:|---|---:|---|---|---:|
| R1 | static | A (0.5, 0) | −10 dB | version_90 | 65.58 | 32.85 | +32.73 [+30.21, +35.41] | +32.70 | 4 / 389 / 7 | **worse** | −504 % |
| R2 | gated | A (0.5, 0) | −10 dB | version_91 | 34.41 | 32.21 | +2.21 [+1.41, +3.01] | +2.21 | 128 / 197 / 75 | **worse** | −38 % |
| R3 | gated | B (1.0, 0) | −10 dB | version_92 | 32.22 | 32.21 | +0.02 [−0.57, +0.61] | +0.02 | 136 / 155 / 109 | no clear change | −0 % |
| R4 | gated | A (0.5, 0) | clean | version_93 | 34.41 | (32.21) | identical to R2 | — | — | identity check: **pass** | — |
| R5 | static | M (0.5, 0.5) | −10 dB | version_94 | 33.71 | 32.85 | +0.85 [+0.26, +1.46] | +0.86 | 140 / 167 / 93 | **worse** | −13 % |
| R6 | gated | M (0.5, 0.5) | −10 dB | version_95 | 34.48 | 32.21 | +2.27 [+1.65, +2.87] | +2.28 | 97 / 206 / 97 | **worse** | −39 % |

Rule: **drop** if Δ ≤ −0.5 pt and the CI excludes 0; **worse** if
Δ ≥ +0.5 pt and the CI excludes 0; otherwise **no clear change**.
⁽ᵃ⁾ Descriptive only: (reference − forced) / (reference − 26.36). The 26.36 %
comes from the **separately trained VSR model** (§2.5), not from either AVSR
twin. A negative share means the forced run moved away from VSR.

**Identity check.** R4 (clean) and R2 (−10 dB) give the same edit distance on
every one of the 400 utterances, while their audio inputs differ on 400/400
utterances. At audio weight 0, audio does not reach the decoder by any other
path. This is true by architecture (`test_step` passes the audio encoder
output only to `E2E.fuse`), and the run confirms it.

**Reading** (pre-registered table, CLAUDE.md §5.3 / handover Task 5). The
observed pattern is R1 worse, R2 worse, R3 no clear change.

| R1 static A | R2 gated A | R3 gated B | Reading | observed |
|---|---|---|---|---|
| drop | drop | drop | The layers after the gate can use video alone, and the gate can reach that state. Consistent with the gate's learned policy being the bottleneck; augmented training is the next test. | |
| drop | drop | no clear change or worse | Removing audio helps, but the gate's own extreme does not work as trained. Undecided between the sum-to-one design and the unfamiliar 2× video scale. | |
| drop | no clear change | any | Fixed 50/50 fusion hurts at −10 dB. The gated arm is undecided between unfamiliar input, a weaker video encoder, and the downstream layers. | |
| no clear change or worse | drop | any | The gated model's later layers can use video alone. The static arm is undecided. | |
| no clear change | no clear change | any | Undecided between unfamiliar input, a weaker AVSR video encoder, and the downstream layers. Variant M narrows it. | |
| worse | worse | any | Either the −10 dB audio still carries useful information, or zeroed audio is unfamiliar input. Variant M helps separate the two. Do not describe this as "leaning on audio". | **this one** |

**Variant M** (read per arm, only where A did not drop): static has A worse
and M worse; gated has A worse and M worse. In both arms the registered
reading is: *A and M both worse, consistent with the −10 dB audio still
carrying useful information.* The mean is over clean ROHAN train audio. The
training audio had babble mixed in (and `AdaptiveTimeMask`), so the mean is
not the average of what the encoder saw in training.

**Against the unforced curve at every SNR** (descriptive only). Δ is forced
minus the arm's §2.3 run at each level, with the same bootstrap. The forced
CER does not depend on the SNR, so each row compares one number with the
arm's whole curve.

| run | clean | 20 dB | 15 dB | 10 dB | 5 dB | 0 dB | −5 dB | −10 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 static A | +62.45 | +60.12 | +57.58 | +54.94 | +50.18 | +42.39 | +35.47 | +32.73 |
| R2 gated A | +30.89 | +29.05 | +27.18 | +24.01 | +18.11 | +10.30 | +4.28 | +2.21 |
| R3 gated B | +28.70 | +26.86 | +24.99 | +21.82 | +15.92 | +8.11 | +2.09 | +0.02 |
| R5 static M | +30.57 | +28.24 | +25.70 | +23.07 | +18.31 | +10.52 | +3.60 | +0.85 |
| R6 gated M | +30.95 | +29.11 | +27.24 | +24.08 | +18.18 | +10.37 | +4.35 | +2.27 |

The CIs are in `summary.md`. Every CI excludes 0 except R3 at −10 dB
[−0.57, +0.61]. **There is no crossover on the ladder.** No forced run is
better than its arm's unforced run at any level. Removing audio stops hurting
only for R3, and only at −10 dB.

**Findings.**

1. **Removing audio does not move CER toward VSR in either arm.** Variant A is
   worse in both arms (static +32.73, gated +2.21). The closest any forced run
   gets to 26.36 % is R3 at 32.22 %, which is no change from the gated
   reference.
2. **The static arm's collapse under A is mostly the unfamiliar zeroed input**
   (descriptive, not a registered reading). Replacing the zeros with the
   train-split mean (R5) brings the static arm from 65.58 % to 33.71 %. The
   remaining +0.85 pt is past the 0.5 pt threshold, but only just.
3. **For the gated arm, how audio is removed makes no difference**
   (descriptive). Zeroed (A, +2.21) and mean (M, +2.27) audio cost the same.
   Video alone at the gate's own 2× extreme (B) matches the gated reference
   (+0.02), which is still 5.9 pt above the separate VSR model.
4. **What this does not decide** (from the handover's Purpose section). No
   drop does not choose between architecture and training. The fusion layer
   never saw zeroed or averaged audio in training, and the AVSR video encoder
   may be weaker than the VSR model's. The test says nothing per frame, about
   other noise types, or about what the gate could learn.
5. **Scope** (CLAUDE.md §5.3): *one checkpoint and one training seed per arm,
   one noise type. The forced CER is a diagnostic, never a system result, and
   26.36 % comes from a different model.*

**Divergences from CLAUDE.md §5.3 and the handover** (all judged harmless;
listed per §8):

- **Clean-tree check.** `_git_state` is imported from `eval_chunk_sweep.py`,
  not from `eval_sweep_utt.py`. The latter would count each run's new
  untracked `lightning_logs/version_N` as dirty and refuse the next run.
- **Hydra spelling.** Keys that are not in the base config need a `+`:
  `+forced_out_dir` (smoke tests only) and `+limit_test_batches` (smoke tests
  only). Real runs refuse `limit_test_batches`.
- **Analysis interpretations.**
  - Δ is reported as the full-sample difference, with the bootstrap median
    beside it. The handover says "report the median and 95 % CI".
  - `git.dirty == false` is enforced for the forced runs only. The §2.3
    reference runs were made on a dirty tree at `9f404f9` (version_54–69, as
    recorded in their meta files).
  - "Different `audio_sha1` on most utterances" was read as more than half.
    The observed figure is 400/400.
- **Extra integrity checks** beyond the handover's list:
  - same `n_frames` and test file as the reference;
  - rows reproduce the logged CER;
  - audio input identical to the reference (SHA-1);
  - the gate's own output identical to the reference (A and B runs);
  - logged aggregate gate equal to the forced value;
  - R5 static gate reads exactly 0.5;
  - each M mean is a full, non-smoke, train-split file from the run's own
    checkpoint, and R5 and R6 use different files.
- **Two kinds of gate value.** The logged aggregate `gate_w_audio` of each
  forced run is the **forced** value (0.0 for A/B, 0.5 for M). The CSV and
  trace gate columns hold the gate's **own** output before the override. The
  gated means are 0.346 at −10 dB (R2, R3) and 0.537 at clean (R4), both equal
  to §2.3. Under M (R6) the mean is 0.470, because the gate's input then
  includes the mean-replaced audio features. The decoder saw only the forced
  weights.
- **Early glimpse.** During the smoke tests on 2026-12-24, before the analysis
  script was first committed (`212a7df`; the script was already written), one
  check printed forced edit counts for 3 test utterances:
  - gated −10 dB: forced [15, 9, 6] vs reference [16, 9, 5];
  - static: forced [52, 25, 10] vs reference [12, 8, 4].

  Nothing was changed because of it. The verdict rule and thresholds were
  never changed. The only later change to the readings (`71e4704`) is Hiro's
  updated handover wording, copied verbatim. Later checks printed pass/fail
  only.
- **Commit messages.** These differ from the ones the handover names. The
  §5.3 entry and analysis are in `212a7df`; the corrections and M approval are
  in `71e4704`; the R5/R6 command block is in `33e6e5f`.
- **Run log.** The `=== … ===` markers are UTF-8, but the redirected Python
  output in `forced_weight.log` is UTF-16, because PowerShell 5.1 `*>>`
  writes UTF-16. Each run also shows a PowerShell `NativeCommandError` for
  torch's "triton not found" warning on stderr. Neither affects the results.
- **Run script.** The Task 4 blocks ran verbatim from a scratchpad script.
  The only lines added were `Set-Location auto_avsr`, venv activation and a
  line printing the python path. The analysis summary went to the console and
  to `summary.md` / `summary.json`, not to `forced_weight.log`.

## 3. VSR ablations (why the 26.4 vs 19.7 gap is the video data)

| Variant | Frontend | Framing (mouth width in 96 px) | CER |
|---|---|---|---:|
| canonical | AV ckpt (3,448 h) | mouth crop 200→96 (~53 px) | **26.36** |
| frontend ablation | VSR ckpt (3,448 h) | mouth crop 200→96 (~53 px) | 26.63 |
| geometry ablation | AV ckpt | canonical recrop 234→96 (~45 px) | 26.50 |
| paper's own prep | VSR ckpt | whole-frame 300→96 (~31 px) | 28.04 |
| (historical) | VSR ckpt (438 h) | mouth crop | 27.26 |

VSR is ~26.4 % regardless of frontend scale, frontend modality, or crop
geometry — including the paper's own preprocessing, which is *worse* on our
recording. Every audio-bearing row in §1 reproduces, so the pipeline is
faithful; the gap is attributed to the recording: the papers used a public
ROHAN multimodal release (4,200 videos public as of Feb 2024; speaker
unresolved) whose duration fingerprint (8.15 s/utt) differs from our zundamon
recording (6.70 s/utt) — ~22 % slower speech = more frames per mora. The
corpus's own landmark audit confirms our framing is sound (mouth always inside
the crop; batch 1201–1600's landmark CSVs are broken, videos fine).

## 4. Run provenance (all validated in logged hparams)

Train log = `auto_avsr/exp/lightning_logs/version_N/`; eval log =
`auto_avsr/lightning_logs/version_N/`. Version numbers overlap between the two
dirs (e.g. train version_31 ≠ eval version_31). Each `hparams.yaml` records the
checkpoint, dataset root, `snr_target` and `noise_filename` actually used.

| Result | Train log | Eval log |
|---|---|---|
| ASR clean / noise | (2026-07-08 run) | —, version_20, version_21 |
| VSR canonical / vsr-fe / recrop / paper-prep | version_31 / 32 / 33 / 36 | version_10 / 11 / 12 / 13 |
| AVSR static clean / 10 dB / 5 dB | version_41 | version_14 / 18 / 19 |
| AVSR gated clean / 10 dB / 5 dB | version_42 | version_15 / 16 / 17 |
| AVSR static 8-level sweep (clean, 20 … −10 dB) | version_41 | version_22 – 29 |
| AVSR gated 8-level sweep (clean, 20 … −10 dB) | version_42 | version_30 – 37 |
| ASR 8-level sweep (clean, 20 … −10 dB) | (2026-07-08 run) | version_38 – 45 |
| VSR 8-level sweep (clean, 20 … −10 dB) | version_31 | version_46 – 53 |
| AVSR per-utterance seeded sweep, static (clean … −10 dB) | version_41 | version_54, 56, 58, 60, 62, 64, 66, 68 |
| AVSR per-utterance seeded sweep, gated (clean … −10 dB) | version_42 | version_55, 57, 59, 61, 63, 65, 67, 69 |
| Chunk sweep, AVSR static (placebo, audio, video, both) | version_41 | version_70, 72, 74, 76 |
| Chunk sweep, AVSR gated (placebo, audio, video, both) | version_42 | version_71, 73, 75, 77 |
| Chunk sweep, ASR (placebo, audio) / VSR (placebo, video) | (2026-07-08 run) / version_31 | version_78, 79 / version_80, 81 |

## 5. Documented deviations from the paper

1. **Recording**: our zundamon ROHAN4600 videos (4,600, complete release) vs
   their unresolved public release (4,200 as of Feb 2024); split 3,800/400/400
   vs 3,400/400/400. The sole unresolved confound; affects VSR most.
2. **AVSR audio 16,000 Hz** (rate_ratio 640) vs their 19,200 Hz (768): the
   19.2 kHz path is implemented and unit-verified (`aux_rate_ratio`,
   parameter-free avgpool 20→24, `rohan_preprocessed_avsr19k2`), but at
   `max_frames` 1000 fp32 the AVSR model spills ~5.5 GB past the 24 GB RTX 4090
   under Windows/WDDM *at either rate*; arms ran at 16 kHz for stability.
3. **Batch spec**: VSR `max_frames` 1000 vs paper 1600 (doesn't fit, same
   memory ceiling); AVSR 800 vs paper 1000 (mid-run WDDM paging degradation at
   1000). Twin arms share every setting, so the fusion comparison is unaffected.
4. **Video framing**: mouth-centred 200→96 crop vs their whole-frame 300→96
   resize — tested head-to-head (§3); ours is 1.7 pt better on our data.
5. Audio for ASR/VSR label CSVs etc. identical to the paper's recipe: AdamW,
   peak LR 1e-4, 5-epoch warmup, cosine, wd 0.03, hybrid CTC/attention α=0.1,
   87 katakana IDs, grayscale + Normalize(0.421, 0.165), single GPU.

## 6. Pseudo-label prototype: label quality on ROHAN train (2026-11-16; full split 2026-11-17; PRELIMINARY)

Inference only; no model trained on these labels. Measures how close the
pseudo-labels are to the manual ROHAN transcripts, using a seeded sample of
**train** utterances, where manual transcripts exist (never val/test or CENSREC).
Pipeline: 16 kHz audio → openai-whisper `large-v3` (package 20250625; ja,
beam 5, temperature 0, fp16) → `pyopenjtalk.g2p` (pyopenjtalk-plus
0.4.1.post10) → `rohan_phonemes.phonemes_to_katakana` → 87-character vocabulary.
No confidence or length filtering.

| Sample | Corpus CER | 95 % bootstrap CI | Median per-utt CER | Exact match | ≤ 5 % CER |
|---|---|---|---|---|---|
| 300 train utts (seed 0) | **6.36 %** | 5.56 – 7.12 % | 5.06 % | 30.7 % | 50.0 % |
| (smoke) first 100 of the same sample | 6.20 % | — | 4.49 % | 35 % | 59 % |
| **All 3,800 train utts** (2026-11-17) | **6.47 %** | 6.25 – 6.69 % | 5.26 % | 30.6 % | 49.0 % |
| (the 3,500 not in the 300 sample) | 6.48 % | — | — | — | — |

- Script `auto_avsr/preparation/pseudo_label_prototype.py` at commit `242e85a`
  (clean tree, logged in `provenance.json`). Outputs:
  `datasets/pseudo_label_proto/whisper_large_v3_train300/`.
- The CI resamples utterances (2,000 resamples, seed 0) and covers the
  utterance sample only.
- The 300 run reproduces the 100-utterance smoke run exactly: the same first
  100 utterance IDs and identical pseudo-labels for all 100.
- No empty labels and no unmapped phonemes. pyopenjtalk-plus warned that
  ONNX Runtime is not installed, so its "nani/nan" reading prediction was off.
- The CER combines ASR errors, OpenJTalk kanji misreadings and differences
  between the corpus aligner's phonemes and OpenJTalk's. The worst utterances
  show all three (digits read as Japanese numbers vs English in the reference,
  Latin-letter brand names, 市場 シジョウ vs イチバ, ヲ/イェ vs オ/イエ).
  ~~No formal error breakdown has been done yet.~~ (Superseded 2026-11-17:
  see the POST HOC breakdown below.)
- This is label quality on in-domain ROHAN speech only. It says nothing about
  label quality on the (still unchosen) unlabelled Japanese AV source.

**Full train split (2026-11-17).** Same script, `--limit 0`, commit `cb5e3be`
(clean tree). Outputs: `datasets/pseudo_label_proto/whisper_large_v3_train3800/`.
All 300 utterances of the seeded sample get pseudo-labels identical to the 300
run. With `--limit 0` the script processes the CSV in ID order, so its
`examples_slide.md` shows ROHAN4600_0001–0005, not a random draw. The slide
examples stay those of the 300 run.

### 6.1 Error breakdown (POST HOC, descriptive)

The categories were defined **after** looking at the 300-utterance results, so
this is a description, not a test. Script:
`auto_avsr/preparation/posthoc_pseudo_label_errors.py` (sha1 `13668f2b…`),
copied unchanged from the version applied to the 300 run, then applied unchanged
to the full split. Each mismatched span between pseudo-label and reference
(difflib alignment) goes to the first category that fits:

1. **Spelling-only:** the two sides agree after mapping same-sound kana
   (ヂ/ジ, ヅ/ズ, ヲ/オ, ヴ-row/バ-row, イェ/イエ, o-row + ウ/オ, e-row + イ/エ,
   トユウ/トイウ). These are convention differences, not errors.
2. **Rare mora:** the reference span contains ァィゥェォヴヂヅヲ or テ/デ + ャュョ.
   Almost all are invented foreign names (ROHAN is built to cover rare morae).
   Whisper writes the nearest ordinary spelling (ツィ→チ, グォ→ゴ, テュ→キュ).
3. **Digits/Latin reading:** a fixed list of 5 utterance IDs from the 300 run
   (see limitation below).
4. **Other:** everything else.

Shares of span cost (span cost ≈ edits; it sums slightly above the Levenshtein total):

| Category | 300 sample | Full 3,800 (frozen rules) |
|---|---|---|
| 1 Spelling-only | 20.6 % | 16.3 % |
| 2 Rare mora (names) | 49.1 % | 48.0 % |
| 3 Digits/Latin | 7.5 % | 0.6 % ⁽ᵃ⁾ |
| 4 Other | 22.8 % | 35.2 % ⁽ᵃ⁾ |
| Span cost / Levenshtein edits | 597 / 590 | 7,545 / 7,491 |

⁽ᵃ⁾ Limitation of the frozen rule: category 3 is a hard-coded list of IDs from
the 300 run, so on the full split it catches only those 5 utterances. The other
digit and Latin-letter errors fall into 4. For scale (not reassigned): 253 of the
3,800 utterances have digits or Latin letters in the ASR text, and they hold
581 of the 7,491 edits (7.8 %). Not all of those edits are reading choices.
The script also prints a hard-coded "Levenshtein total 590"; that is a cosmetic
bug, and the real full-split total is 7,491.

**Hand split of category 4, 300 sample only** (one rater, after looking;
136 span-chars): Whisper picked the wrong homophone kanji, which OpenJTalk then
read literally (e.g. 仰天→行転, 除夜→女爺) ≈ 41; OpenJTalk misread plausible
kanji (市場 シジョウ/イチバ, 白 シロ/ハク, 辛 カラ/ツラ, 何百 ナニ — the last
one is the ONNX "nani" case) ≈ 22; Whisper mishearings ≈ 73, about two-thirds
of them on invented names. Errors on ordinary words (Whisper plus kanji reading)
come to roughly 1 pt of the 6.4 % CER. Category 4 of the full split
(1,643 spans) has not been hand-labelled.

**Reading.** The rare-mora share replicates (49 % → 48 %), so about half of
the pseudo-label CER on ROHAN comes from invented names with rare morae. ROHAN's
text design inflates this; it is not a general weakness of the labeller.
Convention differences are about a sixth to a fifth of the CER. They are
systematic, so the mapping to the reference convention has to be decided before
any pseudo-label training. Both points are specific to ROHAN; neither predicts
label quality on the unlabelled AV source.

