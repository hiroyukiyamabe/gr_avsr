# Handover: forced-weight test (inference only)

Dec 24, 2026 · @Hiroyuki Yamabe

For the local Claude Code agent working in `gr_avsr` at commit `4e01e17` or later. Hiro approves each commit before the real runs.

## Changes needed after commit 212a7df

Commit `212a7df` implements Tasks 1, 2 and 5. Make the changes below before any real run. **If a real run has already started, stop and tell Hiro:** the readings must not change after a result exists.

1. **`analyze_forced_weight.py`, `READINGS`:** replace the texts and add the fourth row so they match the table in Task 5 exactly. The verdict rule and thresholds stay as they are.
2. **`analyze_forced_weight.py`, `M_READINGS` and `m_reading()`:** give “A worse, M worse” its own reading, as listed in Task 5. It currently shares the “agree” text.
3. **CLAUDE.md §5.3:** record that variant M is approved, using the wording in Task 1. Nothing else in §5.3 changes.
4. **Smoke tests:** run Task 3 with the real checkpoints and report each result to Hiro.
5. **Commit** with the message `Correct forced-weight readings before the runs (CLAUDE.md 5.3)`, and update `forced_weight_handover.md` to match this document.

## Purpose and rules

The test asks whether the trained AVSR models recognise speech better at −10 dB when audio is removed from fusion. It overrides the gate’s output at inference time and changes nothing else. It is a diagnostic, not a system result.

**What it can show.** A clear drop in CER means the layers after the gate can use video alone, so the weighting is holding fusion back at −10 dB. Option B shows whether the gate’s own parameterisation can reach that state.

**What it cannot show.** No drop does not decide between architecture and training: the fusion layer never saw zeroed or averaged audio in training, and the AVSR video encoder may be weaker than the separate VSR model’s. It says nothing per frame, nothing about other noise types, and nothing about what the gate can learn.

**Why one run per arm is enough.** In `lightning_av.py`, `test_step` passes the audio encoder’s output only to `E2E.fuse`, and the beam search sees only the fused features. At audio weight 0 the CER therefore does not depend on the SNR or the noise seed. One clean run checks this.

**Rules (CLAUDE.md applies in full; these are the ones this task touches):**

- Inference only. No training, no checkpoint changes, no hyperparameter changes.
- Do not modify `ModalityGate`, `MLPHead`, `E2E.fuse`, `lightning_av.py`, `eval_sweep_utt.py` or any existing `analyze_*.py`. The override is forward hooks in a new script.
- Commit the pre-registration (Task 1) and the analysis script (Task 5) before any real run. Never change a setting or threshold after seeing a result.
- Real runs refuse a dirty git tree and write only to new directories. Smoke tests run from the session scratchpad, never in `exp/` or `lightning_logs/`.
- Shell is Windows PowerShell 5.1: no `&&`, use a trailing backtick for continuation.
- If anything does not match this handover, stop and report it instead of working around it.

## Task 1: pre-register the test in CLAUDE.md

Add the entry below as a new subsection `### 5.3 Forced-weight test (inference only)` after the §5.2 amendment. Show the diff to Hiro and commit only after he approves it. Commit message: `Pre-register forced-weight test (CLAUDE.md 5.3)`.

```markdown
### 5.3 Forced-weight test (inference only), pre-registered 2026-12-24

Question: at -10 dB white noise, does CER improve when audio is removed from fusion?

- Checkpoints: the section 5.1 twins, unchanged (static sha256 f543646f..., gated 6f0291cb...).
- Override: a forward hook replaces the gate output with constant weights (w_video, w_audio).
  E2E.fuse then scales video by 2*w_video and audio by 2*w_audio. No model code changes.
- Variants:
  - A: (0.5, 0.0). Audio removed; video at the 1x scale the static arm was trained on. Primary.
  - B: (1.0, 0.0). The gate's own extreme (weights sum to 1); video at 2x. Gated arm only.
  - M (approved 2026-12-24, before any run): (0.5, 0.5) with the audio encoder output replaced by
    its per-dimension mean over the clean ROHAN train split, computed with that arm's own encoder.
- Runs: static A, gated A, gated B at -10 dB; gated A at clean as an identity check.
  Variant M: static M and gated M at -10 dB.
- Noise: NOISEX-92 white, decode.noise_seed=0, as in section 5.1.
- Reference: each arm's own section 5.1 run at -10 dB (static 32.85 %, gated 32.21 %).
- Measure: delta CER = forced - reference, in points, with a paired bootstrap over the
  400 test utterances (B = 10,000, seed 0, CER as a ratio of summed edits to summed lengths).
- Rule, per run:
  - drop: delta <= -0.5 pt and the 95 % CI excludes 0;
  - worse: delta >= +0.5 pt and the 95 % CI excludes 0;
  - otherwise no clear change.
- Descriptive only (no verdict): the share of the gap to VSR (26.36 %, section 2.5) that
  the run closes, and delta CER against the arm's section 5.1 run at every other SNR level.
- Identity check: gated A at clean must give the same edit distance on every utterance as
  gated A at -10 dB. If not, stop: audio reaches the decoder by another path.
- Scope: one checkpoint and one training seed per arm, one noise type. The forced CER is a
  diagnostic, never a system result, and 26.36 % comes from a different model.
```

## Task 2: implement the override as hooks in a new script

Create `auto_avsr/eval_forced_weight.py`. It imports `PerUtteranceModule`, `CSV_COLUMNS` and `_sha256` from `eval_sweep_utt.py`, which stays byte-identical, and `_git_state` from `eval_chunk_sweep.py`, whose version ignores untracked eval logs.

**Config.** Add two keys to `configs/decode/default.yaml`, both `null` by default. No other script reads them, so every existing pipeline is unchanged.

```yaml
# Forced-weight test (CLAUDE.md 5.3), read only by eval_forced_weight.py. null = off.
# [w_video, w_audio]: replaces the gate output; E2E.fuse scales each stream by 2*w.
force_gate:
# Path to a .pt holding the per-dimension mean of this arm's audio encoder output
# (variant M only). Replaces the audio features before fusion.
force_audio_feat:
```

**The script.**

- Refuse to run unless `decode.force_gate` is set and a `+forced_variant` name (A, B or M) is given.
- Build the module as `eval_sweep_utt.py` does. Then, **after** `PerUtteranceModule.__init__` has registered its capture hook, register the override on `self.model.fusion_gate`: return a tensor shaped like the gate output, filled with `[w_video, w_audio]` on the last axis.
- The order matters. The capture hook then records the gate’s own weights, and the static arm’s “exactly 0.5” check still runs. Assert after setup that `fusion_gate` has exactly these two forward hooks, in that order.
- For variant M, also hook `self.model.aux_encoder` and replace the first element of its output with the stored mean, broadcast to `[1, T, 768]`. Check the file’s `checkpoint_sha256` against the loaded checkpoint and stop on a mismatch.
- Write to `exp/forced_weight/<exp_name>/<variant>_snr_<snr>.csv`, plus `_traces.json` and `_meta.json`, with the same columns and checks as `eval_sweep_utt.py`. Refuse to overwrite.
- Refuse a dirty tree (untracked eval logs under auto\_avsr/lightning\_logs/ excepted, as in the chunk sweep) unless `+smoke=true`, and refuse `+smoke=true` with an output directory inside the repo.
- Add to the meta file: `force_gate`, `forced_variant`, `force_audio_feat` with its sha256, and the note `"gate_w_audio columns are the gate's own output before the override; the decoder saw force_gate"`.
- The aggregate `gate_w_audio` that `lightning_av.py` logs will show the forced value, so it disagrees with the CSV columns. Record both in the meta file and say so in the report.

**Variant M only: `auto_avsr/compute_audio_feat_mean.py`.** Variant M is approved, and the analysis needs all six runs.

- Load one arm’s `model_avg_10.pth` and run its `aux_encoder` over every utterance of the ROHAN **train** split, with the test-time audio transform, no noise and no augmentation. Never use val or test.
- Average over all frames. Save `exp/forced_weight/<exp_name>/audio_feat_mean.pt` with the mean `[768]`, the frame and utterance counts, the split, the checkpoint sha256 and the git state.
- One file per arm, each from that arm’s own encoder. Training audio had babble mixed in, so this is the clean-audio mean; record that as a limitation.

## Task 3: smoke tests before any real run

Run these from the session scratchpad with `+smoke=true` and `limit_test_batches=3`. All must pass; report each result.

1. **Nothing else changed.** `git diff 4e01e17 -- auto_avsr/eval_sweep_utt.py auto_avsr/lightning_av.py auto_avsr/espnet/` is empty. The only change to `configs/decode/default.yaml` is the two new `null` keys.
2. **The hook does what fuse would do by hand.** On one utterance of the gated arm, compare the fused features under the hook with `model.fusion(torch.cat((2 * w_v * video_feat, 2 * w_a * audio_feat), dim=-1))` computed directly, for A and for B. The maximum absolute difference must be exactly 0.
3. **Audio is removed.** Gated, variant A, 3 utterances at clean and at −10 dB: identical hypotheses and edit distances, but different `audio_sha1` values, which shows the noise was applied and had no effect.
4. **The static check still runs.** Static, variant A, 3 utterances at −10 dB: the run finishes, and the CSV’s gate columns read exactly 0.5.
5. **Refusals work.** The script refuses to start without `decode.force_gate`, with a dirty tree and no `+smoke=true`, and when an output file already exists.
6. **Variant M only.** The mean file loads, its sha256 check passes, and a deliberately wrong checkpoint path makes the script stop.

Then commit `eval_forced_weight.py`, the config keys and `compute_audio_feat_mean.py`. Commit message: `Add forced-weight eval (CLAUDE.md 5.3)`.

## Task 4: the real runs

Start only after Tasks 1, 3 and 5 are committed and `git status --short` prints nothing. Each run takes about 15 minutes; R1–R4 take about an hour.

| Run | Arm | Variant | `force_gate` | SNR | Purpose |
| --- | --- | --- | --- | --- | --- |
| R1 | static | A | \[0.5, 0.0\] | −10 | Primary |
| R2 | gated | A | \[0.5, 0.0\] | −10 | Primary |
| R3 | gated | B | \[1.0, 0.0\] | −10 | The gate’s own extreme |
| R4 | gated | A | \[0.5, 0.0\] | clean (999999) | Identity check against R2 |
| R5 | static | M | \[0.5, 0.5\] + mean audio | −10 | Compare with R1 |
| R6 | gated | M | \[0.5, 0.5\] + mean audio | −10 | Compare with R2 |

Commands (PowerShell, from `auto_avsr\`, venv active):

```powershell
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force exp\forced_weight | Out-Null
$log = "exp\forced_weight\forced_weight.log"
# exp name, gate freeze, variant, w_video, w_audio, SNR
$runs = @(
  @("rohan_avsr_3448_static", "true",  "A", "0.5", "0.0", "-10"),
  @("rohan_avsr_3448_gated",  "false", "A", "0.5", "0.0", "-10"),
  @("rohan_avsr_3448_gated",  "false", "B", "1.0", "0.0", "-10"),
  @("rohan_avsr_3448_gated",  "false", "A", "0.5", "0.0", "999999")
)
foreach ($r in $runs) {
  $exp, $frz, $var, $wv, $wa, $snr = $r
  "=== $(Get-Date -Format s) $exp $var snr=$snr ===" | Out-File -Append -Encoding utf8 $log
  python eval_forced_weight.py +experiment=rohan_avsr_fixed exp_dir=exp exp_name=$exp `
    pretrained_model_path=exp/$exp/model_avg_10.pth transfer_frontend=false `
    model.audiovisual_backbone.fusion_gate_freeze=$frz +data.num_workers=2 `
    decode.snr_target=$snr decode.noise_seed=0 `
    decode.noise_filename=../noise_datasets/white_16k.wav `
    "decode.force_gate=[$wv,$wa]" +forced_variant=$var *>> $log
  "=== exit $LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
}
```

For R5 and R6, first run `compute_audio_feat_mean.py` once per arm, then add `decode.force_audio_feat=exp/forced_weight/$exp/audio_feat_mean.pt` and use variant M with `[0.5,0.5]`.

Commands for R5 and R6 (PowerShell, from `auto_avsr\`, in the same session as the R1–R4 loop above, so `$log` is set). The last line runs the analysis over all six runs:

```powershell
foreach ($a in @(@("rohan_avsr_3448_static","true"), @("rohan_avsr_3448_gated","false"))) {
  $exp, $frz = $a
  $common = @("+experiment=rohan_avsr_fixed", "exp_dir=exp", "exp_name=$exp",
    "pretrained_model_path=exp/$exp/model_avg_10.pth", "transfer_frontend=false",
    "model.audiovisual_backbone.fusion_gate_freeze=$frz", "+data.num_workers=2")
  "=== $(Get-Date -Format s) $exp M ===" | Out-File -Append -Encoding utf8 $log
  python compute_audio_feat_mean.py @common *>> $log
  "=== mean exit $LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
  python eval_forced_weight.py @common decode.snr_target=-10 decode.noise_seed=0 `
    decode.noise_filename=../noise_datasets/white_16k.wav "decode.force_gate=[0.5,0.5]" `
    +forced_variant=M "decode.force_audio_feat=exp/forced_weight/$exp/audio_feat_mean.pt" *>> $log
  "=== eval exit $LASTEXITCODE ===" | Out-File -Append -Encoding utf8 $log
}
python analyze_forced_weight.py --dir exp/forced_weight
```

After the runs, check each `_meta.json` and the logged `hparams.yaml`: checkpoint, dataset root, `snr_target`, noise file, seed, `force_gate`, and `git.dirty == false`. List any difference from the table.

## Task 5: the analysis script and how to read it

Write `auto_avsr/analyze_forced_weight.py` and commit it **before** any real run. It reads `exp/forced_weight/` and the §5.1 reference rows in `exp/per_utt_sweep/<exp_name>/snr_<snr>.csv`. It writes `exp/forced_weight/summary.md` and `summary.json` and refuses to overwrite.

**Integrity checks (stop on any failure):**

- 400 rows per run, with the same utterance IDs and the same `ref_len` per utterance as the reference rows.
- The checkpoint sha256 in each meta file matches the reference run’s, and `git.dirty` is false.
- `force_gate` and the variant match the Task 4 table.
- R4 and R2 have the same `edit_distance` on every utterance and different `audio_sha1` on most.
- Every gate column of R1 reads exactly 0.5.

**Measures, per run, against the same arm’s reference at −10 dB:**

- ΔCER in points, forced minus reference. Paired bootstrap over utterances: B = 10,000, seed 0, CER recomputed as summed edits over summed reference length in each resample. Report the median and 95 % CI.
- Verdict by the registered rule: **drop** if Δ ≤ −0.5 pt and the CI excludes 0; **worse** if Δ ≥ +0.5 pt and the CI excludes 0; otherwise **no clear change**.
- Descriptive only: the share of the gap to VSR that the run closes, (reference − forced) / (reference − 26.36); and ΔCER against the arm’s reference at each of the other seven SNR levels, which shows where removing audio stops hurting.

**How to read the result** (write this table into the summary, with the observed verdicts filled in):

| R1 static A | R2 gated A | R3 gated B | Reading |
| --- | --- | --- | --- |
| drop | drop | drop | The layers after the gate can use video alone, and the gate can reach that state. Consistent with the gate’s learned policy being the bottleneck; augmented training is the next test. |
| drop | drop | no clear change or worse | Removing audio helps, but the gate’s own extreme does not work as trained. Undecided between the sum-to-one design and the unfamiliar 2× video scale. |
| drop | no clear change | any | Fixed 50/50 fusion hurts at −10 dB. The gated arm is undecided between unfamiliar input, a weaker video encoder, and the downstream layers. |
| no clear change or worse | drop | any | The gated model’s later layers can use video alone. The static arm is undecided. |
| no clear change | no clear change | any | Undecided between unfamiliar input, a weaker AVSR video encoder, and the downstream layers. Variant M narrows it. |
| worse | worse | any | Either the −10 dB audio still carries useful information, or zeroed audio is unfamiliar input. Variant M helps separate the two. Do not describe this as “leaning on audio”. |

**Variant M,** read per arm and only where A did not drop:

- **M drops:** the zeroed input was the problem, not the missing information.
- **A and M both show no clear change:** first-order input statistics are not the cause. The remaining explanations are the video encoder and the downstream layers.
- **A and M both worse:** consistent with the −10 dB audio still carrying useful information.

Any other combination, for the main table or for variant M, is reported as it is, without a reading. Write every number with its checkpoint, variant, SNR and noise file.

## Task 6: report the result

- **RESULTS.md:** add `### 2.6 Forced-weight test (2026-12-xx)` with the run table, ΔCER and CIs, the verdict per run, the filled reading table, the descriptive gap-closed share and the SNR crossover. Quote the scope line from CLAUDE.md §5.3. Say that 26.36 % comes from the separately trained VSR model.
- **Divergences:** list every way the runs differ from §5.3 or from this handover, even harmless ones, and the disagreement between the logged aggregate `gate_w_audio` and the CSV gate columns.
- **REPRODUCTION\_PLAN.md:** a dated entry with the exact commands, eval log directories, commits and the integrity-check count.
- **Track the outputs:** re-include `auto_avsr/exp/forced_weight/` in `.gitignore` the way `per_utt_sweep/` is: CSVs, meta and trace files, the summary and the log. In the same edit, add `auto_avsr/exp/**/*.pt` beside the `.pth` and `.ckpt` rules, which do not cover the mean files.
- **Commit:** `Forced-weight test results (RESULTS.md 2.6)`. The tree is clean at the end.
- **Report back to Hiro** in a few lines: the commits, the six ΔCERs with CIs and verdicts, the reading from the table, and anything that did not match this handover. Do not start Decision 3 or any training.

## Decisions Hiro makes first

The agent does not act on these until Hiro answers in chat.

1. **Approve the §5.3 entry** as written, or with changes, before it is committed.
2. **Variant M: approved 24 December.** It adds two runs and two passes over the train split, roughly an hour, and helps tell “zeroed audio is unfamiliar” from “the audio still helps”.
3. **Decision 3 waits for this result.** If R1 and R2 show no drop, the augmentation spec should also sometimes remove a whole stream, not only corrupt chunks. Not part of this handover.
4. **Not part of this handover either:** adding a pre-registered measure of change to the §5.2 amendment (the per-utterance difference between the new and old checkpoints’ placebo-corrected effects). It must be committed before augmented training.

## Done when

- [ ] §5.3 committed after Hiro’s approval, before any real run.
- [ ] `eval_forced_weight.py` and the two config keys committed, with M’s script.
- [ ] All six smoke tests pass, run from the scratchpad, results reported.
- [ ] `analyze_forced_weight.py` committed before any real run.
- [ ] Readings corrected to match Task 5, and variant M’s approval recorded in §5.3, before any real run.
- [ ] R1–R6 exit 0 on a clean tree; meta and `hparams.yaml` checked.
- [ ] All integrity checks pass, including R4 = R2 on every utterance.
- [ ] RESULTS.md §2.6 and the REPRODUCTION\_PLAN.md entry written; outputs tracked; tree clean.
- [ ] `git diff 4e01e17 HEAD -- auto_avsr/eval_sweep_utt.py auto_avsr/lightning_av.py auto_avsr/espnet/` is empty.
- [ ] Short report back to Hiro.
