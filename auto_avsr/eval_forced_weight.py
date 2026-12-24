"""Forced-weight test (CLAUDE.md section 5.3): inference only.

Replaces the fusion gate's output with constant weights decode.force_gate =
[w_video, w_audio] and decodes the test set otherwise exactly as eval_sweep_utt.py.
E2E.fuse then scales video by 2 * w_video and audio by 2 * w_audio. No model code
changes: the override is a forward hook on ``fusion_gate``, registered after the
capture hook of PerUtteranceModule, so the CSV gate columns hold the gate's own
output (and the static arm's "exactly 0.5" check still runs) while the decoder
sees force_gate.

Variants (CLAUDE.md 5.3): A = [0.5, 0.0], B = [1.0, 0.0] (gated arm only), and
M = [0.5, 0.5] with the audio encoder output replaced by decode.force_audio_feat,
the per-dimension mean of this arm's own audio encoder over the clean ROHAN train
split (compute_audio_feat_mean.py), broadcast to every frame. M's override is a
forward hook on ``aux_encoder``; the file must come from the loaded checkpoint.
In M, the gate's own output (CSV columns) is computed from the mean audio feature.

Outputs (refuses to overwrite):
  <forced_out_dir>/<exp_name>/<variant>_snr_<snr>.csv          one row per utterance
  <forced_out_dir>/<exp_name>/<variant>_snr_<snr>_traces.json  gate's own per-frame output
  <forced_out_dir>/<exp_name>/<variant>_snr_<snr>_meta.json    provenance + aggregates
forced_out_dir defaults to <exp_dir>/forced_weight.

Real runs refuse a dirty git tree (untracked eval logs under auto_avsr/lightning_logs/
excepted, as in the chunk sweep). Smoke tests pass +smoke=true and
+forced_out_dir=<dir outside the repo>.
"""
import csv
import datetime
import json
import logging
import os

import hydra
import torch

from pytorch_lightning import Trainer
from datamodule.av_dataset import utterance_id
from datamodule.data_module import DataModule
# eval_sweep_utt.py's own _git_state counts untracked lightning_logs/ as dirty, which
# would stop every run after the first; the chunk sweep's version excepts them.
from eval_chunk_sweep import REPO_ROOT, _git_state
from eval_sweep_utt import CSV_COLUMNS, PerUtteranceModule, _sha256

VARIANTS = {"A": (0.5, 0.0), "B": (1.0, 0.0), "M": (0.5, 0.5)}
GATE_NOTE = "gate_w_audio columns are the gate's own output before the override; the decoder saw force_gate"


def force_hook(weights):
    """Forward hook that replaces the gate output [B, T, 2] with constant weights."""
    def hook(module, inputs, output):
        w = torch.tensor(weights, dtype=output.dtype, device=output.device)
        return w.expand_as(output).clone()
    return hook


def audio_feat_hook(mean):
    """Forward hook on aux_encoder: replaces its features [1, T, D] with ``mean`` [D]."""
    def hook(module, inputs, output):
        feat, mask = output
        m = mean.to(dtype=feat.dtype, device=feat.device)
        return m.expand_as(feat).clone(), mask
    return hook


def load_audio_feat(path, checkpoint_sha256, exp_name):
    """The variant M mean, checked against the loaded checkpoint and the train split."""
    payload = torch.load(path, map_location="cpu")
    if payload["checkpoint_sha256"] != checkpoint_sha256:
        raise RuntimeError(f"{path} was computed with checkpoint {payload['checkpoint_sha256'][:8]}, "
                           f"not the loaded {checkpoint_sha256[:8]}: use this arm's own mean")
    if payload["split"] != "train":
        raise RuntimeError(f"{path}: the mean must come from the train split, not {payload['split']!r}")
    if payload["arm"] != exp_name:
        raise RuntimeError(f"{path} belongs to {payload['arm']}, not {exp_name}")
    return payload


def build(cfg, utt_list, trace_ids, weights, audio_mean=None):
    """PerUtteranceModule with the checkpoint loaded strictly and the override hooked."""
    module = PerUtteranceModule(cfg, utt_list, trace_ids)
    # Strict, as in eval.py and eval_sweep_utt.py.
    module.model.load_state_dict(
        torch.load(cfg.pretrained_model_path, map_location=lambda storage, loc: storage)
    )
    hook = force_hook(weights)
    gate = module.model.fusion_gate
    gate.register_forward_hook(hook)
    hooks = list(gate._forward_hooks.values())
    if len(hooks) != 2 or hooks[0] != module._capture_gate or hooks[1] is not hook:
        raise RuntimeError(f"fusion_gate must carry exactly [capture, override] forward hooks, found {hooks}")
    aux = module.model.aux_encoder
    if aux._forward_hooks:
        raise RuntimeError("aux_encoder already carries forward hooks")
    if audio_mean is not None:
        aux_adim = int(cfg.model.audiovisual_backbone.aux_adim)
        if tuple(audio_mean.shape) != (aux_adim,):
            raise RuntimeError(f"audio feature mean has shape {tuple(audio_mean.shape)}, expected ({aux_adim},)")
        aux.register_forward_hook(audio_feat_hook(audio_mean))
    return module


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg):
    if cfg.data.modality != "audiovisual":
        raise ValueError("eval_forced_weight.py is for the audiovisual arms only")
    force_gate = cfg.decode.get("force_gate")
    variant = cfg.get("forced_variant")
    if force_gate is None or variant is None:
        raise ValueError("set decode.force_gate=[w_video,w_audio] and +forced_variant=<A|B|M>")
    feat_path = cfg.decode.get("force_audio_feat")
    if (variant == "M") != (feat_path is not None):
        raise ValueError("decode.force_audio_feat is required for variant M and only for it")
    if variant not in VARIANTS:
        raise ValueError(f"unknown forced_variant {variant!r}; expected one of {sorted(VARIANTS)} or M")
    weights = tuple(float(w) for w in force_gate)
    if weights != VARIANTS[variant]:
        raise ValueError(f"variant {variant} is force_gate={list(VARIANTS[variant])}, got {list(weights)}")
    if cfg.decode.get("noise_seed") is None:
        raise ValueError("set decode.noise_seed: arms must see identical, reproducible noise")

    smoke = bool(cfg.get("smoke") or False)
    snr = cfg.decode.snr_target
    out_root = os.path.abspath(cfg.get("forced_out_dir") or os.path.join(cfg.exp_dir or ".", "forced_weight"))
    out_dir = os.path.join(out_root, cfg.exp_name)
    stem = os.path.join(out_dir, f"{variant}_snr_{snr}")
    out_csv, out_traces, out_meta = stem + ".csv", stem + "_traces.json", stem + "_meta.json"
    existing = [p for p in (out_csv, out_traces, out_meta) if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"refusing to overwrite {existing}; move them first")
    git = _git_state()
    if smoke:
        if os.path.commonpath([out_root, REPO_ROOT]) == REPO_ROOT:
            raise ValueError("smoke runs must write outside the repo (+forced_out_dir=<scratch dir>)")
    else:
        if git["dirty"] is not False:
            raise RuntimeError(f"git tree is not clean (CLAUDE.md 5.3): {git['dirty_paths']}")
        if cfg.get("limit_test_batches"):
            raise ValueError("real runs use the full test set; limit_test_batches is for smoke tests")
    os.makedirs(out_dir, exist_ok=True)

    datamodule = DataModule(cfg)
    dataloader = datamodule.test_dataloader()
    utt_list = dataloader.dataset.list
    test_ids = {utterance_id(row[1]) for row in utt_list}
    trace_ids = list(cfg.decode.get("trace_utterances") or [])
    missing = [u for u in trace_ids if u not in test_ids]
    if missing:
        raise ValueError(f"trace utterances not in the test set: {missing}")

    checkpoint_sha256 = _sha256(cfg.pretrained_model_path)
    feat = None
    if feat_path is not None:
        feat = load_audio_feat(feat_path, checkpoint_sha256, cfg.exp_name)
        if feat["smoke"] and not smoke:
            raise RuntimeError(f"{feat_path} is a smoke mean; real runs need the full train-split mean")
    modelmodule = build(cfg, utt_list, trace_ids, weights, None if feat is None else feat["mean"])
    trainer = Trainer(
        num_nodes=1, accelerator="auto", devices=1,
        limit_test_batches=cfg.get("limit_test_batches") or 1.0,
    )
    results = trainer.test(model=modelmodule, dataloaders=dataloader)
    metrics = results[0] if results else {}

    rows = modelmodule.rows
    edits = sum(r["edit_distance"] for r in rows)
    ref_chars = sum(r["ref_len"] for r in rows)
    frames = sum(r["n_frames"] for r in rows)
    if (edits, ref_chars, frames) != (
        modelmodule.total_edit_distance, modelmodule.total_length, modelmodule.total_frames
    ):
        raise RuntimeError("per-utterance rows do not sum to the aggregate totals")

    with open(out_csv, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_traces, "x", encoding="utf-8") as f:
        json.dump({"arm": cfg.exp_name, "snr_target": snr, "forced_variant": variant,
                   "note": GATE_NOTE, "gate_w_audio": modelmodule.traces}, f)

    noise_path = cfg.decode.get("noise_filename")
    meta = {
        "arm": cfg.exp_name,
        "forced_variant": variant,
        "force_gate": list(weights),
        "force_audio_feat": os.path.abspath(feat_path) if feat_path else None,
        "force_audio_feat_sha256": _sha256(feat_path) if feat_path else None,
        "force_audio_feat_checkpoint_sha256": feat["checkpoint_sha256"] if feat else None,
        "force_audio_feat_n_utterances": feat["n_utterances"] if feat else None,
        "force_audio_feat_smoke": feat["smoke"] if feat else None,
        "note": GATE_NOTE,
        "smoke": smoke,
        "snr_target": snr,
        "noise_filename": os.path.abspath(noise_path) if noise_path else None,
        "noise_sha256": _sha256(noise_path) if noise_path else None,
        "noise_seed": cfg.decode.noise_seed,
        "pretrained_model_path": os.path.abspath(cfg.pretrained_model_path),
        "checkpoint_sha256": checkpoint_sha256,
        "fusion_gate_freeze": bool(cfg.model.audiovisual_backbone.fusion_gate_freeze),
        "dataset_root": cfg.data.dataset.root_dir,
        "test_file": cfg.data.dataset.test_file,
        "n_utterances": len(rows),
        "limit_test_batches": cfg.get("limit_test_batches"),
        "cer_logged": metrics.get("cer"),
        # lightning_av.py accumulates the weights fuse() returned, i.e. the forced ones.
        "gate_w_audio_logged_forced": metrics.get("gate_w_audio"),
        "gate_w_audio_own_from_rows": (sum(r["gate_w_audio_mean"] * r["n_frames"] for r in rows) / frames
                                       if frames else None),
        "cer_from_rows": edits / ref_chars if ref_chars else None,
        "edit_distance_total": edits,
        "ref_chars_total": ref_chars,
        "frames_total": frames,
        "trace_utterances": trace_ids,
        "eval_log_dir": trainer.log_dir,
        "git": git,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_meta, "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logging.info("wrote %s (+ traces, meta)", out_csv)


if __name__ == "__main__":
    main()
