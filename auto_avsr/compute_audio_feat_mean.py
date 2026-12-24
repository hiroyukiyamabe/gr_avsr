"""Per-dimension mean of one arm's audio-encoder output, for variant M of the
forced-weight test (CLAUDE.md section 5.3). Inference only.

Runs the arm's own ``aux_encoder`` (model_avg_10.pth, strict load, eval mode) over
every utterance of the ROHAN **train** split (never val or test), through the same
AVDataset code path as evaluation: audio cut or padded to 640 x video frames, then
the test-time audio transform with no noise (instance layer norm only) and no
augmentation. Averages over all frames.

Limitation: training audio had babble mixed in (and AdaptiveTimeMask), so this is
the clean-audio mean, not the mean of what the encoder saw in training.

Writes <feat_out_dir>/<exp_name>/audio_feat_mean.pt (refuses to overwrite);
feat_out_dir defaults to <exp_dir>/forced_weight. Real runs refuse a dirty git tree
(untracked eval logs under auto_avsr/lightning_logs/ excepted). Smoke tests pass
+smoke=true, +feat_out_dir=<dir outside the repo> and optionally +feat_limit=<n>.

    python compute_audio_feat_mean.py +experiment=rohan_avsr_fixed exp_dir=exp `
      exp_name=rohan_avsr_3448_gated pretrained_model_path=exp/rohan_avsr_3448_gated/model_avg_10.pth `
      transfer_frontend=false model.audiovisual_backbone.fusion_gate_freeze=false +data.num_workers=2
"""
import datetime
import hashlib
import logging
import os

import hydra
import torch

from datamodule.av_dataset import AVDataset
from datamodule.transforms import AudioTransform, VideoTransform
from eval_chunk_sweep import REPO_ROOT, _git_state
from eval_sweep_utt import _sha256
from lightning_av import ModelModule

LIMITATION = ("clean-audio mean: training audio had babble mixed in (and AdaptiveTimeMask), "
              "so this is not the mean of what the encoder saw in training")


def label_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg):
    if cfg.data.modality != "audiovisual":
        raise ValueError("compute_audio_feat_mean.py is for the audiovisual arms only")
    ds_args = cfg.data.dataset
    rate_ratio = getattr(ds_args, "rate_ratio", 640)
    if rate_ratio != 640:
        raise ValueError("16 kHz / rate_ratio 640 only (CLAUDE.md section 3)")
    split_file = ds_args.train_file
    if split_file in (ds_args.val_file, ds_args.test_file) or "train" not in split_file:
        raise ValueError(f"the mean must come from the train split only, got {split_file}")

    smoke = bool(cfg.get("smoke") or False)
    limit = cfg.get("feat_limit")
    out_root = os.path.abspath(cfg.get("feat_out_dir") or os.path.join(cfg.exp_dir or ".", "forced_weight"))
    out_path = os.path.join(out_root, cfg.exp_name, "audio_feat_mean.pt")
    if os.path.exists(out_path):
        raise FileExistsError(f"refusing to overwrite {out_path}")
    git = _git_state()
    if smoke:
        if os.path.commonpath([out_root, REPO_ROOT]) == REPO_ROOT:
            raise ValueError("smoke runs must write outside the repo (+feat_out_dir=<scratch dir>)")
    else:
        if git["dirty"] is not False:
            raise RuntimeError(f"git tree is not clean (CLAUDE.md 5.3): {git['dirty_paths']}")
        if limit:
            raise ValueError("real runs use the whole train split; feat_limit is for smoke tests")

    label_path = os.path.join(ds_args.root_dir, ds_args.label_dir, split_file)
    dataset = AVDataset(
        root_dir=ds_args.root_dir,
        label_path=label_path,
        subset="train",  # only names the split; the transforms below are the test-time ones
        modality="audiovisual",
        audio_transform=AudioTransform("test", snr_target=None, sample_rate=rate_ratio * 25),
        video_transform=VideoTransform("test"),
        rate_ratio=rate_ratio,
    )
    n_utts = min(len(dataset), int(limit)) if limit else len(dataset)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, range(n_utts)), batch_size=None,
        num_workers=cfg.data.get("num_workers", 0),
    )

    module = ModelModule(cfg)
    module.model.load_state_dict(
        torch.load(cfg.pretrained_model_path, map_location=lambda storage, loc: storage)
    )
    encoder = module.model.aux_encoder.cuda().eval()

    total, frames, seen = None, 0, 0
    with torch.no_grad():
        for sample in loader:
            n = sample["video"].shape[0]
            if sample["audio"].shape[0] != rate_ratio * n:
                raise RuntimeError(f"utterance {seen}: audio {sample['audio'].shape[0]} samples vs {rate_ratio} x {n}")
            feat, _ = encoder(sample["audio"].unsqueeze(0).cuda(), None)  # [1, T, 768]
            if feat.shape[1] != n:
                raise RuntimeError(f"utterance {seen}: {feat.shape[1]} encoder frames vs {n} video frames")
            s = feat[0].double().sum(dim=0).cpu()
            total = s if total is None else total + s
            frames += n
            seen += 1
    if seen != n_utts:
        raise RuntimeError(f"saw {seen} utterances, expected {n_utts}")
    mean = (total / frames).float()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "mean": mean,
        "dim": int(mean.numel()),
        "n_frames": frames,
        "n_utterances": seen,
        "split": "train",
        "label_file": os.path.abspath(label_path),
        "label_file_sha256": label_sha256(label_path),
        "dataset_root": ds_args.root_dir,
        "arm": cfg.exp_name,
        "pretrained_model_path": os.path.abspath(cfg.pretrained_model_path),
        "checkpoint_sha256": _sha256(cfg.pretrained_model_path),
        "transform": "AVDataset audiovisual path: cut_or_pad to 640 x video frames, AudioTransform('test', snr_target=None): instance layer norm only",
        "limitation": LIMITATION,
        "smoke": smoke,
        "feat_limit": limit,
        "git": git,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_path, "xb") as f:
        torch.save(payload, f)
    logging.info("wrote %s (%d utterances, %d frames)", out_path, seen, frames)


if __name__ == "__main__":
    main()
