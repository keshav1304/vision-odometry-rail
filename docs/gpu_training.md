# Training on a rented GPU

Checklist for running SegFormer training on a rented Linux GPU (RunPod is shown; other providers work the same way). Only RailSem19 (about 5 GB) needs to travel. RAIL-BENCH stays on the Mac for evaluation.

> **RailSem19 license:** the images aren't anonymized and may not be shared. Copying them to a machine *you* rent is fine. Don't use peer-to-peer hosts (e.g. Vast.ai community machines), public buckets, or Kaggle/Hugging Face datasets.

## 0. One-time: SSH key
RunPod → Settings → SSH Public Keys → paste `~/.ssh/id_ed25519.pub` (create the key with `ssh-keygen -t ed25519` if you don't have one).

## 1. On the Mac: pack the data
```bash
bash scripts/remote/pack_railsem19.sh          # -> outputs/railsem19_train.tar (~5 GB)
```

## 2. Create the machine
- **Network volume** (Storage → Network Volumes): about 20 GB, in a region that has your GPU. It keeps the data and checkpoints between sessions, so you upload once.
- **Pod**: Secure Cloud, **RTX 4090 or L40S (24 GB+)**, a PyTorch template, with the network volume attached at `/workspace`.
- Copy the pod's SSH command from "Connect" (host and port).

## 3. Upload the data (once per volume)
```bash
rsync -P -e 'ssh -p <PORT> -i ~/.ssh/id_ed25519' outputs/railsem19_train.tar root@<HOST>:/workspace/
```
`-P` shows progress and resumes if the upload is interrupted (run the same command again).

## 4. On the pod: code + setup
```bash
ssh root@<HOST> -p <PORT> -i ~/.ssh/id_ed25519
cd /workspace
git clone git@github.com:<you>/vision-odometry-rail.git   # or https + a token
cd vision-odometry-rail
bash scripts/remote/setup_gpu_box.sh               # GPU info, uv, data, checks, benchmark, smoke run
```
The repo is private, so the pod needs access. Either add the pod's SSH key as a GitHub deploy key (read-only), or clone over HTTPS with a fine-grained token.

Check the benchmark output: pick the largest batch size that fits, and confirm the estimated time for 20k iterations.

## 5. Train (inside tmux)
```bash
tmux new -s train
# head-only baseline (short):
uv run python scripts/train_segformer.py --name b2_headonly --freeze-encoder --max-iters 4000 --batch-size 8 --num-workers 8
# full fine-tune:
uv run python scripts/train_segformer.py --name b2_full --batch-size 8 --num-workers 8
```
Detach with `Ctrl-b d`; reattach with `tmux attach -t train`. Watch progress with `tail -f /workspace/outputs/segformer/b2_full/log.csv`.

## 6. Copy results back to the Mac
```bash
rsync -P -e 'ssh -p <PORT> -i ~/.ssh/id_ed25519' \
  root@<HOST>:/workspace/outputs/segformer/ outputs/segformer/
```
Each run folder holds `config.json`, `log.csv`, `best.pt` (~110 MB) and `last.pt`.

## 7. Stop the pod
**Stop or terminate the pod as soon as training finishes.** You're billed while it runs. The network volume (data and outputs) survives, at a small monthly storage cost. Delete the volume when the project is done.

## Troubleshooting
- **CUDA out of memory**: lower `--batch-size` (8 → 4), or use `--input-hw 512 896`.
- **GPU sitting idle** (`nvidia-smi` shows low utilization): data loading is the bottleneck, so raise `--num-workers`.
- **Torch can't see CUDA**: check that `uv run python -c "import torch; print(torch.cuda.is_available())"` prints `True`. If not, the pod image's driver may be too old for the installed torch; pick a newer template.
