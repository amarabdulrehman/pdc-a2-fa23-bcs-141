# FA23-BCS-141 — CSC334 Assignment 2 (save as FA23-BCS-141.pdf, ≤ 6 pages, ≥ 8 screenshots)

## Architecture
Insert `docs/architecture.png`. A push of `data/batch_XX.csv` to GitHub fires the webhook; the Jenkins Freestyle job
uploads the batch as a new version of the private Kaggle dataset `fa23-bcs-141-batches`, starts the `train.py` kernel on
GPU T4 x2, polls it, downloads `model.pt` + `metrics.json`, and compares the new test accuracy with `GET /accuracy` of the
running container. Only a better model is saved as a new checkpoint version, built into a Docker image, pushed as
`:latest` and `:build-N`, and redeployed; otherwise the build prints "model rejected" and changes nothing.
Parallelism: ResNet-50 is trained data-parallel (`nn.DataParallel`) on 2 GPUs with mixed precision (AMP) and 4 data-loader worker processes.

## Jenkins
Screenshots: (1) SCM (Git URL + branch), (2) Build Triggers (GitHub hook), (3) Build Environment (credential bindings),
(4) Execute shell step, (5) GitHub webhook page (green tick), (6) Security → Authorization.
Paste `jenkins/build.sh`.

## Dockerfile
Paste `Dockerfile` and `kaggle/kernel-metadata.json`. Screenshot (7): Docker Hub repo showing `latest` and `build-N` tags.
Screenshot (8): `curl /accuracy` and `curl -F image=@x.jpg /predict` output.

## Console log
Screenshot(s) (9–10) + pasted text of one complete build's console output (from "New batch" to "model deployed"/"model rejected").

## Speedup
| Measurement | Value |
|---|---|
| First full training, Kaggle run time (`first_run_kaggle_minutes`) | __ min (train_minutes __ ) |
| Retrain, Kaggle run time (`retrain_kaggle_minutes`) | __ min |
| One epoch on 1 GPU (`epoch_sec_1gpu`) | __ s |
| One epoch on 2 GPUs (`epoch_sec_2gpu`) | __ s |
| Speedup = 1-GPU / 2-GPU | __ × (efficiency = speedup / 2 = __ %) |

Discussion: speedup is below the ideal 2× because DataParallel scatters inputs and gathers outputs through GPU 0 every
step and replicates the model each forward pass, and JPEG decoding/augmentation on Kaggle's 4 CPU cores limits how fast
both GPUs can be fed. The retrain is ~__× cheaper than the first run because it starts from the checkpoint and uses
~31k images × 5 epochs instead of 70.7k × 18. Screenshot (11): Kaggle kernel log showing "GPUs available: 2" and epoch times.
