# pdc-a2-fa23-bcs-141 — Food-101 multi-GPU training + Jenkins retraining pipeline

CSC334 Assignment 2 · Amar Abdur Rehman · FA23-BCS-141

| Path | What |
|---|---|
| `config/<roll>.json` | your emailed config (seed, fractions) |
| `split.py` | instructor's split script (unchanged) |
| `kaggle/train.py` | Kaggle script: first run = ResNet-50 on full train.txt (18 epochs, 2×T4 DataParallel, AMP); later runs = load checkpoint, 5 epochs on batch + 30,000 train images |
| `kaggle/kernel-metadata.json` | GPU + internet on, Food-101 + batches + checkpoint datasets, `machine_shape: NvidiaTeslaT4` |
| `app/main.py` | FastAPI: `GET /accuracy`, `POST /predict` (field `image`) |
| `Dockerfile` | CPU-only PyTorch image with `model.pt` + `metrics.json` baked in |
| `jenkins/build.sh` | the Jenkins "Execute shell" pipeline (batch → Kaggle → poll → download → gate → deploy) |
| `jenkins/bootstrap.sh` | one-time Part-I run (datasets, first training, first image + container) |
| `jenkins/setup_vm.sh` | installs Docker, Jenkins, Java 21, Kaggle CLI on Ubuntu 24.04 |

The split is computed **inside the Kaggle kernel** with this same `split.py`, so you never download the 5 GB dataset. The kernel also saves `train.txt`/`test.txt` to its output (bootstrap copies them into the repo).

## Step-by-step

**0. Accounts (do once).** Kaggle account with phone verification (needed for GPU + internet). Kaggle → Settings → API → *Create New Token* (gives username + key). Docker Hub: create **public** repo `fa23-bcs-141-food101` and an access token (Read/Write/Delete). GitHub: create repo `pdc-a2-fa23-bcs-141`, add `qasimalik@gmail.com` as collaborator.

**1. Repo.** Put the emailed config file in `config/` (keep its name). Replace `amarabdulrehman` in `kaggle/kernel-metadata.json` with your Kaggle username. Commit and push.

**2. VM.** AWS EC2 Ubuntu 24.04, **t3.medium (4 GB)**, 30 GB disk, security group inbound 22, 8000, 8080. Then:
```bash
git clone https://github.com/<you>/pdc-a2-fa23-bcs-141.git && cd pdc-a2-fa23-bcs-141
bash jenkins/setup_vm.sh        # log out and back in once (docker group)
```

**3. Part-I (first training + deploy, ~1–1.5 h).**
```bash
export KAGGLE_USERNAME=... KAGGLE_KEY=... DOCKER_USER=... DOCKER_TOKEN=...
bash jenkins/bootstrap.sh
curl localhost:8000/accuracy
curl -F image=@some.jpg localhost:8000/predict
git add train.txt test.txt && git commit -m "split" && git push     # optional, for evidence
```
Check `metrics.json`: `gpus` must be 2 and `train_minutes` between 30 and 90 (if it is < 30, raise `FIRST_EPOCHS` to 20; if > 85, lower it to 15 and rerun). `epoch_sec_1gpu` / `epoch_sec_2gpu` and `first_run_kaggle_minutes` are your Speedup numbers.

**4. Jenkins job** (`http://<vm-ip>:8080`, install suggested plugins incl. *GitHub* and *Credentials Binding*).
- Manage Jenkins → Credentials → add two *Username with password*: `kaggle` (username = Kaggle username, password = API key) and `dockerhub` (Docker Hub user + token).
- New Item → Freestyle `pdc-a2`:
  - Source Code Management: Git, repo URL, branch `*/main`.
  - Build Triggers: **GitHub hook trigger for GITScm polling**.
  - Build Environment: **Use secret text(s) or file(s)** → *Username and password (separated)*: `kaggle` → `KAGGLE_USERNAME` / `KAGGLE_KEY`; `dockerhub` → `DOCKER_USER` / `DOCKER_TOKEN`.
  - Build Steps → Execute shell: `bash jenkins/build.sh`
- GitHub repo → Settings → Webhooks → `http://<vm-ip>:8080/github-webhook/`, content type `application/json`, push events.
- Manage Jenkins → Security → Authorization: **Logged-in users can do anything** + tick **Allow anonymous read access**.

**5. Test the loop yourself.** Make a small batch from your own train.txt and push it:
```bash
python3 -c "import random;L=open('train.txt').read().split();print('image_id,label');[print(f'{i},{i.split(\"/\")[0]}') for i in random.sample(L,1000)]" > data/batch_test.csv
git add data/batch_test.csv && git commit -m "test batch" && git push
```
The build should end with `model deployed` or `model rejected`. Keep the VM, Jenkins and the container running until grading is over.
