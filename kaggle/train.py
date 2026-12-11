"""Food-101 trainer for Kaggle (GPU T4 x2).

First run  (checkpoint dataset has no model.pt): ImageNet ResNet-50 -> all of train.txt, FIRST_EPOCHS epochs.
Later runs (checkpoint dataset has model.pt):    load it -> 5 epochs on new batch rows + 30,000 random train.txt images.
Always evaluates top-1 accuracy on test.txt and writes /kaggle/working/{model.pt, metrics.json}.
"""
import os, sys, csv, json, glob, time, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

T0 = time.time()
STUDENT_ID = "FA23-BCS-141"
FIRST_EPOCHS, RETRAIN_EPOCHS, RETRAIN_SAMPLE = 16, 5, 30000
TRAIN_RES = 160                   # train at 160 px, test/serve at 224 px (FixRes-style; ~2x less compute on T4)
BATCH = 128                       # global batch (64 per GPU with DataParallel)
WORKERS = os.cpu_count() or 4
OUT = "/kaggle/working"
IN = "/kaggle/input"
SEED = 141
random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True


def walk_find(test):
    """Return the first directory under /kaggle/input for which test(dir, files) is true (skips images/)."""
    for root, dirs, files in os.walk(IN):
        dirs[:] = [d for d in dirs if d != "images"]
        if test(root, files):
            return root
    raise FileNotFoundError("dataset not found under /kaggle/input")


FOOD = walk_find(lambda r, f: os.path.isfile(os.path.join(r, "meta", "classes.txt")) and os.path.isdir(os.path.join(r, "images")))
DATA = walk_find(lambda r, f: "current_batch.txt" in f)
CKPT = walk_find(lambda r, f: "CHECKPOINT.md" in f)
NGPU = torch.cuda.device_count()
print(f"Food-101: {FOOD}\nData: {DATA}\nCheckpoint: {CKPT}")
print(f"GPUs available: {NGPU} -> {[torch.cuda.get_device_name(i) for i in range(NGPU)]}", flush=True)
assert NGPU >= 1, "No GPU - enable GPU T4 x2"

# ---- split (same split.py the instructor uses) ----
sys.path.insert(0, DATA)
from split import split  # noqa: E402
cfg = next(json.load(open(p)) for p in glob.glob(os.path.join(DATA, "*.json")) if "seed" in json.load(open(p)))
train_ids, test_ids, _ = split(cfg["seed"], FOOD, cfg["train_frac"], cfg["test_frac"])
open(f"{OUT}/train.txt", "w").write("\n".join(train_ids)); open(f"{OUT}/test.txt", "w").write("\n".join(test_ids))
classes = sorted(l.strip() for l in open(os.path.join(FOOD, "meta", "classes.txt")) if l.strip())
cidx = {c: i for i, c in enumerate(classes)}
print(f"train={len(train_ids)} test={len(test_ids)} classes={len(classes)}", flush=True)
img = lambda i: os.path.join(FOOD, "images", i + ".jpg")
as_items = lambda ids: [(img(i), cidx[i.split("/")[0]]) for i in ids]

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_train = transforms.Compose([transforms.RandomResizedCrop(TRAIN_RES, scale=(0.35, 1)), transforms.RandomHorizontalFlip(),
                               transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
tf_test = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class DS(Dataset):
    def __init__(s, items, tf, fast=False): s.items, s.tf, s.fast = items, tf, fast
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        p, y = s.items[i]
        im = Image.open(p)
        if s.fast: im.draft("RGB", (TRAIN_RES, TRAIN_RES))  # cheaper JPEG decode for training only
        return s.tf(im.convert("RGB")), y


def loader(items, train):
    return DataLoader(DS(items, tf_train if train else tf_test, fast=train), batch_size=BATCH, shuffle=train,
                      num_workers=WORKERS, pin_memory=True, drop_last=train, persistent_workers=train, prefetch_factor=4)


def new_model():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, len(classes))
    return m


def run_epoch(model, dl, opt, sched, scaler, crit, dev):
    model.train(); t = time.time(); n = 0
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        n += y.numel()
    torch.cuda.synchronize()
    return time.time() - t, loss.item(), n


@torch.no_grad()
def evaluate(model, items):
    model.eval(); ok = tot = 0
    for x, y in loader(items, False):
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x.cuda(non_blocking=True).to(memory_format=torch.channels_last)).argmax(1).cpu()
        ok += (p == y).sum().item(); tot += y.numel()
    return ok / tot


def setup(model, epochs, steps, lr):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.1)
    return opt, sched, torch.amp.GradScaler("cuda"), nn.CrossEntropyLoss(label_smoothing=0.1)


ckpt_file = os.path.join(CKPT, "model.pt")
current = open(os.path.join(DATA, "current_batch.txt")).read().strip()
first = current == "none" or not os.path.isfile(ckpt_file)  # batch "none" = full first training
extra = {}

if first:
    print("MODE: first run (ImageNet-pretrained ResNet-50, full train.txt)", flush=True)
    items, epochs, lr, batch_name = as_items(train_ids), FIRST_EPOCHS, 0.015, "none"
    dl = loader(items, True)
    if NGPU >= 2:  # speedup measurement: one full epoch on a single GPU (throw-away model)
        m1 = new_model().cuda(0).to(memory_format=torch.channels_last)
        o = setup(m1, 1, len(dl), lr)
        sec, _, _ = run_epoch(m1, dl, *o, "cuda:0")
        extra["epoch_sec_1gpu"] = round(sec, 1)
        print(f"[speedup] 1-GPU epoch: {sec:.1f}s", flush=True)
        del m1, o; torch.cuda.empty_cache()
    model = new_model()
else:
    print("MODE: retrain from checkpoint", flush=True)
    ck = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert ck["classes"] == classes
    model = new_model(); model.load_state_dict(ck["state_dict"])
    prev = json.load(open(os.path.join(CKPT, "metrics.json")))
    batch_name = current
    rows = []
    with open(os.path.join(DATA, batch_name + ".csv"), newline="") as f:
        for r in csv.DictReader(f):
            iid, lab = r["image_id"].strip(), r["label"].strip()
            if lab in cidx and os.path.isfile(img(iid)): rows.append((img(iid), cidx[lab]))  # class from label column
    print(f"batch {batch_name}: {len(rows)} usable rows", flush=True)
    items = rows + as_items(random.sample(train_ids, RETRAIN_SAMPLE))
    epochs, lr = RETRAIN_EPOCHS, 0.002
    dl = loader(items, True)

model = model.cuda().to(memory_format=torch.channels_last)
if NGPU > 1:
    model = nn.DataParallel(model)  # data parallelism over both T4s
opt, sched, scaler, crit = setup(model, epochs, len(dl), lr)

t_train = time.time(); times = []
for ep in range(epochs):
    sec, loss, n = run_epoch(model, dl, opt, sched, scaler, crit, "cuda")
    times.append(sec)
    print(f"epoch {ep + 1}/{epochs}  {sec:.1f}s  {n / sec:.0f} img/s  loss {loss:.3f}", flush=True)
train_min = (time.time() - t_train) / 60

acc = evaluate(model, as_items(test_ids))
print(f"TEST top-1 accuracy: {acc:.4f}  (train {train_min:.1f} min)", flush=True)

core = model.module if isinstance(model, nn.DataParallel) else model
torch.save({"arch": "resnet50", "classes": classes, "state_dict": core.state_dict()}, f"{OUT}/model.pt")
if first:
    extra["epoch_sec_2gpu"] = round(sum(times) / len(times), 1)
    gpus, tmin, version = NGPU, round(train_min, 1), "build-0"
else:  # gpus / train_minutes always describe the first full training run
    gpus, tmin, version = prev["gpus"], prev["train_minutes"], prev["model_version"]
    extra = {k: prev[k] for k in ("epoch_sec_1gpu", "epoch_sec_2gpu", "first_run_kaggle_minutes") if k in prev}
    extra["retrain_minutes"] = round(train_min, 1)
run_min = round((time.time() - T0) / 60, 1)
extra["first_run_kaggle_minutes" if first else "retrain_kaggle_minutes"] = run_min
metrics = {"accuracy": round(acc, 4), "model_version": version, "trained_on_batch": batch_name, "gpus": gpus,
           "train_minutes": tmin, "student_id": STUDENT_ID, **extra}
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
print(json.dumps(metrics, indent=2))
