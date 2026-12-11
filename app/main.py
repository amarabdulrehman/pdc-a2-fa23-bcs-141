"""Food-101 classifier service. Reads model.pt + metrics.json packaged into the image."""
import io, json, os
import torch, torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

BASE = os.environ.get("MODEL_DIR", os.path.dirname(os.path.abspath(__file__)))
METRICS = json.load(open(os.path.join(BASE, "metrics.json")))
ck = torch.load(os.path.join(BASE, "model.pt"), map_location="cpu", weights_only=True)
CLASSES = ck["classes"]
model = models.resnet50()
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ck["state_dict"])
model.eval()
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

app = FastAPI(title="Food-101 classifier")


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "field 'image' must be an image file")
    with torch.inference_mode():
        p = torch.softmax(model(TF(im).unsqueeze(0)), 1)[0]
    conf, i = p.max(0)
    return {"label": CLASSES[i.item()], "confidence": round(conf.item(), 4)}


@app.get("/")
def root():
    return {"status": "ok", "model_version": METRICS["model_version"]}
