from time import perf_counter
started = perf_counter()
from pathlib import Path
from datetime import datetime, timezone
import json, os, platform, random, re, uuid
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models import resnet18
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
import sklearn
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

EXP = "001-resnet18-film"
SEED, EPOCHS, BATCH, SIZE, LR = 42, 18, 64, 160, 0.001
ROOT = None  # например Path("/kaggle/input/competitions/my-contest")
IMAGE_TEMPLATE = None  # например "images/{image_id:06d}.png", относительно ROOT
COLUMNS = {}  # например {"image": "img_name", "type": "statement_type"}
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
print(device)

if ROOT is None:
    parents = [p.parent for p in Path("/kaggle/input").rglob("train.csv")
               if (p.parent / "test.csv").exists()]
    if len(parents) != 1:
        raise ValueError(f"Укажите ROOT, найдено каталогов: {parents}")
    ROOT = parents[0]
ROOT = Path(ROOT)
train = pd.read_csv(ROOT / "train.csv")
val = pd.read_csv(next(ROOT / n for n in ("val.csv", "validation.csv") if (ROOT / n).exists()))
test = pd.read_csv(ROOT / "test.csv")
def column(key, choices):
    name = COLUMNS.get(key) or next((s for s in choices if s in train), None)
    if name not in train:
        raise ValueError(f"Настройте COLUMNS[{key!r}]. Столбцы: {list(train)}")
    return name
img = column("image", ["image_path", "image_filename", "image", "image_id", "filename"])
cap = column("caption", ["caption", "text", "statement"])
typ = column("type", ["statement_type", "type", "category", "caption_type"])
target = column("label", ["label", "target"])
for frame in [train, val]:
    assert set(frame[target].unique()) == {0, 1}
from collections import defaultdict
index = defaultdict(list)
for path in ROOT.rglob("*"):
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        index[path.stem].append(path)
        match = re.search(r"(\d+)$", path.stem)
        if match and str(int(match[1])) != path.stem:
            index[str(int(match[1]))].append(path)

def resolve(row, split):
    if IMAGE_TEMPLATE:
        return ROOT / IMAGE_TEMPLATE.format(split=split, **row)
    value = str(row[img])
    direct = ROOT / value
    if direct.is_file():
        return direct
    found = index[Path(value).stem]
    if len(found) > 1:
        found = [p for p in found if split in p.parts or split in p.stem.lower()]
    if len(found) != 1:
        raise ValueError(f"Неоднозначное имя или файл отсутствует: {value}. Задайте IMAGE_TEMPLATE.")
    return found[0]

def words(s):
    return re.findall(r"[a-z]+|\d+|[^\w\s]", str(s).lower())
vocab = {w: i+2 for i,w in enumerate(sorted({w for s in train[cap] for w in words(s)}))}
transform = Compose([Resize((SIZE, SIZE)), ToTensor(), Normalize([.485,.456,.406],[.229,.224,.225])])
class Pairs(Dataset):
    def __init__(self, frame, split):
        self.paths = [resolve(r, split) for r in frame.to_dict("records")]
        self.tokens = [torch.tensor([vocab.get(w,1) for w in words(s)] or [1]) for s in frame[cap]]
        self.labels = frame[target].values if split != "test" else np.zeros(len(frame))
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return transform(im.convert("RGB")), self.tokens[i], self.labels[i]

def collate(rows):
    images, tokens, labels = zip(*rows)
    return torch.stack(images), nn.utils.rnn.pad_sequence(tokens,batch_first=True), torch.tensor(labels,dtype=torch.float)
def loader(frame, split):
    return DataLoader(Pairs(frame,split), batch_size=BATCH, shuffle=split=="train",
                      num_workers=2, collate_fn=collate, persistent_workers=True)
tr, va = loader(train,"train"), loader(val,"val")
print(len(train), len(val), len(test), "train/val shared images:", len(set(tr.dataset.paths)&set(va.dataset.paths)))

class FilmNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = resnet18(weights=None)  # offline, обучаем с нуля
        self.vision = nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool,r.layer1,r.layer2)
        self.emb = nn.Embedding(len(vocab)+2,64,padding_idx=0)
        self.gru = nn.GRU(64,96,batch_first=True)
        self.project = nn.Conv2d(130,96,1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(96,96,3,padding=1),nn.BatchNorm2d(96)) for _ in range(2)])
        self.mods = nn.ModuleList([nn.Linear(96,192) for _ in self.blocks])
        self.head = nn.Sequential(nn.Linear(288,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,1))
    def forward(self, image, tokens):
        seq,_ = self.gru(self.emb(tokens))
        q = seq[torch.arange(len(seq),device=seq.device),tokens.ne(0).sum(1)-1]
        x = self.vision(image)
        h,w = x.shape[-2:]
        coords = torch.stack(torch.meshgrid(torch.linspace(-1,1,h,device=x.device),
                                            torch.linspace(-1,1,w,device=x.device),indexing="ij"))
        x = self.project(torch.cat([x,coords.expand(len(x),-1,-1,-1)],1))
        for block,mod in zip(self.blocks,self.mods):
            scale,bias = mod(q)[:,:,None,None].chunk(2,dim=1)
            x = x + torch.relu(block(x)*(1+scale)+bias)
        # При фиксированном размере карты mean эквивалентен сумме с постоянным масштабом.
        return self.head(torch.cat([x.mean((2,3)),x.amax((2,3)),q],1)).flatten()

model = FilmNet().to(device)
opt = torch.optim.AdamW(model.parameters(),lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
loss_fn = nn.BCEWithLogitsLoss()
@torch.inference_mode()
def predict(dl):
    model.eval()
    return np.concatenate([model(x.to(device),t.to(device)).double().sigmoid().cpu().numpy() for x,t,_ in dl])

history, best_auc = [], -1
for epoch in range(1,EPOCHS+1):
    tick = perf_counter()
    model.train()
    for x,t,y in tr:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x.to(device),t.to(device)),y.to(device))
        loss.backward()
        opt.step()
    scheduler.step()
    probs = predict(va)
    auc = float(roc_auc_score(val[target],probs))
    history.append(dict(epoch=epoch,auc=auc,seconds=round(perf_counter()-tick,2)))
    if auc > best_auc:
        best_auc, best_epoch, best_probs = auc, epoch, probs.copy()
        best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    print(history[-1],flush=True)

model.load_state_dict(best)
pred = predict(loader(test,"test"))
assert test.id.notna().all() and test.id.is_unique and np.isfinite(pred).all()
out = Path(os.environ.get("EXPERIMENT_OUTPUT", "."))
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id":test.id,"label":pred}).to_csv(out/"final_submission.csv",index=False)
elapsed = perf_counter()-started
def metrics(y,p):
    return dict(n=len(y), positives=int(np.sum(y)), auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
                accuracy=float(accuracy_score(y,p>=.5)), log_loss=float(log_loss(y,p,labels=[0,1])))
run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
report = dict(code_commit=os.environ.get("EXPERIMENT_COMMIT"), experiment=EXP, run=run, architecture="ResNet18 through layer2 + GRU + 2 FiLM blocks, random init",
              fit_split="train", selection="highest validation ROC-AUC", seed=SEED, batch=BATCH,
              epochs=EPOCHS, size=SIZE, learning_rate=LR, best_epoch=best_epoch, history=history,
              validation=metrics(val[target],best_probs),
              by_type={str(k):metrics(val.loc[ix,target],best_probs[ix]) for k,ix in val.groupby(typ).groups.items()},
              runtime_seconds=round(elapsed,2), within_50_minutes=elapsed<=3000,
              peak_vram_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,
              device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",
              versions=dict(python=platform.python_version(),torch=str(torch.__version__),torchvision=torchvision.__version__,
                            numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__))
report_path = out / "report.json"
report_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
print(report_path,report["validation"], "seconds:", round(elapsed))
