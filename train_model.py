"""
MaalHub Scan – step 2: train the CNN
Transfer learning with MobileNetV2 (ImageNet weights) on the images in data/<product>/.
Saves the model to model/maalhub_scan.pt and an evaluation report to reports/.

Run:   python train_model.py                 (about 15-40 min on a normal laptop CPU)
       python train_model.py --img-size 160   (faster, slightly less accurate)
"""
import argparse, os, time, json, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data'); ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--epochs1', type=int, default=5, help='epochs training only the new classifier')
    ap.add_argument('--epochs2', type=int, default=5, help='epochs fine-tuning the last blocks')
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--seed', type=int, default=62)
    ap.add_argument('--no-pretrained', action='store_true', help='(testing only) start from random weights')
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(os.cpu_count() or 1)
    os.makedirs('model', exist_ok=True); os.makedirs('reports', exist_ok=True)

    # ---------------- data: stratified 70 / 15 / 15 split ----------------
    tf_train = transforms.Compose([transforms.RandomResizedCrop(a.img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                                   transforms.RandomRotation(15), transforms.ColorJitter(0.3, 0.3, 0.2),
                                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tf_eval = transforms.Compose([transforms.Resize((a.img_size, a.img_size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ds_train, ds_eval = datasets.ImageFolder(a.data, tf_train), datasets.ImageFolder(a.data, tf_eval)
    classes = ds_train.classes; targets = np.array(ds_train.targets); rng = np.random.default_rng(a.seed)
    tr, va, te = [], [], []
    for c in range(len(classes)):
        idx = rng.permutation(np.where(targets == c)[0]); n1, n2 = int(.7*len(idx)), int(.85*len(idx))
        tr += idx[:n1].tolist(); va += idx[n1:n2].tolist(); te += idx[n2:].tolist()
    print("Products:", classes); print(f"Images: {len(targets)}  train {len(tr)}  val {len(va)}  test {len(te)}")
    dl_tr = DataLoader(Subset(ds_train, tr), a.batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(Subset(ds_eval, va), a.batch, num_workers=0); dl_te = DataLoader(Subset(ds_eval, te), a.batch, num_workers=0)

    # ---------------- model: MobileNetV2 + new classifier ----------------
    weights = None if a.no_pretrained else models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.last_channel, len(classes)))

    def run(loader, opt=None):
        model.train(opt is not None); tot = cor = n = 0
        with torch.set_grad_enabled(opt is not None):
            for x, y in loader:
                out = model(x); loss = F.cross_entropy(out, y, label_smoothing=0.05)
                if opt: opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()*len(y); cor += (out.argmax(1) == y).sum().item(); n += len(y)
        return tot/n, cor/n

    H = {'tl': [], 'ta': [], 'vl': [], 'va': []}; best = (-1, None); t0 = time.time()
    stages = [('Stage 1: train classifier (backbone frozen)', a.epochs1, 1e-3, 0), ('Stage 2: fine-tune last 4 blocks', a.epochs2, 1e-4, 4)]
    for title, epochs, lr, unfreeze in stages:
        print("\n" + title)
        for p in model.features.parameters(): p.requires_grad = False
        if unfreeze:
            for p in model.features[-unfreeze:].parameters(): p.requires_grad = True
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        for ep in range(1, epochs + 1):
            tl, ta = run(dl_tr, opt); vl, vacc = run(dl_va)
            for k, v in zip(H, (tl, ta, vl, vacc)): H[k].append(v)
            print(f"  epoch {ep}/{epochs}  train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {vacc:.4f}  ({time.time()-t0:.0f} s)")
            if vacc > best[0]: best = (vacc, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1]); print(f"\nBest validation accuracy {best[0]:.4f} – training time {time.time()-t0:.0f} s")

    # ---------------- test evaluation & report ----------------
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl_te: P.append(torch.softmax(model(x), 1)); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy(); pred = P.argmax(1); acc = (pred == Y).mean()
    rep = classification_report(Y, pred, target_names=classes, digits=4, zero_division=0)
    print(f"\nTEST ACCURACY: {acc:.4f}\n{rep}")
    open('reports/metrics.txt', 'w').write(f"MaalHub Scan – test results\nTest images: {len(Y)}\nTest accuracy: {acc:.4f}\n\n{rep}")
    e = range(1, len(H['tl']) + 1); fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(e, H['tl'], 'o-', label='train'); ax[0].plot(e, H['vl'], 's--', label='validation'); ax[0].set_title('Loss')
    ax[1].plot(e, H['ta'], 'o-', label='train'); ax[1].plot(e, H['va'], 's--', label='validation'); ax[1].set_title('Accuracy')
    for x_ in ax: x_.axvline(a.epochs1 + .5, color='grey', ls=':'); x_.set_xlabel('epoch'); x_.legend(); x_.grid(alpha=.3)
    plt.tight_layout(); plt.savefig('reports/training_curves.png', dpi=120); plt.close()
    cm = confusion_matrix(Y, pred, labels=range(len(classes))); plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap='Blues')
    plt.xticks(range(len(classes)), classes, rotation=45); plt.yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)): plt.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
    plt.xlabel('predicted'); plt.ylabel('true'); plt.title(f'Confusion matrix (test accuracy {acc:.2%})'); plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=120); plt.close()
    torch.save({'state_dict': model.state_dict(), 'classes': classes, 'img_size': a.img_size, 'mean': MEAN, 'std': STD,
                'test_accuracy': float(acc)}, 'model/maalhub_scan.pt')
    print("Saved model/maalhub_scan.pt and reports/. Next step:  python app.py")

if __name__ == '__main__':
    main()
