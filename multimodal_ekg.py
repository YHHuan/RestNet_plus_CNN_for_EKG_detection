"""
Multi-modal EKG Disease Detection (Pulmonary Embolism).

Architecture
------------
  Signal branch : 1D ResNet  — raw 15-lead ECG tensor  (B, 15, T)
  Image branch  : DenseNet   — EKG photo / printout     (B, 3, 224, 224)
  Fusion head   : MLP over concatenated feature vectors

Training features
-----------------
  - Label-smoothing cross-entropy
  - OneCycleLR with per-batch stepping and gradient clipping
  - Early stopping on validation accuracy
  - Ensemble of N independently seeded models
  - Interactive crop-preview before training (optional)
"""

import argparse
import os
import pickle
import random
import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

warnings.filterwarnings("ignore")


# ── Signal Branch ─────────────────────────────────────────────────────────────

class BasicBlock1D(nn.Module):
    """Residual block for 1-D convolutions."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7,
                               stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7,
                               padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.1)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.relu(self.dropout(self.bn1(out)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet1D(nn.Module):
    """Lightweight 1-D ResNet for raw ECG signal encoding."""

    def __init__(self, num_channels=15, out_features=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(num_channels, 64, kernel_size=15, stride=2,
                      padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, out_features)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_ch, out_ch, blocks, stride=1):
        layers = [BasicBlock1D(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.dropout(torch.flatten(self.avgpool(x), 1)))


# ── Image Branch ──────────────────────────────────────────────────────────────

class DenseBlock2D(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(in_channels + i * growth_rate),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels + i * growth_rate, growth_rate,
                          kernel_size=3, padding=1, bias=False),
                nn.Dropout2d(0.2),
            ))

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return torch.cat(features, dim=1)


class TransitionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class SimpleDenseNet(nn.Module):
    """Lightweight DenseNet for EKG image encoding."""

    def __init__(self, growth_rate=16, out_features=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        nf = 64
        block1 = DenseBlock2D(nf, growth_rate, 4); nf += 4 * growth_rate
        trans1 = TransitionBlock(nf, nf // 2);     nf //= 2
        block2 = DenseBlock2D(nf, growth_rate, 6); nf += 6 * growth_rate
        trans2 = TransitionBlock(nf, nf // 2);     nf //= 2
        block3 = DenseBlock2D(nf, growth_rate, 8); nf += 8 * growth_rate

        self.denseblocks = nn.Sequential(
            block1, trans1, block2, trans2, block3,
            nn.BatchNorm2d(nf), nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(nf, out_features)

    def forward(self, x):
        x = self.features(x)
        x = self.denseblocks(x)
        return self.fc(self.dropout(torch.flatten(self.avgpool(x), 1)))


# ── Fusion Model ──────────────────────────────────────────────────────────────

class MultiModalEKGModel(nn.Module):
    """Fuses 1-D signal and 2-D image features for binary PE classification."""

    def __init__(self, signal_dim=256, image_dim=256,
                 fusion_dim=512, num_classes=2):
        super().__init__()
        self.signal_encoder = ResNet1D(num_channels=15, out_features=signal_dim)
        self.image_encoder = SimpleDenseNet(growth_rate=16, out_features=image_dim)
        self.fusion = nn.Sequential(
            nn.Linear(signal_dim + image_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.BatchNorm1d(fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(self, signal, image):
        sig_feat = self.signal_encoder(signal)
        img_feat = self.image_encoder(image)
        return self.fusion(torch.cat([sig_feat, img_feat], dim=1))


# ── Dataset ───────────────────────────────────────────────────────────────────

class EKGMultiModalDataset(Dataset):
    """
    Loads ``(filename, tensor, label)`` tuples from a pkl file.

    Images are resolved under::

        image_dir / {protocol,report} / {A,B} / <filename>.jpg

    A gray 224×224 placeholder is used when an image cannot be loaded.
    The raw ECG tensor has shape ``(15, T)`` or ``(1, 15, T)`` — both accepted.
    """

    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, data_list, image_dir, augment=False,
                 crop_top=0.16, crop_bottom=0.02):
        self.data = data_list
        self.image_dir = image_dir
        self.augment = augment
        self.crop_top = crop_top
        self.crop_bottom = crop_bottom
        self.image_paths = self._build_mapping()

        self.base_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
        ])
        self.aug_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.3),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
        ])

    def _build_mapping(self):
        mapping = {}
        for sub in ("protocol", "report"):
            for machine in ("A", "B"):
                d = os.path.join(self.image_dir, sub, machine)
                if os.path.isdir(d):
                    for fname in os.listdir(d):
                        if fname.endswith(".jpg"):
                            mapping[fname] = os.path.join(d, fname)
        return mapping

    def _crop(self, img):
        w, h = img.size
        top = int(h * self.crop_top)
        bot = h - int(h * self.crop_bottom)
        return img.crop((0, top, w, bot))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename, tensor_data, label = self.data[idx]

        # Signal — accept (1, 15, T) or (15, T)
        signal = tensor_data.squeeze(0).float() \
                 if tensor_data.shape[0] == 1 else tensor_data.float()
        if self.augment:
            if random.random() > 0.5:
                signal = signal + torch.randn_like(signal) * 0.02
            if random.random() > 0.5:
                signal = signal * (1.0 + (random.random() - 0.5) * 0.2)

        # Image
        if filename in self.image_paths:
            try:
                img = Image.open(self.image_paths[filename]).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), (128, 128, 128))
        else:
            img = Image.new("RGB", (224, 224), (128, 128, 128))

        img = self._crop(img)
        img = self.aug_tf(img) if self.augment else self.base_tf(img)
        return signal, img, label


# ── Loss ──────────────────────────────────────────────────────────────────────

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, target.view(-1, 1), 1)
        one_hot = one_hot * (1 - self.smoothing) + self.smoothing / n
        return -(one_hot * F.log_softmax(pred, dim=1)).sum(dim=1).mean()


# ── Training helpers ──────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, is_train,
              scheduler=None, desc=""):
    """Unified train / eval loop.

    Returns
    -------
    avg_loss : float
    accuracy : float  (percent)
    auc      : float or None  (None during training)
    """
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    with torch.set_grad_enabled(is_train):
        for signals, images, labels in tqdm(loader, desc=desc, leave=False):
            signals = signals.to(device)
            images  = images.to(device)
            labels  = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(signals, images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if not is_train:
                probs = F.softmax(outputs, dim=1)[:, 1]
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    auc = None
    if not is_train:
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except Exception:
            auc = 0.5
    return avg_loss, accuracy, auc


def train_model(model, train_loader, val_loader,
                num_epochs=100, lr=5e-4, device="cuda", out_dir="."):
    model = model.to(device)

    train_criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    val_criterion   = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr * 10,
        epochs=num_epochs, steps_per_epoch=len(train_loader),
        pct_start=0.3, anneal_strategy="cos",
    )

    history = {k: [] for k in
               ("train_loss", "train_acc", "val_loss", "val_acc", "val_auc")}
    best_val_acc   = 0.0
    patience_count = 0
    patience       = 20
    best_path = os.path.join(out_dir, "best_model.pth")

    for epoch in range(num_epochs):
        tr_loss, tr_acc, _ = run_epoch(
            model, train_loader, train_criterion, optimizer, device,
            is_train=True, scheduler=scheduler,
            desc=f"Epoch {epoch+1}/{num_epochs} [train]",
        )
        val_loss, val_acc, val_auc = run_epoch(
            model, val_loader, val_criterion, None, device,
            is_train=False,
            desc=f"Epoch {epoch+1}/{num_epochs} [val]  ",
        )

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        print(f"Epoch [{epoch+1:3d}/{num_epochs}] "
              f"train loss {tr_loss:.4f}  acc {tr_acc:.2f}% | "
              f"val loss {val_loss:.4f}  acc {val_acc:.2f}%  AUC {val_auc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            patience_count = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_auc": val_auc,
            }, best_path)
            print(f"  → Saved best model  val_acc={val_acc:.2f}%")
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {epoch + 1}.")
                break

    return model, history


# ── Ensemble ──────────────────────────────────────────────────────────────────

def train_ensemble(train_data, val_data, image_dir,
                   num_models=3, num_epochs=100, lr=1e-3,
                   batch_size=32, num_workers=2,
                   crop_top=0.17, crop_bottom=0.04, out_dir="."):
    models, histories = [], []
    seeds = [42, 123, 456, 789, 2024][:num_models]

    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Training model {i+1}/{num_models}  (seed={seed})")
        print("="*60)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        train_ds = EKGMultiModalDataset(
            train_data, image_dir, augment=True,
            crop_top=crop_top, crop_bottom=crop_bottom)
        val_ds = EKGMultiModalDataset(
            val_data, image_dir, augment=False,
            crop_top=crop_top, crop_bottom=crop_bottom)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=True)

        model  = MultiModalEKGModel()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model, history = train_model(
            model, train_loader, val_loader,
            num_epochs=num_epochs, lr=lr, device=device, out_dir=out_dir,
        )

        ckpt = torch.load(os.path.join(out_dir, "best_model.pth"),
                          weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        save_path = os.path.join(out_dir, f"ensemble_model_{i}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"  → Ensemble model saved to {save_path}")

        models.append(model)
        histories.append(history)

    return models, histories


def ensemble_predict(models, signals, images, device):
    signals, images = signals.to(device), images.to(device)
    predictions = []
    for model in models:
        model.eval()
        with torch.no_grad():
            predictions.append(F.softmax(model(signals, images), dim=1))
    return torch.stack(predictions).mean(dim=0)


def evaluate_ensemble(models, test_loader, device):
    all_preds, all_labels, all_probs = [], [], []

    for signals, images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
        pred = ensemble_predict(models, signals, images, device)
        _, predicted = pred.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(pred[:, 1].cpu().numpy())

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.5

    print(f"\nEnsemble Test  accuracy={accuracy:.2f}%  AUC={auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=["No PE", "PE"]))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No PE", "PE"], yticklabels=["No PE", "PE"])
    plt.title("Ensemble Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    return accuracy, auc


# ── Crop preview (interactive) ────────────────────────────────────────────────

def show_crop_preview(data_list, image_dir, crop_top, crop_bottom,
                      num_samples=3):
    """Interactively preview and adjust image crop before training.

    Returns updated ``(crop_top, crop_bottom, should_continue)``."""
    print(f"\n{'='*60}")
    print(f"Image crop preview  "
          f"top={crop_top*100:.1f}%  bottom={crop_bottom*100:.1f}%")
    print("="*60)

    mapping = {}
    for sub in ("protocol", "report"):
        for machine in ("A", "B"):
            d = os.path.join(image_dir, sub, machine)
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.endswith(".jpg"):
                        mapping[f] = os.path.join(d, f)

    pool = [item for item in data_list if item[0] in mapping]
    if not pool:
        print("Warning: no matching images found — skipping preview.")
        return crop_top, crop_bottom, True

    selected = random.sample(pool, min(num_samples, len(pool)))

    while True:
        fig, axes = plt.subplots(len(selected), 2,
                                 figsize=(12, 4 * len(selected)))
        if len(selected) == 1:
            axes = axes.reshape(1, -1)

        for idx, (filename, _, _) in enumerate(selected):
            try:
                orig = Image.open(mapping[filename]).convert("RGB")
                w, h = orig.size
                top  = int(h * crop_top)
                bot  = h - int(h * crop_bottom)
                cropped = orig.crop((0, top, w, bot))

                axes[idx, 0].imshow(orig)
                axes[idx, 0].set_title(f"Original  {filename}", fontsize=9)
                axes[idx, 1].imshow(cropped)
                axes[idx, 1].set_title(
                    f"Cropped  top={crop_top*100:.1f}%  "
                    f"bot={crop_bottom*100:.1f}%", fontsize=9)
                for ax in axes[idx]:
                    ax.axis("off")
            except Exception as e:
                print(f"Error loading {filename}: {e}")

        plt.tight_layout()
        plt.show()

        resp = input(
            f"\nCrop  top={crop_top*100:.1f}%  bottom={crop_bottom*100:.1f}%"
            f"  retained={(1-crop_top-crop_bottom)*100:.1f}%\n"
            "  [Enter]    confirm and start training\n"
            "  top,bot    new ratios  e.g. 0.20,0.05\n"
            "  r          reshuffle samples\n"
            "  q          quit\n> "
        ).strip()

        if resp.lower() == "q":
            return crop_top, crop_bottom, False
        elif resp.lower() == "r":
            selected = random.sample(pool, min(num_samples, len(pool)))
        elif "," in resp:
            try:
                t, b = map(float, resp.split(",", 1))
                if 0 <= t < 1 and 0 <= b < 1 and t + b < 1:
                    crop_top, crop_bottom = t, b
                else:
                    print("Ratios must be in [0, 1) and their sum must be < 1.")
            except ValueError:
                print("Invalid format. Example: 0.16,0.02")
        else:
            break

    return crop_top, crop_bottom, True


# ── Data loading ──────────────────────────────────────────────────────────────

def prepare_data_splits(pkl_path, train_ratio=0.7, val_ratio=0.15, seed=42):
    """Load ``pkl_path`` and return stratified (train, val, test) lists."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print(f"Loaded {len(data)} samples from {pkl_path}")

    processed = [(fn, t, 1 if lbl == 1 else 0) for fn, t, lbl in data]
    class0 = [x for x in processed if x[2] == 0]
    class1 = [x for x in processed if x[2] == 1]
    print(f"Class 0 (No PE): {len(class0)}   Class 1 (PE): {len(class1)}")

    random.seed(seed)
    random.shuffle(class0)
    random.shuffle(class1)

    def split(lst):
        n = len(lst)
        a = int(n * train_ratio)
        b = int(n * (train_ratio + val_ratio))
        return lst[:a], lst[a:b], lst[b:]

    tr0, v0, te0 = split(class0)
    tr1, v1, te1 = split(class1)

    train = tr0 + tr1;  random.shuffle(train)
    val   = v0  + v1;   random.shuffle(val)
    test  = te0 + te1;  random.shuffle(test)

    print(f"Split → train {len(train)}  val {len(val)}  test {len(test)}")
    return train, val, test


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-modal EKG Pulmonary Embolism detection")
    p.add_argument("--data-path",        required=True,
                   help="Path to data_before.pkl")
    p.add_argument("--image-dir",        required=True,
                   help="Root dir containing protocol/ and report/ image subdirs")
    p.add_argument("--out-dir",          default=".",
                   help="Directory for saved checkpoints (default: .)")
    p.add_argument("--num-epochs",       type=int,   default=100)
    p.add_argument("--lr",               type=float, default=1e-3)
    p.add_argument("--batch-size",       type=int,   default=32)
    p.add_argument("--num-workers",      type=int,   default=2)
    p.add_argument("--num-ensemble",     type=int,   default=3,
                   help="Number of ensemble members (default: 3)")
    p.add_argument("--no-ensemble",      action="store_true",
                   help="Train a single model instead of an ensemble")
    p.add_argument("--crop-top",         type=float, default=0.17,
                   help="Fraction of image height removed from top (default 0.17)")
    p.add_argument("--crop-bottom",      type=float, default=0.04,
                   help="Fraction of image height removed from bottom (default 0.04)")
    p.add_argument("--show-preview",     action="store_true",
                   help="Show interactive crop preview before training")
    p.add_argument("--preview-samples",  type=int,   default=3)
    p.add_argument("--train-ratio",      type=float, default=0.7)
    p.add_argument("--val-ratio",        type=float, default=0.15)
    p.add_argument("--seed",             type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_data, val_data, test_data = prepare_data_splits(
        args.data_path, args.train_ratio, args.val_ratio, args.seed)

    crop_top, crop_bottom = args.crop_top, args.crop_bottom

    if args.show_preview:
        crop_top, crop_bottom, go = show_crop_preview(
            train_data + val_data, args.image_dir,
            crop_top, crop_bottom, args.preview_samples)
        if not go:
            print("Training cancelled.")
            return

    retained = (1 - crop_top - crop_bottom) * 100
    print(f"\nCrop  top={crop_top*100:.1f}%  "
          f"bottom={crop_bottom*100:.1f}%  retained={retained:.1f}%")

    kw_ds = dict(image_dir=args.image_dir,
                 crop_top=crop_top, crop_bottom=crop_bottom)
    kw_dl = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                 pin_memory=True)

    if args.no_ensemble:
        train_ds = EKGMultiModalDataset(train_data, augment=True,  **kw_ds)
        val_ds   = EKGMultiModalDataset(val_data,   augment=False, **kw_ds)
        train_loader = DataLoader(train_ds, shuffle=True,  **kw_dl)
        val_loader   = DataLoader(val_ds,   shuffle=False, **kw_dl)

        model = MultiModalEKGModel()
        model, _ = train_model(model, train_loader, val_loader,
                               num_epochs=args.num_epochs, lr=args.lr,
                               device=device, out_dir=args.out_dir)
        models = [model]
    else:
        models, _ = train_ensemble(
            train_data, val_data, args.image_dir,
            num_models=args.num_ensemble,
            num_epochs=args.num_epochs, lr=args.lr,
            batch_size=args.batch_size, num_workers=args.num_workers,
            crop_top=crop_top, crop_bottom=crop_bottom,
            out_dir=args.out_dir,
        )

    test_ds     = EKGMultiModalDataset(test_data, augment=False, **kw_ds)
    test_loader = DataLoader(test_ds, shuffle=False, **kw_dl)

    print(f"\n{'='*60}\nEvaluating on test set...\n{'='*60}")
    evaluate_ensemble(models, test_loader, device)
    print("\nDone.")


if __name__ == "__main__":
    main()
