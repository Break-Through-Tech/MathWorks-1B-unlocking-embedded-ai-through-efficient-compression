import os
# The mathworks1b env ships two OpenMP libraries (conda's and torch's); multi-threaded
# torch segfaults when both load, so pin to one thread. Must be set before torch is imported.
os.environ['OMP_NUM_THREADS'] = '1'

import copy
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader
from scipy import io, signal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Build paths from this file's location so the script runs from any working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / 'data'
OUTPUT_DIR = Path(__file__).resolve().parent     # images are saved next to this script

def load_split(name):
    data = io.loadmat(DATA_DIR / f'{name}.mat')
    X = data[f'{name}Data']                     # shape: (N, 5000)
    y = [str(label[0][0]) for label in data[f'{name}Labels']]
    return X, y

X_train, y_train = load_split('train')
X_val, y_val = load_split('val')
X_test, y_test = load_split('test')

# ----------------------------------
#
# Data Preparation
#
#----------------------------------

# main.py feeds the z-scored raw signal to its models. That does not work for an autoencoder:
# a fault is a train of impacts that starts at a different point in every window, buried in noise,
# so a small bottleneck cannot memorize where every reading goes. (Tried on these signals, a
# classifier on the code scored at chance on the validation set.)
#
# What identifies the fault is how often the impacts repeat, so we use the envelope spectrum:
#   1. Sample-wise z-score (same as main.py), removes the overall loudness of each window
#   2. Envelope: magnitude of the Hilbert transform, traces the outline of the impacts
#   3. FFT of the envelope: peaks at the impact repetition frequency and its harmonics,
#      wherever in the window the impacts started
#   4. Keep the first 100 bins and take log(1 + x) to tame the large peaks
SAMPLE_RATE = 48828             # Hz, see data/README.md
SIGNAL_LEN = 5000
N_BINS = 100                    # 100 bins x 9.8 Hz = up to ~977 Hz

def envelope_spectrum(X):
    X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    envelope = np.abs(signal.hilbert(X, axis=1))
    envelope = envelope - envelope.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(envelope, axis=1))
    return np.log1p(spectrum[:, 1:N_BINS + 1])     # bin 0 is the constant offset, skip it

S_train = envelope_spectrum(X_train)
S_val = envelope_spectrum(X_val)
S_test = envelope_spectrum(X_test)

# Standardization: ONE mean and std for all bins, computed from the training data only
# (no leakage into val/test). Scaling each bin separately would blow the quiet noise bins up
# to the same size as the fault peaks, and the autoencoder would spend its effort on noise.
train_mean = S_train.mean()
train_std = S_train.std()

# Convert to C-contiguous float32 first (torch segfaults on Fortran-ordered arrays in this env)
def to_tensor(S):
    return torch.from_numpy(np.ascontiguousarray((S - train_mean) / train_std, dtype=np.float32))

S_train_t, S_val_t, S_test_t = to_tensor(S_train), to_tensor(S_val), to_tensor(S_test)

classes = sorted(set(y_train))      # ['InnerRaceFault', 'Normal', 'OuterRaceFault']
class_to_idx = {c: i for i, c in enumerate(classes)}
y_train_t, y_val_t, y_test_t = [torch.tensor([class_to_idx[label] for label in y])
                                for y in (y_train, y_val, y_test)]


#-----------------------------------------
#
# Autoencoder model
#
#----------------------------------------

# Stage 1 (unsupervised): encoder squeezes the 100-bin spectrum into LATENT_DIM numbers and the
#                         decoder rebuilds the spectrum from them. No labels are used.
# Stage 2 (supervised):   the encoder is frozen and a single linear layer learns to classify
#                         from the code. The decoder is not needed any more.
HIDDEN_DIM = 64
LATENT_DIM = 8


class FaultAutoencoder(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(N_BINS, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, N_BINS),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class EncoderClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        self.encoder.requires_grad_(False)      # keep what the autoencoder learned
        self.fc = nn.Linear(encoder[-1].out_features, 3)

    def forward(self, x):
        return self.fc(self.encoder(x))


# Training loop used by both stages
# Keeps the weights from the epoch with the lowest validation loss
def train_model(model, criterion, X_tr, y_tr, X_va, y_va, epochs, lr, seed, batch_size=32):
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-5)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_loss, best_state, best_epoch = float('inf'), None, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_loss = criterion(model(X_tr), y_tr).item()
            va_loss = criterion(model(X_va), y_va).item()
        history.append((tr_loss, va_loss))
        if va_loss < best_loss:
            best_loss, best_state, best_epoch = va_loss, copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_state)
    return best_epoch, history

def build_and_train(seed):
    torch.manual_seed(seed)
    autoencoder = FaultAutoencoder()
    # Stage 1: the target is the input itself
    ae_epoch, ae_history = train_model(autoencoder, nn.MSELoss(), S_train_t, S_train_t,
                                       S_val_t, S_val_t, epochs=300, lr=1e-3, seed=seed)
    # Stage 2: the target is the class label
    classifier = EncoderClassifier(autoencoder.encoder)
    clf_epoch, _ = train_model(classifier, nn.CrossEntropyLoss(), S_train_t, y_train_t,
                               S_val_t, y_val_t, epochs=200, lr=1e-2, seed=seed)
    return autoencoder, classifier, ae_epoch, clf_epoch, ae_history

@torch.no_grad()
def accuracy(model, X, y):
    return (model(X).argmax(dim=1) == y).float().mean().item()


autoencoder, classifier, ae_epoch, clf_epoch, ae_history = build_and_train(seed=42)

with torch.no_grad():
    test_pred = classifier(S_test_t).argmax(dim=1)
    recon_errors = [nn.functional.mse_loss(autoencoder(S), S).item()
                    for S in (S_train_t, S_val_t, S_test_t)]
pred_labels = [classes[i] for i in test_pred.tolist()]

# Size of what would be deployed: encoder + linear layer (the decoder is only used in training)
deployed_params = sum(p.numel() for p in classifier.parameters())
total_ae_params = sum(p.numel() for p in autoencoder.parameters())

print("Autoencoder - Test Set")
print(f"Input: {SIGNAL_LEN} readings -> {N_BINS} envelope-spectrum bins -> {LATENT_DIM}-number code")
print(f"Parameters: autoencoder {total_ae_params}, deployed (encoder + classifier) {deployed_params}")
print(f"Best epoch: autoencoder {ae_epoch}, classifier {clf_epoch}")
print("Reconstruction MSE (train/val/test): " + " / ".join(f"{e:.4f}" for e in recon_errors))
print(f"Train accuracy: {accuracy(classifier, S_train_t, y_train_t):.4f}")
print(f"Val accuracy:   {accuracy(classifier, S_val_t, y_val_t):.4f}")
print(f"Test accuracy:  {accuracy(classifier, S_test_t, y_test_t):.4f}\n")
print(classification_report(y_test, pred_labels))
print("Confusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(confusion_matrix(y_test, pred_labels, labels=classes),
                   index=classes, columns=classes))
print()

# One seed can be lucky on a 102-sample test set, so repeat with a few more
SEEDS = range(5)
seed_runs = [build_and_train(seed) for seed in SEEDS]
seed_accs = [accuracy(run[1], S_test_t, y_test_t) for run in seed_runs]
print("Test accuracy over seeds 0-4: " + ", ".join(f"{a:.4f}" for a in seed_accs))
print(f"Mean {np.mean(seed_accs):.4f}, std {np.std(seed_accs):.4f}")


#-----------------------------------------
#
# Structured Pruning
#
#----------------------------------------

# Structured pruning removes whole neurons, so the weight matrices actually get smaller
# (unlike the unstructured pruning in main.py, which only sets individual weights to zero)
# At each level the same fraction is removed from the hidden layer and from the code:
#   a neuron's importance is the L2 norm of its incoming weights; the smallest ones are dropped
# Each level starts from the trained model and is evaluated two ways:
#   One-shot:  remove the neurons and evaluate straight away (no retraining)
#   Retrained: retrain the smaller model with the same two stages as before
#              (reconstruction first, then the classifier on the frozen encoder)
# The 100 inputs are not pruned, so the envelope spectrum is computed the same way at every level
PRUNE_PERCENTAGES = [0, 25, 50, 62.5, 75, 87.5, 93.75, 96.875]
RETRAIN_AE_EPOCHS = 100
RETRAIN_CLF_EPOCHS = 100

# Indices of the n neurons (rows of the weight matrix) with the largest L2 norm, in original order
def strongest(layer, n):
    return layer.weight.norm(dim=1).topk(n).indices.sort().values

# A smaller Linear layer that keeps only the chosen outputs (rows) and inputs (columns)
@torch.no_grad()
def copy_weights(new, old, outputs=slice(None), inputs=slice(None)):
    new.weight.copy_(old.weight[outputs][:, inputs])
    new.bias.copy_(old.bias[outputs])

def prune_model(autoencoder, classifier, percent):
    keep = 1 - percent / 100
    n_hidden = max(1, round(HIDDEN_DIM * keep))
    n_latent = max(1, round(LATENT_DIM * keep))

    hidden = strongest(autoencoder.encoder[0], n_hidden)
    latent = strongest(autoencoder.encoder[2], n_latent)
    dec_hidden = strongest(autoencoder.decoder[0], n_hidden)

    small = FaultAutoencoder(n_hidden, n_latent)
    copy_weights(small.encoder[0], autoencoder.encoder[0], outputs=hidden)
    copy_weights(small.encoder[2], autoencoder.encoder[2], outputs=latent, inputs=hidden)
    copy_weights(small.decoder[0], autoencoder.decoder[0], outputs=dec_hidden, inputs=latent)
    copy_weights(small.decoder[2], autoencoder.decoder[2], inputs=dec_hidden)

    small_classifier = EncoderClassifier(small.encoder)
    copy_weights(small_classifier.fc, classifier.fc, inputs=latent)
    return small, small_classifier

def retrain(small, small_classifier, seed):
    torch.manual_seed(seed)
    train_model(small, nn.MSELoss(), S_train_t, S_train_t, S_val_t, S_val_t,
                epochs=RETRAIN_AE_EPOCHS, lr=1e-3, seed=seed)
    retrained = EncoderClassifier(small.encoder)
    retrained.fc.load_state_dict(small_classifier.fc.state_dict())
    train_model(retrained, nn.CrossEntropyLoss(), S_train_t, y_train_t, S_val_t, y_val_t,
                epochs=RETRAIN_CLF_EPOCHS, lr=1e-2, seed=seed)
    return retrained


#-----------------------------------------
# Quantization (INT8), applied to each retrained pruned model
#----------------------------------------

# Post-training static quantization: weights and activations become 8-bit integers, no retraining
# The activation ranges are calibrated by running the TRAINING data through the model
# Only the deployed part (encoder + classifier) is quantized
torch.backends.quantized.engine = 'qnnpack'     # the backend meant for ARM / embedded CPUs

def quantize(classifier):
    encoder = copy.deepcopy(classifier.encoder)
    model = nn.Sequential(
        torch.ao.quantization.QuantStub(),          # float input -> 8-bit
        encoder[0], encoder[1], encoder[2],
        copy.deepcopy(classifier.fc),
        torch.ao.quantization.DeQuantStub(),        # 8-bit output -> float
    ).eval()
    model.requires_grad_(False)
    model.qconfig = torch.ao.quantization.get_default_qconfig('qnnpack')
    torch.ao.quantization.fuse_modules(model, [['1', '2']], inplace=True)   # Linear + ReLU as one op
    torch.ao.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        model(S_train_t)                            # calibration
    torch.ao.quantization.convert(model, inplace=True)
    return model

# Bytes needed to store the weights and biases
#   FP32: 4 bytes each
#   INT8: 1 byte per weight; biases stay 4 bytes each (they are stored at 32-bit precision)
# The handful of quantization scales and zero points, and any file overhead, are not counted
def model_bytes(classifier):
    weights = sum(p.numel() for p in classifier.parameters() if p.dim() > 1)
    biases = sum(p.numel() for p in classifier.parameters() if p.dim() == 1)
    return 4 * (weights + biases), weights + 4 * biases

pruning_results = []
quantization_results = []

print(f"\nStructured pruning (mean over {len(SEEDS)} seeds)")
print(f"{'':>7} {'':>12} {'':>7} | {'One-shot':>8} | {'Retrained':^30}")
print(f"{'Pruned':>7} {'Hidden/code':>12} {'Params':>7} | {'Test':>8} | {'Train':>7} {'Val':>7} {'Test':>7} {'Worst':>6}")
for percent in PRUNE_PERCENTAGES:
    oneshot, train_accs, val_accs, test_accs = [], [], [], []
    int8_val_accs, int8_test_accs = [], []
    for seed, (base_ae, base_classifier, *_) in zip(SEEDS, seed_runs):
        small, model = prune_model(base_ae, base_classifier, percent)
        oneshot.append(accuracy(model, S_test_t, y_test_t))
        if percent > 0:                 # 0% is the unpruned baseline, nothing to retrain
            model = retrain(small, model, seed)
        train_accs.append(accuracy(model, S_train_t, y_train_t))
        val_accs.append(accuracy(model, S_val_t, y_val_t))
        test_accs.append(accuracy(model, S_test_t, y_test_t))

        int8_model = quantize(model)
        int8_val_accs.append(accuracy(int8_model, S_val_t, y_val_t))
        int8_test_accs.append(accuracy(int8_model, S_test_t, y_test_t))

    shape = f"{model.encoder[0].out_features}/{model.encoder[2].out_features}"
    params = sum(p.numel() for p in model.parameters())
    pruning_results.append((percent, params, np.mean(oneshot), np.mean(val_accs), np.mean(test_accs)))
    quantization_results.append((percent, shape, *model_bytes(model), np.mean(test_accs),
                                 np.mean(int8_val_accs), np.mean(int8_test_accs), min(int8_test_accs)))
    print(f"{percent:>6g}% {shape:>12} {params:>7} | {np.mean(oneshot):>8.4f} | {np.mean(train_accs):>7.4f} "
          f"{np.mean(val_accs):>7.4f} {np.mean(test_accs):>7.4f} {min(test_accs):>6.3f}")

print(f"\nStructured pruning + INT8 quantization (mean over {len(SEEDS)} seeds)")
print(f"{'':>7} {'':>12} | {'Size (bytes)':^13} | {'FP32':>7} | {'INT8':^22}")
print(f"{'Pruned':>7} {'Hidden/code':>12} | {'FP32':>6} {'INT8':>6} | {'Test':>7} | {'Val':>7} {'Test':>7} {'Worst':>6}")
for percent, shape, fp32_bytes, int8_bytes, fp32_test, int8_val, int8_test, int8_worst in quantization_results:
    print(f"{percent:>6g}% {shape:>12} | {fp32_bytes:>6} {int8_bytes:>6} | {fp32_test:>7.4f} | "
          f"{int8_val:>7.4f} {int8_test:>7.4f} {int8_worst:>6.3f}")


#-----------------------------------------
#
# Plots
#
#----------------------------------------

def style(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#c3c2b7')
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e')
    ax.yaxis.grid(True, color='#e1e0d9', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor('#fcfcfb')

# One test sample per class: the input spectrum and the autoencoder's reconstruction of it
frequencies = np.arange(1, N_BINS + 1) * SAMPLE_RATE / SIGNAL_LEN
with torch.no_grad():
    reconstructed = autoencoder(S_test_t)

fig, axes = plt.subplots(len(classes), 1, figsize=(8, 7.5), sharex=True, sharey=True)
for ax, name in zip(axes, classes):
    idx = y_test.index(name)
    ax.plot(frequencies, S_test_t[idx], color='#2a78d6', linewidth=1.5, label='Input')
    ax.plot(frequencies, reconstructed[idx], color='#eb6834', linewidth=1.5, label='Reconstruction')
    ax.set_title(name, color='#0b0b0b', fontsize=11)
    ax.set_ylabel('Scaled magnitude', color='#52514e')
    style(ax)
axes[0].legend(frameon=False, labelcolor='#52514e')
axes[-1].set_xlabel('Envelope frequency (Hz)', color='#52514e')
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout()
plt.savefig(OUTPUT_DIR / 'autoencoder_reconstruction.png', dpi=150)

# Reconstruction loss while training stage 1
fig, ax = plt.subplots(figsize=(7, 4.5))
train_losses, val_losses = zip(*ae_history)
ax.plot(train_losses, color='#2a78d6', linewidth=2, label='Train')
ax.plot(val_losses, color='#eb6834', linewidth=2, label='Validation')
ax.set_title('Autoencoder Reconstruction Loss', color='#0b0b0b', fontsize=13, pad=12)
ax.set_xlabel('Epoch', color='#52514e')
ax.set_ylabel('MSE', color='#52514e')
ax.legend(frameon=False, labelcolor='#52514e')
style(ax)
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout()
plt.savefig(OUTPUT_DIR / 'autoencoder_loss.png', dpi=150)

# Pruning percentage vs accuracy
percents, _, oneshot_accs, val_accs, test_accs = zip(*pruning_results)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.axhline(100 / 3, color='#a3a29b', linewidth=1, linestyle='--')
ax.text(1, 100 / 3 + 1.5, 'Chance (33%)', color='#7a7972', fontsize=9)
for accs, color, marker, label in ((oneshot_accs, '#2a78d6', 'o', 'Pruned only, test'),
                                   (val_accs, '#1baf7a', '^', 'Retrained, validation'),
                                   (test_accs, '#eb6834', 's', 'Retrained, test')):
    ax.plot(percents, np.array(accs) * 100, color=color, linewidth=2, marker=marker, markersize=6,
            markeredgecolor='#fcfcfb', markeredgewidth=1.5, label=label)
ax.set_title('Autoencoder: Structured Pruning vs Accuracy', color='#0b0b0b', fontsize=13, pad=12)
ax.set_xlabel('Neurons removed (%)', color='#52514e')
ax.set_ylabel('Accuracy (%)', color='#52514e')
ax.set_xlim(-2, 102)
ax.set_ylim(0, 105)
ax.legend(frameon=False, labelcolor='#52514e', loc='lower left')
style(ax)
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout()
plt.savefig(OUTPUT_DIR / 'autoencoder_pruning_accuracy.png', dpi=150)

# Model size vs test accuracy, FP32 vs INT8 (each point is a pruning level)
_, _, fp32_sizes, int8_sizes, fp32_test, _, int8_test, _ = zip(*quantization_results)
fig, ax = plt.subplots(figsize=(7, 4.5))
for sizes, accs, color, marker, label in ((fp32_sizes, fp32_test, '#2a78d6', 'o', 'Pruned + retrained (FP32)'),
                                          (int8_sizes, int8_test, '#eb6834', 's', 'Pruned + retrained + INT8')):
    ax.plot(sizes, np.array(accs) * 100, color=color, linewidth=2, marker=marker, markersize=6,
            markeredgecolor='#fcfcfb', markeredgewidth=1.5, label=label)
ax.set_xscale('log')
ax.set_title('Autoencoder: Model Size vs Test Accuracy', color='#0b0b0b', fontsize=13, pad=12)
ax.set_xlabel('Weights and biases (bytes, log scale)', color='#52514e')
ax.set_ylabel('Test accuracy (%)', color='#52514e')
ax.set_ylim(0, 105)
ax.legend(frameon=False, labelcolor='#52514e', loc='lower right')
style(ax)
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout()
plt.savefig(OUTPUT_DIR / 'autoencoder_quantization.png', dpi=150)
plt.show()
