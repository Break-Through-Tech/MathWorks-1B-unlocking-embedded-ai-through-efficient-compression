"""Does Landon's pruning method improve the autoencoder? Same data, seeds, sizes and INT8 step.

Current method: prune once to the target size (L2 norm), retrain reconstruction, then a classifier on
                the frozen encoder.
Landon's method (Landon/compress_model.py): prune in steps (L1 norm), and after each step fine-tune the
                whole network on the labels, keeping the lowest validation loss (patience 8, 30 epochs max).
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import train_export as te

STEPS = [25, 50, 62.5, 75, 87.5]        # the same keep fractions Landon uses: .75 .5 .375 .25 .125

def shrink(model, n_hidden, n_code):
    """Keep the neurons with the largest L1 incoming weights."""
    first, second, head = model.encoder[0], model.encoder[2], model.fc
    hidden = first.weight.abs().sum(1).topk(n_hidden).indices.sort().values
    code = second.weight[:, hidden].abs().sum(1).topk(n_code).indices.sort().values
    encoder = nn.Sequential(nn.Linear(te.N_BINS, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_code))
    te.copy_weights(encoder[0], first, outputs=hidden)
    te.copy_weights(encoder[2], second, outputs=code, inputs=hidden)
    small = te.EncoderClassifier(encoder)
    te.copy_weights(small.fc, head, inputs=code)
    return small

def fine_tune(model, seed):
    model.requires_grad_(True)          # the whole network, not only the last layer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = te.DataLoader(te.TensorDataset(te.S_train_t, te.y_train_t), batch_size=32, shuffle=True,
                           generator=torch.Generator().manual_seed(seed))
    def val_loss():
        model.eval()
        with torch.no_grad():
            return criterion(model(te.S_val_t), te.y_val_t).item()
    best, state, stale = val_loss(), copy.deepcopy(model.state_dict()), 0
    for _ in range(30):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        loss = val_loss()
        if loss < best:
            best, state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(state)
    return model.eval()

def score(model):
    int8 = te.quantize(model)
    return te.accuracy(int8, te.S_val_t, te.y_val_t), te.accuracy(int8, te.S_test_t, te.y_test_t)

results = {(m, p): [] for m in ('current', 'landon') for p in STEPS}
for seed in te.SEEDS:
    torch.manual_seed(seed)
    autoencoder = te.FaultAutoencoder()
    classifier = te.train_both_stages(autoencoder, None, seed, 300, 200)
    slim = classifier
    for percent in STEPS:
        n_hidden = round(te.HIDDEN_DIM * (1 - percent / 100))
        n_code = round(te.LATENT_DIM * (1 - percent / 100))

        small, head = te.prune_model(autoencoder, classifier, percent)
        torch.manual_seed(seed)
        results['current', percent].append(score(te.train_both_stages(small, head, seed, 100, 100)))

        torch.manual_seed(seed)
        slim = fine_tune(shrink(slim, n_hidden, n_code), seed)      # builds on the previous step
        results['landon', percent].append(score(slim))
    print(f'seed {seed} done', flush=True)

print(f"\n{'Pruned':>7} | {'Current method':^22} | {'Landon method':^22}")
print(f"{'':>7} | {'Val':>6} {'Test':>6} {'Worst':>6}   | {'Val':>6} {'Test':>6} {'Worst':>6}")
for percent in STEPS:
    cells = []
    for method in ('current', 'landon'):
        val, test = zip(*results[method, percent])
        cells.append(f'{np.mean(val) * 100:6.1f} {np.mean(test) * 100:6.1f} {min(test) * 100:6.1f}')
    print(f'{percent:>6}% | {cells[0]}   | {cells[1]}')
