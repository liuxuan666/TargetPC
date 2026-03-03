import os
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_supervised(model, train_loader, val_loader, epochs, lr=1e-3, patience=10, save_path=None,
                     w_aux=0.1, w_distil=0.1):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()  # Main task (binary cross entropy)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)  # Tissue and Group classification
    best, best_state, noimp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        total_loss = 0
        model.train()
        
        for p1, p2, c1, c2, y, tissue_label, group_label in train_loader:
            p1, p2, c1, c2 = p1.to(device), p2.to(device), c1.to(device), c2.to(device)
            y, tissue_label, group_label = y.to(device), tissue_label.to(device), group_label.to(device)
            # Forward pass
            logit, tissue_logits, group_logits, reps  = model(p1, p2, c1, c2)
            # Loss calculation
            loss_main = bce(logit, y)  # Main task loss
            loss_tissue = ce_loss(tissue_logits, tissue_label)  # Tissue classification loss
            loss_group = ce_loss(group_logits, group_label)  # Group classification loss

            logit_group = model.group_head(reps)  # soft label
            tissue_group = model.tissue_head(reps)  # soft label
            
            distil_p = model.distillation_loss(group_logits, logit_group)
            distil_c = model.distillation_loss(tissue_logits, tissue_group)
        
            loss = loss_main + w_aux * (loss_tissue + loss_group) + w_distil * (distil_p + distil_c)
            #loss = torch.clamp(loss, min=1e-7, max=1e3)
            
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                print(f"NaN/Inf in loss at epoch {ep}, batch. Skipping batch.")
                break  # Batch skip
            total_loss += loss.item()
            
            # Backpropagation and optimization
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.zero_grad(set_to_none=True)
            
            loss.backward()
            opt.step()
        if total_loss == 0:  # If all batches are skipped, skip the epoch as well.
            continue
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{ep}/{epochs}], Loss: {avg_loss:.4f}")
        
        # Validation step
        val_metrics = evaluate_clf(model, val_loader)
        if val_metrics['auroc'] > best:
            best, best_state, noimp = val_metrics['auroc'], {k: v.detach().cpu() for k, v in model.state_dict().items()}, 0
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(best_state, save_path)
        else:
            noimp += 1
        if noimp >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model


@torch.no_grad()
def evaluate_clf(model, loader):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if len(batch) == 7:
            p1, p2, c1, c2, y, tissue_label, group_label = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")

        p1, p2, c1, c2 = p1.to(device), p2.to(device), c1.to(device), c2.to(device)
        logit, _, _, _ = model(p1, p2, c1, c2)
        prob = torch.sigmoid(logit).detach().cpu().numpy()
        prob = np.nan_to_num(prob, nan=0.0, posinf=0.5, neginf=0.5)
        probs.append(prob)
        if y is not None:
            labels.append(y.numpy())

    probs = np.concatenate(probs)
    out = {'probs': probs}
    if labels:
        y_true = np.concatenate(labels)
        out.update({
            'auroc': float(roc_auc_score(y_true, probs)),
            'auprc': float(average_precision_score(y_true, probs)),
            'acc': float(accuracy_score(y_true, (probs >= 0.5).astype(int))),
            'f1': float(f1_score(y_true, (probs >= 0.5).astype(int)))
        })
    
    return out
