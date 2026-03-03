import os
import torch
import torch.nn as nn
import pandas as pd
from Model import DAE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def train_dae(df, name, z_dim, hidden, epochs, lr, batch, sigma, mask_p, save_dir="Results"):
    os.makedirs(save_dir, exist_ok=True)
    X = torch.tensor(df.values, dtype=torch.float32, device=device)
    N, D = X.shape
    
    n_val = max(1, int(0.1 * N))
    idx = torch.randperm(N, device=device)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    dae = DAE(D, z_dim, hidden).to(device)
    opt = torch.optim.AdamW(dae.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()
    best_val = float("inf")
    best_path = os.path.join(save_dir, f"best_{name}.pt")
    
    for ep in range(1, epochs+1):
        dae.train()
        tr_loss, c = 0.0, 0
        for s in range(0, tr_idx.numel(), batch):
            b = tr_idx[s:s+batch]
            xb = X[b]
            noise = sigma * torch.randn_like(xb)
            mask  = (torch.rand_like(xb) < mask_p).float()
            x_noisy = (xb + noise) * (1 - mask)
            xr = dae(x_noisy)
            loss = mse(xr, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
            c += 1

        dae.eval()
        with torch.no_grad():
            xv = X[val_idx]
            xr = dae(xv)
            val_loss = mse(xr, xv).item()
        if ep % 100 == 0 or ep == 1:
            print(f"[{name}] epoch {ep:03d} | val {val_loss:.4f}")
        # Save the encoder weights    
        if val_loss < best_val:
            best_val = val_loss
            torch.save(dae.state_dict(), best_path)
            
    dae.load_state_dict(torch.load(best_path, map_location=device))
    
    return dae.encoder