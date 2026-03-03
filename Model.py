import torch
import torch.nn as nn
import torch.nn.functional as F

class DAE(nn.Module):
    def __init__(self, in_dim, z_dim=64, hidden=(1024, 256), p_drop=0.1):
        super().__init__()
        h1, h2 = hidden
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(h2, z_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, in_dim)
        )
        
    def forward(self, x): # x: noisy input
        z  = self.encoder(x)
        xr = self.decoder(z)
        return xr

# ========== Basic Multi-Layer Perceptron Module ==========
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, p_drop=0.2, out_dim=1):
        super().__init__()
        if len(hidden) == 2:
            h1, h3 = hidden
            h2 = max(h3, h1 // 2)
        elif len(hidden) == 3:
            h1, h2, h3 = hidden
       
        self.fc1 = nn.Linear(in_dim, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.fc3 = nn.Linear(h2, h3)
        self.bn3 = nn.BatchNorm1d(h3)

        self.act = nn.GELU()
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(h3, out_dim)

    def forward(self, x):
        z = self.drop(self.act(self.bn1(self.fc1(x))))
        z = self.drop(self.act(self.bn2(self.fc2(z))))
        z = self.drop(self.act(self.bn3(self.fc3(z))))

        return self.head(z).squeeze(-1), x

# ========== Multimodal fusion classifier ==========
class MultiModalFusionClassifier(nn.Module):
    def __init__(self, d_p1, d_p2, d_c1, d_c2, hidden, p_drop=0.2, fusion='concat'):
        super().__init__()
        self.fusion = fusion
        self.p_norm = nn.LayerNorm(d_p1)
        self.s_norm = nn.LayerNorm(d_p2)
        self.c_norm = nn.LayerNorm(d_c1)
        self.e_norm = nn.LayerNorm(d_c2)
        d = hidden[0]  
        if fusion == 'concat':
            # 1)：Linear -> BN -> GELU -> Dropout
            self.pep1 = nn.Sequential(nn.Linear(d_p1, d),
                                      nn.BatchNorm1d(d),
                                      nn.GELU(),
                                      nn.Dropout(p_drop))
            self.pep2 = nn.Sequential(nn.Linear(d_p2, d),
                                      nn.BatchNorm1d(d),
                                      nn.GELU(),
                                      nn.Dropout(p_drop))
            self.cell1 = nn.Sequential(nn.Linear(d_c1, d),
                                       nn.BatchNorm1d(d),
                                       nn.GELU(),
                                       nn.Dropout(p_drop))
            self.cell2 = nn.Sequential(nn.Linear(d_c2, d),
                                       nn.BatchNorm1d(d),
                                       nn.GELU(),
                                       nn.Dropout(p_drop))
            # 2) Block-level "SE" gating (one scalar weight per channel)
            self.block_gate = nn.ModuleList([nn.Sequential(nn.Linear(d, max(32, d // 8), bias=True),
                                                           nn.Tanh(),
                                                           nn.Linear(max(32, d // 8), 1),
                                                           nn.Sigmoid()) for _ in range(4)])
            in_dim = 2 * d
            self.cross = CrossNet(in_dim, num_layers=2) 
            self.encoder = MLP(in_dim, hidden=hidden, p_drop=p_drop, out_dim=1)
        elif fusion == 'gmu':            
            self.p1_proj = nn.Linear(d_p1, d)
            self.p2_proj = nn.Linear(d_p2, d)
            self.c1_proj = nn.Linear(d_c1, d)
            self.c2_proj = nn.Linear(d_c2, d)
            self.gmu_pep = GMU2(d)   # sequence vs structure
            self.gmu_cell = GMU2(d)  # CNV vs EXP
            self.gmu_pc = GMU2(d)    # peptides vs cell lines
            self.mlp = MLP(d, hidden=hidden, p_drop=p_drop, out_dim=1)
        elif fusion == 'mfb':         
            self.p1_proj = nn.Linear(d_p1, d)
            self.p2_proj = nn.Linear(d_p2, d)
            self.c1_proj = nn.Linear(d_c1, d)
            self.c2_proj = nn.Linear(d_c2, d)
            self.mfb_pep_cell = MFB(d, d, out_dim=d, factor=5, p_drop=p_drop)
            self.mlp = MLP(d, hidden=hidden, p_drop=p_drop, out_dim=1)
        elif fusion == 'xattn':
            self.p1_proj = nn.Linear(d_p1, d)
            self.p2_proj = nn.Linear(d_p2, d)
            self.c1_proj = nn.Linear(d_c1, d)
            self.c2_proj = nn.Linear(d_c2, d)
            self.gmu_pep  = GMU2(d)   
            self.gmu_cell = GMU2(d)
            self.xattn = CrossAttnBlock(d, heads=4, ff_mult=2, p_drop=p_drop)
            self.mlp = MLP(d, hidden=hidden, p_drop=p_drop, out_dim=1)    
        else:
            raise ValueError("fusion must be input")
        
        # Tissue type prediction head (auxiliary task)
        self.tissue_head = nn.Sequential(
            nn.Linear(d + d, 128),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(128, 21)  # Number of Cell line Groups (adjust based on your data)
        )
        # Gibbs type prediction head (auxiliary task)
        self.group_head = nn.Sequential(
            nn.Linear(d + d, 128),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(128, 16)  # Number of Pep Groups (adjust based on your data)
        )

    def forward(self, P1, P2, C1, C2):
        # After normalization, proceed to the fusion process
        P1 = self.p_norm(P1)
        P2 = self.s_norm(P2)
        C1 = self.c_norm(C1)
        C2 = self.e_norm(C2)
        if self.fusion == 'concat':
            h1 = self.pep1(P1)
            h2 = self.pep2(P2)
            h3 = self.cell1(C1)
            h4 = self.cell2(C2)
            g1 = self.block_gate[0](h1)
            g2 = self.block_gate[1](h2)
            g3 = self.block_gate[2](h3)
            g4 = self.block_gate[3](h4)
            h1, h2, h3, h4 = h1 * g1, h2 * g2, h3 * g3, h4 * g4
            x = torch.cat([h1+h2, h3+h4], dim=1)  # concat
            x = self.cross(x)                       # DCN 
            tissue_input = torch.cat([h3, h4], dim=1)
            tissue_logits = self.tissue_head(tissue_input)
            group_input = torch.cat([h1, h2], dim=1)
            group_logits = self.group_head(group_input)
            logit, reps = self.encoder(x)
        
        elif self.fusion == 'gmu':
            hp1 = F.gelu(self.p1_proj(P1))
            hp2 = F.gelu(self.p2_proj(P2))
            hc1 = F.gelu(self.c1_proj(C1))
            hc2 = F.gelu(self.c2_proj(C2))
            h_pep = self.gmu_pep(hp1, hp2)
            h_cell = self.gmu_cell(hc1, hc2)
            h = self.gmu_pc(h_pep, h_cell)
            logit, reps = self.mlp(h)
            
        elif self.fusion == 'mfb':
            hp1 = F.gelu(self.p1_proj(P1))
            hp2 = F.gelu(self.p2_proj(P2))
            hc1 = F.gelu(self.c1_proj(C1))
            hc2 = F.gelu(self.c2_proj(C2))
            h_pep  = 0.5 * (hp1 + hp2)             
            h_cell = 0.5 * (hc1 + hc2)
            h = self.mfb_pep_cell(h_pep, h_cell)
            logit, reps = self.mlp(h)
            
        elif self.fusion == 'xattn':
            hp1 = F.gelu(self.p1_proj(P1))
            hp2 = F.gelu(self.p2_proj(P2))
            hc1 = F.gelu(self.c1_proj(C1))
            hc2 = F.gelu(self.c2_proj(C2))
            h_pep  = self.gmu_pep(hp1, hp2)
            h_cell = self.gmu_cell(hc1, hc2)
            h = self.xattn(h_pep, h_cell)
            logit, reps = self.mlp(h)
            
        elif self.fusion == 'film':
            hp1 = F.gelu(self.p1_proj(P1))
            hp2 = F.gelu(self.p2_proj(P2))
            hc1 = F.gelu(self.c1_proj(C1))
            hc2 = F.gelu(self.c2_proj(C2))
            h_pep  = 0.5 * (hp1 + hp2)
            h_cell = 0.5 * (hc1 + hc2)
            h_cell_mod = self.film_cell(h_cell, h_pep)   # cell <- pep
            h_pep_mod  = self.film_pep(h_pep, h_cell)    # pep  <- cell
            h = self.gmu_pc(h_pep_mod, h_cell_mod)
            logit, reps = self.mlp(h)
       
        return logit, tissue_logits, group_logits, reps

    def distillation_loss(self, task_logits, target_logits, temperature=2.0):
            epsilon = 1e-8  # Adding epsilon to avoid log(0)
            p = F.softmax(task_logits / temperature, dim=1) + epsilon
            q = F.softmax(target_logits / temperature, dim=1) + epsilon
            # Re-normalization to prevent sum from not equaling 1 due to epsilon
            p = p / p.sum(dim=1, keepdim=True)
            q = q / q.sum(dim=1, keepdim=True)
            kl = F.kl_div(p.log().clamp(min=-100.0, max=100.0), q, reduction='batchmean') * (temperature ** 2)  # Clip log
            return torch.clamp(kl, min=0.0, max=1000.0)  # KL value prevents inf
        
# ========== DCN-v2 Cross layers========== 
class CrossLayer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.w = nn.Linear(in_dim, 1, bias=False)
        self.b = nn.Parameter(torch.zeros(in_dim))
    def forward(self, x0, xl):
        # (B, D): First, obtain the scalar alpha = w^T xl, and then perform the low-rank approximation of the outer product of x0 * alpha
        alpha = self.w(xl)  # (B, 1)
        return x0 * alpha + xl + self.b

class CrossNet(nn.Module):
    def __init__(self, in_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([CrossLayer(in_dim) for _ in range(num_layers)])
        self.ln = nn.RMSNorm(in_dim)
    def forward(self, x):
        x0, xl = x, x
        for layer in self.layers:
            xl = layer(x0, xl)
        xl = xl + x
        xl = self.ln(xl)
        return xl
    
# ========== Two-modal GMU unit（Arevalo et al., 2017）==========    
class GMU2(nn.Module):
    """Gated Multimodal Unit (GMU)"""
    def __init__(self, dim):
        super().__init__()
        self.Wz_a = nn.Linear(dim, dim, bias=False)
        self.Wz_b = nn.Linear(dim, dim, bias=True)
    def forward(self, h_a, h_b):
        z = torch.sigmoid(self.Wz_a(h_a) + self.Wz_b(h_b))
        return z * h_a + (1 - z) * h_b

# ===== MFB: Multi-modal Factorized Bilinear pooling =====
class MFB(nn.Module):
    """
    Low-rank bilinear: Project to (out_dim * factor), perform element-wise multiplication, then sum according to factor, followed by signed-sqrt + L2.
    Reference: MCB/MFB/MUTAN series (choose MFB, achieving balance between accuracy and efficiency)
    """
    def __init__(self, in1, in2, out_dim=512, factor=5, p_drop=0.1):
        super().__init__()
        self.out_dim, self.factor = out_dim, factor
        self.proj1 = nn.Linear(in1, out_dim * factor, bias=False)
        self.proj2 = nn.Linear(in2, out_dim * factor, bias=False)
        self.drop  = nn.Dropout(p_drop)

    def forward(self, x1, x2):
        joint = self.proj1(x1) * self.proj2(x2)       # (B, out_dim*factor)
        joint = self.drop(joint)
        B = joint.size(0)
        joint = joint.view(B, self.out_dim, self.factor).sum(dim=-1)  # (B, out_dim)
        # power & l2 norm
        joint = torch.sign(joint) * torch.sqrt(torch.clamp(joint.abs(), min=1e-8))
        joint = F.normalize(joint, p=2, dim=-1)
        return joint  # (B, out_dim)

# ===== Cross-Attention block: 2-token=====
class CrossAttnBlock(nn.Module):
    """
    Perform bidirectional cross-attention using two tokens (peptide/cell): pep<-cell, cell<-pep, and then average or concatenate.
    """
    def __init__(self, dim, heads=4, ff_mult=2, p_drop=0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=p_drop, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ff_mult * dim),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(ff_mult * dim, dim)
        )
        self.do = nn.Dropout(p_drop)

    def _xattn(self, q, k):
        # q,k: (B, d) -> (B, 1, d)
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        out, _ = self.attn(self.ln_q(q), self.ln_kv(k), self.ln_kv(k))
        out = q + self.do(out)                  # 
        out = out + self.do(self.ff(out))       # FFN
        return out.squeeze(1)                   # (B, d)

    def forward(self, pep, cell):
        a = self._xattn(pep, cell)              # pep <- cell
        b = self._xattn(cell, pep)              # cell <- pep
        return 0.5 * (a + b)
