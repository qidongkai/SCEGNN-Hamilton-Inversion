import torch
import torch.nn as nn
import torch.nn.functional as F
from config import cfg

# ===================== 论文等变消息传递GNN =====================
class C3vEquivLayer(nn.Module):
    """Kagome晶格 C3v点群 等变消息传递层"""
    def __init__(self):
        super().__init__()
        self.a1 = nn.Linear(cfg.A1_CHANNELS, cfg.A1_CHANNELS)
        self.a2 = nn.Linear(cfg.A2_CHANNELS, cfg.A2_CHANNELS)
        self.e = nn.Linear(cfg.E_CHANNELS, cfg.E_CHANNELS)
        self.dropout = nn.Dropout(cfg.DROPOUT)

    def message_pass(self, x, adj):
        """消息传递 + C3v等变约束"""
        a1_feat = self.dropout(F.relu(self.a1(x[..., :cfg.A1_CHANNELS])))
        a2_feat = self.dropout(F.relu(self.a2(x[..., cfg.A1_CHANNELS:cfg.A1_CHANNELS+cfg.A2_CHANNELS])))
        e_feat = F.relu(self.e(x[..., -cfg.E_CHANNELS:]))
        # 邻接聚合
        agg_a1 = torch.matmul(adj, a1_feat)
        agg_a2 = torch.matmul(adj, a2_feat)
        agg_e = torch.matmul(adj, e_feat)
        return torch.cat([agg_a1, agg_a2, agg_e], dim=-1)

    def forward(self, x, adj):
        residual = x
        out = self.message_pass(x, adj)
        return out + residual

class PermInvLayer(nn.Module):
    """AAH准周期链 置换不变层"""
    def __init__(self):
        super().__init__()
        hidden = cfg.A1_CHANNELS + cfg.A2_CHANNELS + cfg.E_CHANNELS
        self.linear = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(cfg.DROPOUT)

    def forward(self, x, adj):
        out = self.dropout(F.relu(self.linear(torch.matmul(adj, x))))
        return out + x

class EquivariantGNN(nn.Module):
    """统一等变编码器（兼容Kagome/AAH）"""
    def __init__(self, in_dim):
        super().__init__()
        self.lattice = cfg.LATTICE_TYPE
        total_feat = cfg.A1_CHANNELS + cfg.A2_CHANNELS + cfg.E_CHANNELS
        # 输入投影
        self.in_proj = nn.Linear(in_dim, total_feat)
        # 堆叠等变层
        self.layers = nn.ModuleList()
        layer_cls = C3vEquivLayer if self.lattice == "Kagome" else PermInvLayer
        for _ in range(cfg.NUM_EQUIV_LAYERS):
            self.layers.append(layer_cls())
        # 不变聚合 + 隐空间投影
        self.pool = lambda x: torch.mean(x, dim=0)  # 全局平均(对称不变)
        self.latent_proj = nn.Linear(total_feat, cfg.LATENT_DIM)

    def forward(self, node_feat, adj):
        """
        :param node_feat: [N_sites, feat_dim]
        :param adj: [N_sites, N_sites] 邻接矩阵
        :return: 隐向量 z [LATENT_DIM]
        """
        x = self.in_proj(node_feat)
        for layer in self.layers:
            x = layer(x, adj)
        # 对称不变聚合
        global_feat = self.pool(x)
        z = self.latent_proj(global_feat)
        return z
