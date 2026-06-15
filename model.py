import torch
import torch.nn as nn
from config import cfg
from equivariant_gnn import EquivariantGNN
from physics_solver import physics_solver

# ===================== 完整 SCEGNN 模型：编码器 + 固定物理解码器 =====================
class SCEGNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # 1. 等变编码器 (可训练)
        self.encoder = EquivariantGNN(input_dim)
        # 2. 接口网络：隐向量 -> 哈密顿参数 (可训练)
        hidden = cfg.INTERFACE_HIDDEN
        self.interface = nn.Sequential()
        in_dim = cfg.LATENT_DIM
        for i in range(cfg.INTERFACE_LAYERS):
            self.interface.add_module(f"linear_{i}", nn.Linear(in_dim, hidden))
            self.interface.add_module(f"relu_{i}", nn.ReLU())
            in_dim = hidden
        # 输出层：映射到哈密顿参数
        self.param_out = nn.Linear(in_dim, 3 * cfg.N_SITES)
        # 3. 物理解码器 (固定，禁用梯度)
        for param in physics_solver.__dict__.values():
            if isinstance(param, torch.Tensor):
                param.requires_grad = False

    def latent2params(self, z):
        """隐向量 -> 在位势/耗散/跃迁参数 + 范围约束"""
        raw = self.param_out(self.interface(z))
        raw = torch.sigmoid(raw)
        # 缩放到物理范围
        eps = cfg.EPS_RANGE[0] + (cfg.EPS_RANGE[1] - cfg.EPS_RANGE[0]) * raw[:cfg.N_SITES]
        gamma = cfg.GAMMA_RANGE[0] + (cfg.GAMMA_RANGE[1] - cfg.GAMMA_RANGE[0]) * raw[cfg.N_SITES:2*cfg.N_SITES]
        t = cfg.T_RANGE[0] + (cfg.T_RANGE[1] - cfg.T_RANGE[0]) * raw[2*cfg.N_SITES:]
        return (eps.detach().cpu().numpy(), gamma.detach().cpu().numpy(), t.detach().cpu().numpy())

    def forward(self, node_feat, adj):
        """前向：特征->隐向量->哈密顿参数->透射谱"""
        z = self.encoder(node_feat, adj)
        ham_params = self.latent2params(z)
        T_pred = physics_solver.forward(ham_params)
        return T_pred, z
