import numpy as np
import torch
from scipy.linalg import lu_factor, lu_solve
from config import cfg

# ===================== 论文核心物理模块：非厄米哈密顿 + S矩阵求解器 =====================
class NonHermitianSolver:
    def __init__(self):
        self.n_sites = cfg.N_SITES
        self.gamma_L = cfg.GAMMA_L
        self.gamma_R = cfg.GAMMA_R
        # 构建自能 Σ = -iΓ (宽频近似)
        self.build_gamma_matrix()
        # 能量网格
        self.energies = np.linspace(cfg.ENERGY_MIN, cfg.ENERGY_MAX, cfg.N_ENERGY_POINTS)

    def build_gamma_matrix(self):
        """构建引线耦合矩阵 Γ"""
        gamma = np.zeros((self.n_sites, self.n_sites), dtype=np.complex128)
        gamma[0, 0] = self.gamma_L
        gamma[-1, -1] = self.gamma_R
        self.GAMMA = gamma
        self.SIGMA_R = -1j * gamma  # 推迟自能 (宽频近似)

    def build_hamiltonian(self, params):
        """
        构建非厄米紧束缚哈密顿量
        :param params: 哈密顿参数 [在位势, 耗散, 跃迁]
        :return: H (复矩阵)
        """
        n = self.n_sites
        H = np.zeros((n, n), dtype=np.complex128)
        eps, gamma, t = params

        # 对角元：在位势 + i*耗散 (非厄米项)
        for i in range(n):
            H[i, i] = eps[i] + 1j * gamma[i]
        # 近邻跃迁
        for i in range(n - 1):
            H[i, i+1] = t[i]
            H[i+1, i] = np.conj(t[i])
        return H

    def compute_retarded_gf(self, E, H):
        """求解推迟格林函数 G^R = [EI - H - Σ^R]⁻¹"""
        n = self.n_sites
        M = E * np.eye(n, dtype=np.complex128) - H - self.SIGMA_R
        # LU分解求逆 (数值稳定)
        lu, piv = lu_factor(M)
        G = np.zeros_like(M)
        for col in range(n):
            e = np.zeros(n, dtype=np.complex128)
            e[col] = 1.0
            G[:, col] = lu_solve((lu, piv), e)
        return G

    def s_matrix_fisher_lee(self, G):
        """Fisher-Lee 关系求解S矩阵"""
        n = self.n_sites
        V = np.zeros((n, 2), dtype=np.complex128)
        V[0, 0] = np.sqrt(self.gamma_L / np.pi)
        V[-1, 1] = np.sqrt(self.gamma_R / np.pi)
        term = V.conj().T @ G @ V
        S = np.eye(2, dtype=np.complex128) - 2j * np.pi * term
        return S

    def compute_transmission(self, H):
        """计算透射谱 T(E) = |S12|²"""
        trans = []
        for E in self.energies:
            G = self.compute_retarded_gf(E, H)
            S = self.s_matrix_fisher_lee(G)
            T = np.abs(S[0, 1]) ** 2
            trans.append(T)
        return np.array(trans, dtype=np.float32)

    def forward(self, hamilton_params):
        """对外接口：参数 -> 透射谱（固定物理求解器，无梯度更新）"""
        H = self.build_hamiltonian(hamilton_params)
        T = self.compute_transmission(H)
        return torch.from_numpy(T).to(cfg.DEVICE)

# 全局物理求解器实例
physics_solver = NonHermitianSolver()
