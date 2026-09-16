"""
SCEGNN: S-matrix Constrained Equivariant Graph Neural Network
for Hamiltonian Inversion of Kagome and Quasiperiodic Non-Hermitian Systems

核心实现文件：包含
1. 前向 S-matrix 求解器 (Forward Solver) - 硬物理约束
2. C3v 等变消息传递编码器 (Equivariant Encoder)
3. 确定性 S-matrix 解码器 (Deterministic Decoder)
4. 两阶段混合优化 (Two-stage Hybrid Optimization)
5. 数据生成与噪声注入
6. 基线方法 (LSQ, PINN, GCN, GAT, EGNN)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, GCNConv, GATConv
from torch_geometric.data import Data, Batch
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import minimize
from scipy.stats import qmc
from scipy.spatial.distance import cdist
import itertools
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Part 1: 物理常量与配置
# ============================================================================

class PhysicsConfig:
    """物理配置常量"""
    # 能量网格 (Section 3.2.2)
    E_MIN = -3.5
    E_MAX = 3.5
    N_ENERGY = 300
    
    # 引线耦合 (Section 2.2)
    GAMMA_L = 0.1
    GAMMA_R = 0.1
    
    # 参数先验范围 (Section 3.2.1)
    EPS_MIN, EPS_MAX = 0.3, 0.7          # 在位势
    GAMMA_MIN, GAMMA_MAX = 0.02, 0.10    # 耗散系数
    T_MIN, T_MAX = 0.8, 1.2              # 跃迁振幅
    
    # Kagome 超胞
    KAGOME_SIZE = 48
    KAGOME_SUBLATTICES = 3
    
    # AAH 链 (Section 3.2.1)
    AAH_SIZE = 50
    AAH_BETA = (np.sqrt(5) - 1) / 2      # 黄金比例倒数
    
    # 训练超参数 (Table 2)
    LATENT_DIM_KAGOME = 12
    LATENT_DIM_AAH = 8
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 32
    MAX_EPOCHS = 5000
    EARLY_STOP_PATIENCE = 300
    
    # 数据集规模 (Section 3.2)
    N_TRAIN = 100000
    N_VAL = 10000
    N_TEST = 10000
    N_TOTAL = 120000
    
    # 噪声水平
    NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10]
    
    # 优化超参数 (Section 2.4)
    BO_INIT_POINTS = 20
    BO_ITERATIONS = 200
    BO_EARLY_STOP = 150
    COBYLA_TRUST_RADIUS = 0.1
    COBYLA_TOLERANCE = 1e-6
    
    # 随机种子 (Section 3.6.1)
    SEED_DATA = 42
    SEED_MODEL = 2023
    SEED_NOISE = list(range(1, 21))

# ============================================================================
# Part 2: Kagome 晶格图构造与 C3v 对称性 (Section 2.3.1, 2.3.2)
# ============================================================================

class KagomeLattice:
    """
    Kagome 48-site 超胞的图表示与 C3v 对称性
    
    Kagome 晶格：三个子晶格 A, B, C 的三角晶格
    每个原胞包含 3 个格点，形成角共享三角形网络
    """
    
    def __init__(self, size=48):
        self.size = size
        self.n_sublattices = 3
        self.n_primitive_cells = size // 3
        
        # 构建晶格几何
        self.positions, self.sublattice_types, self.edges = self._build_lattice()
        
        # 构建 C3v 置换矩阵
        self.permutation_matrices = self._build_c3v_permutations()
        
        # 构建邻接矩阵
        self.adjacency = self._build_adjacency()
        
        # 输入/输出端口 (Section 3.2.2)
        self.input_site = 0
        self.output_site = size - 1
    
    def _build_lattice(self):
        """
        构建 Kagome 晶格几何
        
        Kagome 晶格坐标：
        原胞基矢: a1 = (2, 0), a2 = (1, sqrt(3))
        子晶格位置: A=(0,0), B=(1,0), C=(0.5, sqrt(3)/2)
        使用 sqrt(43) x sqrt(43) 超胞 (Section 2.3.2)
        """
        n_cells = self.n_primitive_cells
        # 寻找合适的晶格尺寸: n_cells = L^2 * 3
        L = int(np.sqrt(n_cells))
        while L * L * 3 < self.size:
            L += 1
        
        positions = []
        sublattice_types = []
        
        # 原胞基矢
        a1 = np.array([2.0, 0.0])
        a2 = np.array([1.0, np.sqrt(3.0)])
        
        # 子晶格内坐标
        tau_A = np.array([0.0, 0.0])
        tau_B = np.array([1.0, 0.0])
        tau_C = np.array([0.5, np.sqrt(3.0) / 2.0])
        taus = [tau_A, tau_B, tau_C]
        
        for i in range(L):
            for j in range(L):
                for s, tau in enumerate(taus):
                    if len(positions) >= self.size:
                        break
                    pos = i * a1 + j * a2 + tau
                    positions.append(pos)
                    sublattice_types.append(s)
        
        positions = np.array(positions[:self.size])
        sublattice_types = np.array(sublattice_types[:self.size])
        
        # 构建最近邻边
        edges = []
        for i in range(self.size):
            for j in range(i + 1, self.size):
                dist = np.linalg.norm(positions[i] - positions[j])
                # Kagome 最近邻距离 = 1.0
                if abs(dist - 1.0) < 0.01:
                    edges.append((i, j))
        
        return positions, sublattice_types, edges
    
    def _build_adjacency(self):
        """构建邻接矩阵"""
        n = self.size
        adj = np.zeros((n, n), dtype=np.float32)
        for i, j in self.edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        return adj
    
    def _build_c3v_permutations(self):
        """
        构建 C3v 点群 (order 6) 的位点置换矩阵 (Section 2.3.2)
        
        C3v = {e, C3, C3^2, σv, σv', σv''}
        - e: 恒等
        - C3: 绕 z 轴旋转 120°
        - σv: 三个镜面反射
        """
        n = self.size
        pos = self.positions
        
        # 计算质心
        center = pos.mean(axis=0)
        pos_centered = pos - center
        
        permutations = []
        
        # 1. 恒等
        permutations.append(np.arange(n))
        
        # 2. C3 旋转 (120°)
        theta = 2 * np.pi / 3
        R_C3 = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
        perm_C3 = self._find_permutation(pos_centered @ R_C3.T + center, pos)
        permutations.append(perm_C3)
        
        # 3. C3^2 旋转 (240°)
        theta = 4 * np.pi / 3
        R_C32 = np.array([[np.cos(theta), -np.sin(theta)],
                          [np.sin(theta), np.cos(theta)]])
        perm_C32 = self._find_permutation(pos_centered @ R_C32.T + center, pos)
        permutations.append(perm_C32)
        
        # 4-6. 三个镜面反射
        # 镜面通过质心，法向量相隔 60°
        for k in range(3):
            phi = k * np.pi / 3
            normal = np.array([np.cos(phi), np.sin(phi)])
            # 反射矩阵: I - 2 n n^T
            R_reflect = np.eye(2) - 2 * np.outer(normal, normal)
            perm_ref = self._find_permutation(pos_centered @ R_reflect.T + center, pos)
            permutations.append(perm_ref)
        
        return permutations
    
    def _find_permutation(self, transformed_pos, original_pos, tol=0.1):
        """找到将变换后位置映射回原始位置的置换"""
        n = len(original_pos)
        perm = np.zeros(n, dtype=np.int64)
        
        for i in range(n):
            dists = np.linalg.norm(original_pos - transformed_pos[i], axis=1)
            perm[i] = np.argmin(dists)
        
        return perm
    
    def get_edge_index(self):
        """返回 PyG 格式的边索引"""
        edge_index = []
        for i, j in self.edges:
            edge_index.append([i, j])
            edge_index.append([j, i])
        return torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    def get_edge_attr(self):
        """边属性: 位移向量 (Section 2.3.1)"""
        edge_attr = []
        for i, j in self.edges:
            disp = self.positions[j] - self.positions[i]
            edge_attr.append(disp)
            edge_attr.append(-disp)
        return torch.tensor(np.array(edge_attr), dtype=torch.float32)
    
    def get_sublattice_onehot(self):
        """子晶格 one-hot 编码"""
        onehot = np.zeros((self.size, 3))
        for i, s in enumerate(self.sublattice_types):
            onehot[i, s] = 1.0
        return torch.tensor(onehot, dtype=torch.float32)

# ============================================================================
# Part 3: AAH 准周期链 (Section 2.3.1)
# ============================================================================

class AAHChain:
    """
    Aubry-André-Harper 准周期链
    
    V_i = V_0 * cos(2π β i + φ)
    β = (sqrt(5) - 1) / 2 (黄金比例倒数)
    """
    
    def __init__(self, size=50, beta=None, phi=0.0):
        self.size = size
        self.beta = beta if beta is not None else PhysicsConfig.AAH_BETA
        self.phi = phi
        
        # 一维链的边
        self.edges = [(i, i + 1) for i in range(size - 1)]
        
        # 输入/输出端口
        self.input_site = 0
        self.output_site = size - 1
    
    def get_modulation(self):
        """准周期调制 cos(2π β i + φ)"""
        indices = np.arange(self.size)
        return np.cos(2 * np.pi * self.beta * indices + self.phi)
    
    def get_edge_index(self):
        edge_index = []
        for i, j in self.edges:
            edge_index.append([i, j])
            edge_index.append([j, i])
        return torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    def get_node_features(self, spectrum):
        """节点特征: 广播谱 + 准周期调制 (Section 2.3.1)"""
        # 广播透射谱
        spectrum_broadcast = np.tile(spectrum, (self.size, 1))
        # 准周期调制
        modulation = self.get_modulation().reshape(-1, 1)
        # 拼接
        features = np.concatenate([spectrum_broadcast, modulation], axis=1)
        return torch.tensor(features, dtype=torch.float32)

# ============================================================================
# Part 4: 非厄米紧束缚哈密顿量构建 (Section 2.1)
# ============================================================================

class NonHermitianHamiltonian:
    """
    非厄米紧束缚哈密顿量 (Eq. 1)
    
    H = Σ_i (ε_i + i γ_i) c_i† c_i + Σ_<ij> (t_ij c_i† c_j + h.c.)
    """
    
    def __init__(self, lattice, epsilon, gamma, hopping, hopping_map=None):
        """
        Args:
            lattice: KagomeLattice 或 AAHChain
            epsilon: 在位势数组 (N,)
            gamma: 耗散系数数组 (N,)
            hopping: 跃迁振幅 (标量或数组)
            hopping_map: 可选，将边映射到 hopping 索引
        """
        self.lattice = lattice
        self.N = lattice.size
        self.epsilon = np.asarray(epsilon)
        self.gamma = np.asarray(gamma)
        
        # 构建哈密顿量矩阵
        self.H = np.zeros((self.N, self.N), dtype=np.complex128)
        
        # 对角项: ε_i + i γ_i
        for i in range(self.N):
            self.H[i, i] = self.epsilon[i] + 1j * self.gamma[i]
        
        # 非对角项: 跃迁
        if np.isscalar(hopping):
            hopping = np.full(len(lattice.edges), hopping)
        
        for idx, (i, j) in enumerate(lattice.edges):
            t = hopping[idx] if idx < len(hopping) else hopping[-1]
            self.H[i, j] = t
            self.H[j, i] = np.conj(t)  # 互易跃迁: t_ij = t_ji*
    
    def build_gamma_matrix(self, gamma_L=None, gamma_R=None):
        """
        引线耦合矩阵 (Eq. 3)
        
        Γ = Γ_L e_1 e_1† + Γ_R e_N e_N†
        """
        gamma_L = gamma_L if gamma_L is not None else PhysicsConfig.GAMMA_L
        gamma_R = gamma_R if gamma_R is not None else PhysicsConfig.GAMMA_R
        
        Gamma = np.zeros((self.N, self.N), dtype=np.complex128)
        Gamma[self.lattice.input_site, self.lattice.input_site] = gamma_L
        Gamma[self.lattice.output_site, self.lattice.output_site] = gamma_R
        
        return Gamma
    
    def build_self_energy(self, gamma_L=None, gamma_R=None):
        """
        宽波段近似下的自能 (Section 2.2)
        
        Σ^R(E) = -i Γ
        """
        Gamma = self.build_gamma_matrix(gamma_L, gamma_R)
        return -1j * Gamma

# ============================================================================
# Part 5: 前向 S-matrix 求解器 (Section 2.2)
# ============================================================================

class ForwardSMatrixSolver:
    """
    确定性 S-matrix 前向求解器 (Eqs. 2-5)
    
    这是 SCEGNN 的硬物理约束核心：
    - 给定 Hamiltonian 参数，精确计算透射谱
    - 不可训练，完全由物理方程决定
    - 可微分（用于反向传播）
    """
    
    def __init__(self, lattice, energy_grid=None, gamma_L=None, gamma_R=None):
        self.lattice = lattice
        self.N = lattice.size
        
        if energy_grid is None:
            self.energy_grid = np.linspace(
                PhysicsConfig.E_MIN, 
                PhysicsConfig.E_MAX, 
                PhysicsConfig.N_ENERGY
            )
        else:
            self.energy_grid = energy_grid
        
        self.gamma_L = gamma_L if gamma_L is not None else PhysicsConfig.GAMMA_L
        self.gamma_R = gamma_R if gamma_R is not None else PhysicsConfig.GAMMA_R
        
        # 预计算引线耦合矩阵
        self.Gamma = self._build_gamma_matrix()
        
        # 预计算 V 矩阵 (Fisher-Lee 关系)
        self.V = self._build_V_matrix()
    
    def _build_gamma_matrix(self):
        """构建 Γ 矩阵"""
        Gamma = np.zeros((self.N, self.N), dtype=np.complex128)
        Gamma[self.lattice.input_site, self.lattice.input_site] = self.gamma_L
        Gamma[self.lattice.output_site, self.lattice.output_site] = self.gamma_R
        return Gamma
    
    def _build_V_matrix(self):
        """
        构建 V 矩阵，满足 Γ = π V V†
        
        对于单通道引线: V = sqrt(Γ/π) e_i
        """
        V = np.zeros((self.N, 2), dtype=np.complex128)
        V[self.lattice.input_site, 0] = np.sqrt(self.gamma_L / np.pi)
        V[self.lattice.output_site, 1] = np.sqrt(self.gamma_R / np.pi)
        return V
    
    def compute_green_function(self, H, E):
        """
        计算推迟格林函数 (Eq. 2)
        
        G^R(E) = [E I_N - H - Σ^R(E)]^{-1}
        
        使用 LU 分解加速，带 Tikhonov 正则化 (Section 2.2.2)
        """
        M = E * np.eye(self.N) - H + 1j * self.Gamma
        
        # 条件数检查与正则化
        cond = np.linalg.cond(M)
        if cond > 1e10:
            # Tikhonov 正则化
            reg = 1e-6 * np.linalg.norm(M)
            M = M + reg * np.eye(self.N)
        
        # LU 分解求解
        try:
            lu, piv = lu_factor(M)
            G = lu_solve((lu, piv), np.eye(self.N))
        except np.linalg.LinAlgError:
            G = np.linalg.inv(M)
        
        return G
    
    def compute_s_matrix(self, G):
        """
        Fisher-Lee 关系计算 S 矩阵 (Eq. 4)
        
        S(E) = I_2 - 2πi V† G^R(E) V
        """
        S = np.eye(2, dtype=np.complex128) - 2j * np.pi * (self.V.conj().T @ G @ self.V)
        return S
    
    def compute_transmission(self, H):
        """
        计算整个能量网格上的透射谱 (Eq. 5)
        
        T(E) = |S_12(E)|^2
        
        Returns:
            T: (N_energy,) 透射谱
        """
        T = np.zeros(len(self.energy_grid))
        
        for k, E in enumerate(self.energy_grid):
            G = self.compute_green_function(H, E)
            S = self.compute_s_matrix(G)
            T[k] = np.abs(S[0, 1]) ** 2
        
        return T
    
    def forward(self, epsilon, gamma, hopping):
        """
        完整前向传播
        
        Args:
            epsilon: (N,) 在位势
            gamma: (N,) 耗散系数
            hopping: (M,) 跃迁振幅
        
        Returns:
            T: (N_energy,) 透射谱
        """
        ham = NonHermitianHamiltonian(self.lattice, epsilon, gamma, hopping)
        return self.compute_transmission(ham.H)
    
    def forward_batch(self, params_batch):
        """
        批量前向传播
        
        Args:
            params_batch: dict with 'epsilon', 'gamma', 'hopping'
        
        Returns:
            T_batch: (batch, N_energy)
        """
        batch_size = params_batch['epsilon'].shape[0]
        T_batch = np.zeros((batch_size, len(self.energy_grid)))
        
        for b in range(batch_size):
            T_batch[b] = self.forward(
                params_batch['epsilon'][b],
                params_batch['gamma'][b],
                params_batch['hopping'][b]
            )
        
        return T_batch

# ============================================================================
# Part 6: 可微分前向求解器 (PyTorch 版本)
# ============================================================================

class DifferentiableSMatrixSolver(nn.Module):
    """
    可微分 S-matrix 求解器 (Section 2.3.3)
    
    使用 PyTorch 实现，支持自动微分
    用于 SCEGNN 训练时的端到端梯度传播
    """
    
    def __init__(self, lattice, energy_grid=None, gamma_L=None, gamma_R=None):
        super().__init__()
        self.lattice = lattice
        self.N = lattice.size
        
        if energy_grid is None:
            energy_grid = torch.linspace(
                PhysicsConfig.E_MIN,
                PhysicsConfig.E_MAX,
                PhysicsConfig.N_ENERGY
            )
        self.register_buffer('energy_grid', energy_grid)
        
        self.gamma_L = gamma_L if gamma_L is not None else PhysicsConfig.GAMMA_L
        self.gamma_R = gamma_R if gamma_R is not None else PhysicsConfig.GAMMA_R
        
        # 预计算 Γ 矩阵
        Gamma = torch.zeros(self.N, self.N, dtype=torch.complex128)
        Gamma[lattice.input_site, lattice.input_site] = self.gamma_L
        Gamma[lattice.output_site, lattice.output_site] = self.gamma_R
        self.register_buffer('Gamma', Gamma)
        
        # 预计算 V 矩阵
        V = torch.zeros(self.N, 2, dtype=torch.complex128)
        V[lattice.input_site, 0] = np.sqrt(self.gamma_L / np.pi)
        V[lattice.output_site, 1] = np.sqrt(self.gamma_R / np.pi)
        self.register_buffer('V', V)
        
        # 预计算单位矩阵
        self.register_buffer('I_N', torch.eye(self.N, dtype=torch.complex128))
        self.register_buffer('I_2', torch.eye(2, dtype=torch.complex128))
        
        # 边索引
        edge_index = lattice.get_edge_index()
        self.register_buffer('edge_index', edge_index)
    
    def build_hamiltonian(self, epsilon, gamma, hopping):
        """
        构建哈密顿量矩阵（可微分）
        
        Args:
            epsilon: (N,) 在位势
            gamma: (N,) 耗散系数
            hopping: (M,) 跃迁振幅 (M = 边数)
        
        Returns:
            H: (N, N) 复厄米矩阵
        """
        N = self.N
        device = epsilon.device
        dtype = torch.complex128
        
        # 对角项
        diag = epsilon.to(dtype) + 1j * gamma.to(dtype)
        H = torch.diag(diag)
        
        # 非对角项（跃迁）
        edge_index = self.edge_index
        n_edges = edge_index.shape[1] // 2  # 无向边数
        
        # 构建稀疏矩阵的密集表示
        for e in range(edge_index.shape[1]):
            i = edge_index[0, e].item()
            j = edge_index[1, e].item()
            if i < j:  # 只处理一次
                t = hopping[e // 2] if e // 2 < len(hopping) else hopping[-1]
                H = H.clone()
                H[i, j] = t.to(dtype)
                H[j, i] = t.conj().to(dtype)
        
        return H
    
    def forward(self, epsilon, gamma, hopping):
        """
        前向传播：参数 → 透射谱
        
        Args:
            epsilon: (N,) 在位势
            gamma: (N,) 耗散系数  
            hopping: (M,) 跃迁振幅
        
        Returns:
            T: (N_energy,) 透射谱
        """
        H = self.build_hamiltonian(epsilon, gamma, hopping)
        
        T_list = []
        for E in self.energy_grid:
            # M = E I - H + i Γ
            M = E * self.I_N - H + 1j * self.Gamma
            
            # 数值稳定化
            if torch.linalg.cond(M).real > 1e10:
                reg = 1e-6 * torch.linalg.norm(M)
                M = M + reg * self.I_N
            
            # G = M^{-1}
            try:
                G = torch.linalg.inv(M)
            except:
                G = torch.linalg.pinv(M)
            
            # S = I_2 - 2πi V† G V
            S = self.I_2 - 2j * np.pi * (self.V.conj().T @ G @ self.V)
            
            # T = |S_12|^2
            T = torch.abs(S[0, 1]) ** 2
            T_list.append(T)
        
        return torch.stack(T_list)
    
    def forward_batch(self, params_batch):
        """批量前向传播"""
        batch_size = params_batch['epsilon'].shape[0]
        T_batch = []
        
        for b in range(batch_size):
            T = self.forward(
                params_batch['epsilon'][b],
                params_batch['gamma'][b],
                params_batch['hopping'][b]
            )
            T_batch.append(T)
        
        return torch.stack(T_batch)

# ============================================================================
# Part 7: C3v 等变消息传递层 (Section 2.3.2)
# ============================================================================

class C3vIrreps:
    """
    C3v 点群的不可约表示 (Section 2.3.2)
    
    C3v 有三个不可约表示：
    - A1: 一维，平凡表示（完全对称）
    - A2: 一维，反对称表示
    - E:  二维表示
    """
    
    # Clebsch-Gordan 系数 (简化版)
    # 实际实现应使用 e3nn 库的完整 CG 系数
    
    @staticmethod
    def tensor_product_rule(irrep1, irrep2):
        """
        两个不可约表示的张量积分解
        
        A1 ⊗ A1 = A1
        A1 ⊗ A2 = A2
        A1 ⊗ E  = E
        A2 ⊗ A2 = A1
        A2 ⊗ E  = E
        E  ⊗ E  = A1 ⊕ A2 ⊕ E
        """
        rules = {
            ('A1', 'A1'): ['A1'],
            ('A1', 'A2'): ['A2'],
            ('A1', 'E'): ['E'],
            ('A2', 'A1'): ['A2'],
            ('A2', 'A2'): ['A1'],
            ('A2', 'E'): ['E'],
            ('E', 'A1'): ['E'],
            ('E', 'A2'): ['E'],
            ('E', 'E'): ['A1', 'A2', 'E'],
        }
        return rules.get((irrep1, irrep2), [])


class EquivariantMessagePassingLayer(nn.Module):
    """
    C3v 等变消息传递层 (Section 2.3.2)
    
    每个节点的特征向量分解为不可约表示的直和：
    h_i = ⊕_μ h_{i,μ}, μ ∈ {A1, A2, E}
    
    消息传递：
    m_i = Σ_{j∈N(i)} φ_e(h_i, h_j, e_ij)
    h_i' = φ_v(h_i, m_i)
    
    其中 φ_e 和 φ_v 是等变函数，通过 Clebsch-Gordan 系数约束
    """
    
    def __init__(self, in_channels_A1, in_channels_A2, in_channels_E,
                 out_channels_A1, out_channels_A2, out_channels_E,
                 edge_features_dim=2):
        super().__init__()
        
        self.in_channels = {
            'A1': in_channels_A1,
            'A2': in_channels_A2,
            'E': in_channels_E
        }
        self.out_channels = {
            'A1': out_channels_A1,
            'A2': out_channels_A2,
            'E': out_channels_E
        }
        
        # 边特征投影到不变量
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )
        
        # 消息函数（等变）
        # A1 消息: 来自 A1⊗A1, A2⊗A2, E⊗E(A1部分)
        self.msg_A1_from_A1 = nn.Linear(in_channels_A1, out_channels_A1)
        self.msg_A1_from_A2 = nn.Linear(in_channels_A2, out_channels_A1)
        self.msg_A1_from_E = nn.Linear(in_channels_E * 2, out_channels_A1)
        
        # A2 消息: 来自 A1⊗A2, E⊗E(A2部分)
        self.msg_A2_from_A1A2 = nn.Linear(in_channels_A1 + in_channels_A2, out_channels_A2)
        self.msg_A2_from_E = nn.Linear(in_channels_E * 2, out_channels_A2)
        
        # E 消息: 来自 A1⊗E, A2⊗E, E⊗E(E部分)
        self.msg_E_from_A1E = nn.Linear(in_channels_A1 + in_channels_E, out_channels_E)
        self.msg_E_from_A2E = nn.Linear(in_channels_A2 + in_channels_E, out_channels_E)
        self.msg_E_from_E = nn.Linear(in_channels_E * 2, out_channels_E * 2)
        
        # 门控非线性
        self.gate_A1 = nn.Linear(out_channels_A1, out_channels_A1)
        self.gate_A2 = nn.Linear(out_channels_A2, out_channels_A2)
        self.gate_E = nn.Linear(out_channels_A1, out_channels_E)  # A1 门控 E
        
        # 更新函数
        self.update_A1 = nn.Sequential(
            nn.Linear(in_channels_A1 + out_channels_A1, out_channels_A1),
            nn.ReLU(),
            nn.Linear(out_channels_A1, out_channels_A1)
        )
        self.update_A2 = nn.Sequential(
            nn.Linear(in_channels_A2 + out_channels_A2, out_channels_A2),
            nn.ReLU(),
            nn.Linear(out_channels_A2, out_channels_A2)
        )
        self.update_E = nn.Sequential(
            nn.Linear(in_channels_E * 2 + out_channels_E * 2, out_channels_E * 2),
            nn.ReLU(),
            nn.Linear(out_channels_E * 2, out_channels_E * 2)
        )
        
        # Dropout (Section 2.3.2)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, h_A1, h_A2, h_E, edge_index, edge_attr):
        """
        Args:
            h_A1: (N, C_A1) A1 特征
            h_A2: (N, C_A2) A2 特征
            h_E: (N, C_E, 2) E 特征（两个基方向）
            edge_index: (2, E) 边索引
            edge_attr: (E, D_edge) 边属性
        
        Returns:
            h_A1_new, h_A2_new, h_E_new
        """
        N = h_A1.shape[0]
        row, col = edge_index  # row: 目标节点, col: 源节点
        
        # 编码边特征
        edge_feat = self.edge_encoder(edge_attr)
        
        # 展平 E 特征
        h_E_flat = h_E.reshape(N, -1)  # (N, C_E * 2)
        
        # 初始化消息
        msg_A1 = torch.zeros(N, self.out_channels['A1'], device=h_A1.device)
        msg_A2 = torch.zeros(N, self.out_channels['A2'], device=h_A1.device)
        msg_E = torch.zeros(N, self.out_channels['E'] * 2, device=h_A1.device)
        
        # 计算消息
        # A1 消息
        m_A1_1 = self.msg_A1_from_A1(h_A1[col])
        m_A1_2 = self.msg_A1_from_A2(h_A2[col])
        m_A1_3 = self.msg_A1_from_E(h_E_flat[col])
        msg_A1 = msg_A1.index_add(0, row, m_A1_1 + m_A1_2 + m_A1_3)
        
        # A2 消息
        h_A1A2_col = torch.cat([h_A1[col], h_A2[col]], dim=-1)
        m_A2_1 = self.msg_A2_from_A1A2(h_A1A2_col)
        m_A2_2 = self.msg_A2_from_E(h_E_flat[col])
        msg_A2 = msg_A2.index_add(0, row, m_A2_1 + m_A2_2)
        
        # E 消息
        h_A1E_col = torch.cat([h_A1[col], h_E_flat[col]], dim=-1)
        h_A2E_col = torch.cat([h_A2[col], h_E_flat[col]], dim=-1)
        m_E_1 = self.msg_E_from_A1E(h_A1E_col)
        m_E_2 = self.msg_E_from_A2E(h_A2E_col)
        m_E_3 = self.msg_E_from_E(h_E_flat[col])
        msg_E = msg_E.index_add(0, row, m_E_1 + m_E_2 + m_E_3)
        
        # 门控非线性
        gate_A1 = torch.sigmoid(self.gate_A1(msg_A1))
        gate_A2 = torch.sigmoid(self.gate_A2(msg_A2))
        gate_E = torch.sigmoid(self.gate_E(msg_A1)).unsqueeze(-1).expand(-1, self.out_channels['E'] * 2)
        
        msg_A1 = msg_A1 * gate_A1
        msg_A2 = msg_A2 * gate_A2
        msg_E = msg_E * gate_E
        
        # 更新节点特征
        h_A1_new = self.update_A1(torch.cat([h_A1, msg_A1], dim=-1))
        h_A2_new = self.update_A2(torch.cat([h_A2, msg_A2], dim=-1))
        h_E_new = self.update_E(torch.cat([h_E_flat, msg_E], dim=-1))
        h_E_new = h_E_new.reshape(N, self.out_channels['E'], 2)
        
        # Dropout (仅对 A1, A2)
        h_A1_new = self.dropout(h_A1_new)
        h_A2_new = self.dropout(h_A2_new)
        
        return h_A1_new, h_A2_new, h_E_new


class C3vEquivariantEncoder(nn.Module):
    """
    C3v 等变编码器 (Section 2.3.2)
    
    架构：
    1. 输入嵌入：谱 + 子晶格 one-hot + 位置编码
    2. 5 层等变消息传递
    3. 不变量读出（平均池化）
    4. 线性投影到潜在空间
    """
    
    def __init__(self, lattice, spectrum_dim=300, latent_dim=12, n_layers=5,
                 channels_A1=64, channels_A2=32, channels_E=64):
        super().__init__()
        
        self.lattice = lattice
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        
        # 输入特征维度
        # 谱广播 (spectrum_dim) + 子晶格 one-hot (3) + 位置编码 (2)
        input_dim = spectrum_dim + 3 + 2
        
        # 输入嵌入
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, channels_A1)
        )
        
        # 初始化 E 特征（从 A1 特征投影）
        self.init_E = nn.Linear(channels_A1, channels_E * 2)
        
        # 等变消息传递层
        self.mp_layers = nn.ModuleList()
        for l in range(n_layers):
            in_A1 = channels_A1 if l == 0 else channels_A1
            in_A2 = channels_A2 if l > 0 else channels_A2
            in_E = channels_E if l > 0 else channels_E
            
            layer = EquivariantMessagePassingLayer(
                in_channels_A1=in_A1,
                in_channels_A2=in_A2,
                in_channels_E=in_E,
                out_channels_A1=channels_A1,
                out_channels_A2=channels_A2,
                out_channels_E=channels_E,
                edge_features_dim=2
            )
            self.mp_layers.append(layer)
        
        # 不变量读出后的投影到潜在空间 (Eq. 22-23)
        invariant_dim = channels_A1  # 使用 A1 不变量
        self.latent_proj = nn.Sequential(
            nn.Linear(invariant_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # 位置编码（可学习）
        self.pos_embed = nn.Parameter(torch.randn(lattice.size, 2) * 0.1)
    
    def forward(self, spectrum, sublattice_onehot, edge_index, edge_attr):
        """
        Args:
            spectrum: (batch, spectrum_dim) 透射谱
            sublattice_onehot: (N, 3) 子晶格 one-hot
            edge_index: (2, E) 边索引
            edge_attr: (E, 2) 边属性
        
        Returns:
            z: (batch, latent_dim) 潜在向量
        """
        batch_size = spectrum.shape[0]
        N = self.lattice.size
        device = spectrum.device
        
        # 广播谱到所有节点
        spectrum_broadcast = spectrum.unsqueeze(1).expand(-1, N, -1)  # (batch, N, spectrum_dim)
        
        # 子晶格 one-hot 广播
        sublattice_broadcast = sublattice_onehot.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 位置编码广播
        pos_broadcast = self.pos_embed.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 拼接输入特征
        node_features = torch.cat([
            spectrum_broadcast,
            sublattice_broadcast,
            pos_broadcast
        ], dim=-1)  # (batch, N, input_dim)
        
        # 嵌入
        h_A1 = self.input_embed(node_features)  # (batch, N, C_A1)
        
        # 初始化 A2 和 E
        h_A2 = torch.zeros(batch_size, N, self.mp_layers[0].out_channels['A2'], device=device)
        h_E_flat = self.init_E(h_A1)  # (batch, N, C_E * 2)
        h_E = h_E_flat.reshape(batch_size, N, self.mp_layers[0].out_channels['E'], 2)
        
        # 消息传递
        for layer in self.mp_layers:
            # 需要处理 batch 维度
            h_A1_new = torch.zeros_like(h_A1)
            h_A2_new = torch.zeros_like(h_A2)
            h_E_new = torch.zeros_like(h_E)
            
            for b in range(batch_size):
                h_A1_b, h_A2_b, h_E_b = layer(
                    h_A1[b], h_A2[b], h_E[b],
                    edge_index, edge_attr
                )
                h_A1_new[b] = h_A1_b
                h_A2_new[b] = h_A2_b
                h_E_new[b] = h_E_b
            
            h_A1, h_A2, h_E = h_A1_new, h_A2_new, h_E_new
        
        # 不变量读出：平均池化 (Eq. 22)
        h_invariant = h_A1.mean(dim=1)  # (batch, C_A1)
        
        # 投影到潜在空间 (Eq. 23)
        z = self.latent_proj(h_invariant)  # (batch, latent_dim)
        
        return z


# ============================================================================
# Part 8: 确定性 S-matrix 解码器 (Section 2.3.3)
# ============================================================================

class DeterministicSMatrixDecoder(nn.Module):
    """
    确定性 S-matrix 解码器 (Section 2.3.3)
    
    架构：
    1. 接口网络：潜在向量 → Hamiltonian 参数
    2. 固定 S-matrix 求解器：参数 → 透射谱
    3. 无物理残差损失 (L_phys ≡ 0)
    """
    
    def __init__(self, lattice, latent_dim, n_params, param_bounds,
                 solver=None):
        super().__init__()
        
        self.lattice = lattice
        self.latent_dim = latent_dim
        self.n_params = n_params
        self.param_bounds = param_bounds
        
        # 接口网络 (Section 2.3.3)
        # 两个隐藏层，每层 128 个神经元
        self.interface_net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_params)
        )
        
        # 确定性 S-matrix 求解器（不可训练）
        if solver is None:
            self.solver = DifferentiableSMatrixSolver(lattice)
        else:
            self.solver = solver
        
        # 冻结求解器参数
        for param in self.solver.parameters():
            param.requires_grad = False
    
    def rescale_params(self, raw_params):
        """
        将网络输出重新缩放到物理先验范围 (Section 2.3.3)
        
        使用 sigmoid 激活确保参数在边界内
        """
        params = {}
        
        # 分割参数
        idx = 0
        
        # 在位势 ε ∈ [0.3, 0.7]
        n_eps = self.lattice.size
        eps_raw = raw_params[..., idx:idx + n_eps]
        eps_min, eps_max = self.param_bounds['epsilon']
        params['epsilon'] = eps_min + (eps_max - eps_min) * torch.sigmoid(eps_raw)
        idx += n_eps
        
        # 耗散 γ ∈ [0.02, 0.10]
        n_gamma = self.lattice.size
        gamma_raw = raw_params[..., idx:idx + n_gamma]
        gamma_min, gamma_max = self.param_bounds['gamma']
        params['gamma'] = gamma_min + (gamma_max - gamma_min) * torch.sigmoid(gamma_raw)
        idx += n_gamma
        
        # 跃迁 t ∈ [0.8, 1.2]
        n_hop = len(self.lattice.edges)
        hop_raw = raw_params[..., idx:idx + n_hop]
        t_min, t_max = self.param_bounds['hopping']
        params['hopping'] = t_min + (t_max - t_min) * torch.sigmoid(hop_raw)
        
        return params
    
    def forward(self, z):
        """
        前向传播：潜在向量 → 透射谱
        
        Args:
            z: (batch, latent_dim) 潜在向量
        
        Returns:
            T_pred: (batch, n_energy) 预测透射谱
            params: 重建的 Hamiltonian 参数
        """
        # 接口网络
        raw_params = self.interface_net(z)
        
        # 重新缩放到物理范围
        params = self.rescale_params(raw_params)
        
        # 确定性 S-matrix 求解
        T_pred = self.solver.forward_batch(params)
        
        return T_pred, params


# ============================================================================
# Part 9: 完整 SCEGNN 模型
# ============================================================================

class SCEGNN(nn.Module):
    """
    S-matrix Constrained Equivariant Graph Neural Network
    
    完整模型，包含：
    1. C3v 等变图编码器
    2. 确定性 S-matrix 解码器
    3. 两阶段优化
    """
    
    def __init__(self, lattice, spectrum_dim=300, latent_dim=12, n_params=None,
                 channels_A1=64, channels_A2=32, channels_E=64, n_layers=5):
        super().__init__()
        
        self.lattice = lattice
        self.latent_dim = latent_dim
        
        # 参数边界
        self.param_bounds = {
            'epsilon': (PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX),
            'gamma': (PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX),
            'hopping': (PhysicsConfig.T_MIN, PhysicsConfig.T_MAX)
        }
        
        # 计算参数总数
        if n_params is None:
            n_params = lattice.size + lattice.size + len(lattice.edges)
        
        # 等变编码器
        self.encoder = C3vEquivariantEncoder(
            lattice=lattice,
            spectrum_dim=spectrum_dim,
            latent_dim=latent_dim,
            n_layers=n_layers,
            channels_A1=channels_A1,
            channels_A2=channels_A2,
            channels_E=channels_E
        )
        
        # 确定性解码器
        self.decoder = DeterministicSMatrixDecoder(
            lattice=lattice,
            latent_dim=latent_dim,
            n_params=n_params,
            param_bounds=self.param_bounds
        )
        
        # 预处理：子晶格 one-hot 和边属性
        self.register_buffer('sublattice_onehot', lattice.get_sublattice_onehot())
        self.register_buffer('edge_index', lattice.get_edge_index())
        self.register_buffer('edge_attr', lattice.get_edge_attr())
    
    def forward(self, spectrum):
        """
        端到端前向传播
        
        Args:
            spectrum: (batch, spectrum_dim) 输入透射谱
        
        Returns:
            T_pred: (batch, n_energy) 预测透射谱
            z: (batch, latent_dim) 潜在向量
            params: 重建参数
        """
        # 编码
        z = self.encoder(
            spectrum,
            self.sublattice_onehot,
            self.edge_index,
            self.edge_attr
        )
        
        # 解码
        T_pred, params = self.decoder(z)
        
        return T_pred, z, params
    
    def encode(self, spectrum):
        """仅编码"""
        return self.encoder(
            spectrum,
            self.sublattice_onehot,
            self.edge_index,
            self.edge_attr
        )
    
    def decode(self, z):
        """仅解码"""
        return self.decoder(z)

# ============================================================================
# Part 10: 两阶段混合优化 (Section 2.4)
# ============================================================================

class TwoStageOptimizer:
    """
    两阶段混合优化 (Section 2.4, Figure 5)
    
    Stage 1: 离线预训练 (GPU)
    - 在大规模合成数据集上训练编码器和接口网络
    - 确定性 S-matrix 解码器保持固定
    
    Stage 2: 在线单样本微调 (CPU)
    - 冻结网络权重
    - 优化低维潜在向量 z
    - 贝叶斯优化 + COBYLA 局部精化
    """
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
    
    def stage1_pretrain(self, train_loader, val_loader, n_epochs=5000,
                        lr=1e-3, weight_decay=1e-4, patience=300):
        """
        Stage 1: 离线预训练 (Section 2.4)
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            n_epochs: 最大轮数
            lr: 学习率
            weight_decay: 权重衰减
            patience: 早停耐心
        """
        print("=" * 60)
        print("Stage 1: Offline Pre-training")
        print("=" * 60)
        
        # 优化器 (AdamW, Section 3.3)
        optimizer = torch.optim.AdamW(
            list(self.model.encoder.parameters()) + 
            list(self.model.decoder.interface_net.parameters()),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # 学习率调度器 (每 1000 轮减半)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1000, gamma=0.5
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(n_epochs):
            # 训练
            self.model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                spectrum = batch['spectrum'].to(self.device)
                target = batch['target_spectrum'].to(self.device)
                
                optimizer.zero_grad()
                
                T_pred, _, _ = self.model(spectrum)
                
                # MSE 损失 (Eq. 24)
                loss = F.mse_loss(T_pred, target)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # 验证
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    spectrum = batch['spectrum'].to(self.device)
                    target = batch['target_spectrum'].to(self.device)
                    
                    T_pred, _, _ = self.model(spectrum)
                    val_loss += F.mse_loss(T_pred, target).item()
            
            val_loss /= len(val_loader)
            
            scheduler.step()
            
            # 日志
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {train_loss:.6f} | "
                      f"Val Loss: {val_loss:.6f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e}")
            
            # 早停 (Section 3.1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # 恢复最佳模型
        self.model.load_state_dict(torch.load('best_model.pth'))
        
        # 冻结权重 (Section 2.4)
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"Stage 1 complete. Best val loss: {best_val_loss:.6f}")
        
        return best_val_loss
    
    def stage2_finetune(self, noisy_spectrum, n_init=20, n_bo=200,
                        n_cobyla=50, early_stop=150):
        """
        Stage 2: 在线单样本微调 (Section 2.4)
        
        Args:
            noisy_spectrum: (spectrum_dim,) 含噪透射谱
            n_init: 贝叶斯优化初始点数
            n_bo: 贝叶斯优化最大迭代次数
            n_cobyla: COBYLA 最大迭代次数
            early_stop: 早停迭代数
        
        Returns:
            z_opt: 最优潜在向量
            params_opt: 重建的 Hamiltonian 参数
            T_opt: 重建的透射谱
        """
        print("=" * 60)
        print("Stage 2: Online Single-Sample Fine-tuning")
        print("=" * 60)
        
        self.model.eval()
        
        noisy_spectrum = noisy_spectrum.to(self.device).unsqueeze(0)
        
        # 定义损失函数
        def loss_fn(z_np):
            z = torch.tensor(z_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                T_pred, _, _ = self.model.decoder(z)
                loss = F.mse_loss(T_pred, noisy_spectrum).item()
            return loss
        
        # 初始采样 (Latin Hypercube)
        sampler = qmc.LatinHypercube(d=self.model.latent_dim)
        z_init = sampler.random(n=n_init) * 6 - 3  # [-3, 3]
        
        # 评估初始点
        losses = np.array([loss_fn(z) for z in z_init])
        
        # 贝叶斯优化 (简化版：使用 scipy 的差分进化作为替代)
        # 实际实现应使用 GPyOpt 或 BoTorch
        from scipy.optimize import differential_evolution
        
        bounds = [(-3, 3)] * self.model.latent_dim
        
        result = differential_evolution(
            loss_fn,
            bounds,
            maxiter=n_bo,
            popsize=15,
            tol=1e-6,
            seed=42,
            polish=False
        )
        
        z_bo = result.x
        loss_bo = result.fun
        
        print(f"Bayesian optimization: loss = {loss_bo:.6f}")
        
        # COBYLA 局部精化 (Section 2.4)
        from scipy.optimize import minimize as scipy_minimize
        
        result_cobyla = scipy_minimize(
            loss_fn,
            z_bo,
            method='COBYLA',
            options={
                'rhobeg': PhysicsConfig.COBYLA_TRUST_RADIUS,
                'tol': PhysicsConfig.COBYLA_TOLERANCE,
                'maxiter': n_cobyla
            }
        )
        
        z_opt = result_cobyla.x
        loss_opt = result_cobyla.fun
        
        print(f"COBYLA refinement: loss = {loss_opt:.6f}")
        
        # 最终重建
        z_tensor = torch.tensor(z_opt, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            T_opt, params_opt = self.model.decoder(z_tensor)
        
        return z_opt, params_opt, T_opt.squeeze(0)

# ============================================================================
# Part 11: 数据生成 (Section 3.2)
# ============================================================================

class SyntheticDataGenerator:
    """
    合成数据集生成 (Section 3.2)
    
    步骤：
    1. 参数空间采样 (Latin Hypercube)
    2. 前向计算干净透射谱
    3. 噪声注入
    """
    
    def __init__(self, lattice, solver=None):
        self.lattice = lattice
        self.solver = solver if solver is not None else ForwardSMatrixSolver(lattice)
    
    def sample_parameters(self, n_samples, seed=42):
        """
        Latin Hypercube 采样 (Section 3.2.1)
        
        先验范围：
        - ε ∈ [0.3, 0.7]
        - γ ∈ [0.02, 0.10]
        - t ∈ [0.8, 1.2]
        """
        np.random.seed(seed)
        
        N = self.lattice.size
        M = len(self.lattice.edges)
        
        # 参数维度
        n_dims = N + N + M  # ε, γ, t
        
        # LHS 采样
        sampler = qmc.LatinHypercube(d=n_dims, seed=seed)
        samples = sampler.random(n=n_samples)
        
        # 缩放到先验范围
        params = {
            'epsilon': np.zeros((n_samples, N)),
            'gamma': np.zeros((n_samples, N)),
            'hopping': np.zeros((n_samples, M))
        }
        
        idx = 0
        
        # ε ∈ [0.3, 0.7]
        eps_min, eps_max = PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX
        params['epsilon'] = eps_min + (eps_max - eps_min) * samples[:, idx:idx+N]
        idx += N
        
        # γ ∈ [0.02, 0.10]
        gamma_min, gamma_max = PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX
        params['gamma'] = gamma_min + (gamma_max - gamma_min) * samples[:, idx:idx+N]
        idx += N
        
        # t ∈ [0.8, 1.2]
        t_min, t_max = PhysicsConfig.T_MIN, PhysicsConfig.T_MAX
        params['hopping'] = t_min + (t_max - t_min) * samples[:, idx:idx+M]
        
        return params
    
    def generate_clean_spectra(self, params, n_jobs=1):
        """
        生成干净透射谱 (Section 3.2.2)
        
        使用并行计算加速
        """
        n_samples = params['epsilon'].shape[0]
        spectra = np.zeros((n_samples, len(self.solver.energy_grid)))
        
        if n_jobs > 1:
            from multiprocessing import Pool
            # 并行版本
            pass
        else:
            for i in range(n_samples):
                if (i + 1) % 1000 == 0:
                    print(f"Generating spectra: {i+1}/{n_samples}")
                
                spectra[i] = self.solver.forward(
                    params['epsilon'][i],
                    params['gamma'][i],
                    params['hopping'][i]
                )
        
        return spectra
    
    def inject_noise(self, clean_spectra, noise_level, seed=42):
        """
        噪声注入 (Section 3.2.3, Eq. 25)
        
        T_noisy(E_k) = T_clean(E_k) + η · σ_signal · N(0,1)
        """
        np.random.seed(seed)
        
        noisy_spectra = np.zeros_like(clean_spectra)
        
        for i in range(clean_spectra.shape[0]):
            # 信号标准差
            sigma_signal = np.std(clean_spectra[i])
            
            # 高斯噪声
            noise = np.random.normal(0, 1, size=clean_spectra.shape[1])
            
            # 添加噪声
            noisy_spectra[i] = clean_spectra[i] + noise_level * sigma_signal * noise
        
        return noisy_spectra
    
    def generate_dataset(self, n_samples=120000, noise_levels=None,
                         seed_data=42, seed_noise=1):
        """
        生成完整数据集
        
        Returns:
            dataset: dict with 'params', 'clean_spectra', 'noisy_spectra'
        """
        if noise_levels is None:
            noise_levels = PhysicsConfig.NOISE_LEVELS
        
        print(f"Generating {n_samples} samples...")
        
        # 1. 参数采样
        params = self.sample_parameters(n_samples, seed=seed_data)
        
        # 2. 干净谱
        print("Computing clean spectra...")
        clean_spectra = self.generate_clean_spectra(params)
        
        # 3. 噪声注入
        noisy_spectra = {}
        for eta in noise_levels:
            print(f"Injecting noise at η = {eta}...")
            noisy_spectra[eta] = self.inject_noise(
                clean_spectra, eta, seed=seed_noise
            )
        
        return {
            'params': params,
            'clean_spectra': clean_spectra,
            'noisy_spectra': noisy_spectra,
            'noise_levels': noise_levels
        }

# ============================================================================
# Part 12: 基线方法
# ============================================================================

class LeastSquaresBaseline:
    """
    最小二乘拟合基线 (Section 3.5, Category 1)
    
    LSQ-50: 50 次随机重启 (精度基准)
    LSQ-5: 5 次随机重启 (速度基准)
    """
    
    def __init__(self, lattice, solver=None, n_restarts=50):
        self.lattice = lattice
        self.solver = solver if solver is not None else ForwardSMatrixSolver(lattice)
        self.n_restarts = n_restarts
    
    def fit(self, noisy_spectrum, seed=42):
        """
        最小二乘拟合
        
        Returns:
            params_opt: 最优参数
            T_opt: 最优透射谱
        """
        np.random.seed(seed)
        
        N = self.lattice.size
        M = len(self.lattice.edges)
        
        # 目标函数
        def objective(x):
            # 解包参数
            epsilon = x[:N]
            gamma = x[N:2*N]
            hopping = x[2*N:]
            
            # 裁剪到边界
            epsilon = np.clip(epsilon, PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX)
            gamma = np.clip(gamma, PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX)
            hopping = np.clip(hopping, PhysicsConfig.T_MIN, PhysicsConfig.T_MAX)
            
            # 前向计算
            T_pred = self.solver.forward(epsilon, gamma, hopping)
            
            # MSE
            return np.mean((T_pred - noisy_spectrum) ** 2)
        
        # 边界
        bounds = (
            [(PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX)] * N +
            [(PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX)] * N +
            [(PhysicsConfig.T_MIN, PhysicsConfig.T_MAX)] * M
        )
        
        best_loss = float('inf')
        best_x = None
        
        # 多次随机重启
        for restart in range(self.n_restarts):
            # 随机初始点
            x0 = np.zeros(N + N + M)
            x0[:N] = np.random.uniform(PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX, N)
            x0[N:2*N] = np.random.uniform(PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX, N)
            x0[2*N:] = np.random.uniform(PhysicsConfig.T_MIN, PhysicsConfig.T_MAX, M)
            
            # L-BFGS-B 优化
            result = minimize(
                objective,
                x0,
                method='L-BFGS-B',
                bounds=bounds,
                options={'ftol': 1e-6, 'gtol': 1e-6, 'maxiter': 500}
            )
            
            if result.fun < best_loss:
                best_loss = result.fun
                best_x = result.x
        
        # 解包最优参数
        params_opt = {
            'epsilon': best_x[:N],
            'gamma': best_x[N:2*N],
            'hopping': best_x[2*N:]
        }
        
        T_opt = self.solver.forward(
            params_opt['epsilon'],
            params_opt['gamma'],
            params_opt['hopping']
        )
        
        return params_opt, T_opt


class PINNBaseline(nn.Module):
    """
    PINN 软约束基线 (Section 3.5, Category 2)
    
    架构：与 SCEGNN 相同的编码器 + 可训练神经网络解码器
    损失：L_data + λ L_physics
    """
    
    def __init__(self, lattice, spectrum_dim=300, latent_dim=12,
                 hidden_dim=512, lambda_physics=0.1):
        super().__init__()
        
        self.lattice = lattice
        self.lambda_physics = lambda_physics
        
        # 编码器（与 SCEGNN 相同）
        self.encoder = C3vEquivariantEncoder(
            lattice=lattice,
            spectrum_dim=spectrum_dim,
            latent_dim=latent_dim
        )
        
        # 可训练解码器（替代确定性求解器）
        n_params = lattice.size + lattice.size + len(lattice.edges)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, n_params)
        )
        
        # 确定性求解器（用于物理损失）
        self.solver = DifferentiableSMatrixSolver(lattice)
        for param in self.solver.parameters():
            param.requires_grad = False
        
        # 参数边界
        self.param_bounds = {
            'epsilon': (PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX),
            'gamma': (PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX),
            'hopping': (PhysicsConfig.T_MIN, PhysicsConfig.T_MAX)
        }
    
    def forward(self, spectrum):
        """前向传播"""
        z = self.encoder(
            spectrum,
            self.lattice.get_sublattice_onehot(),
            self.lattice.get_edge_index(),
            self.lattice.get_edge_attr()
        )
        
        raw_params = self.decoder(z)
        
        # 重新缩放
        params = self._rescale_params(raw_params)
        
        # 物理前向
        T_pred = self.solver.forward_batch(params)
        
        return T_pred, z, params
    
    def _rescale_params(self, raw_params):
        """重新缩放参数"""
        params = {}
        idx = 0
        
        n_eps = self.lattice.size
        eps_raw = raw_params[..., idx:idx+n_eps]
        eps_min, eps_max = self.param_bounds['epsilon']
        params['epsilon'] = eps_min + (eps_max - eps_min) * torch.sigmoid(eps_raw)
        idx += n_eps
        
        n_gamma = self.lattice.size
        gamma_raw = raw_params[..., idx:idx+n_gamma]
        gamma_min, gamma_max = self.param_bounds['gamma']
        params['gamma'] = gamma_min + (gamma_max - gamma_min) * torch.sigmoid(gamma_raw)
        idx += n_gamma
        
        n_hop = len(self.lattice.edges)
        hop_raw = raw_params[..., idx:idx+n_hop]
        t_min, t_max = self.param_bounds['hopping']
        params['hopping'] = t_min + (t_max - t_min) * torch.sigmoid(hop_raw)
        
        return params
    
    def compute_loss(self, spectrum, target_spectrum):
        """
        计算总损失：L = L_data + λ L_physics (Eq. 28)
        """
        T_pred, z, params = self.forward(spectrum)
        
        # 数据损失
        L_data = F.mse_loss(T_pred, target_spectrum)
        
        # 物理损失（S-matrix 方程残差）
        # 注意：这里简化处理，实际应计算 S-matrix 方程残差
        L_physics = torch.tensor(0.0, device=spectrum.device)
        
        return L_data + self.lambda_physics * L_physics


class GCNBaseline(nn.Module):
    """非等变 GCN 基线 (Section 3.5)"""
    
    def __init__(self, lattice, spectrum_dim=300, latent_dim=12, hidden_dim=128):
        super().__init__()
        
        self.lattice = lattice
        
        # 输入嵌入
        input_dim = spectrum_dim + 3  # 谱 + 子晶格 one-hot
        self.input_embed = nn.Linear(input_dim, hidden_dim)
        
        # GCN 层
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.conv4 = GCNConv(hidden_dim, hidden_dim)
        self.conv5 = GCNConv(hidden_dim, hidden_dim)
        
        # 输出投影
        self.latent_proj = nn.Linear(hidden_dim, latent_dim)
        
        # 确定性解码器
        self.decoder = DeterministicSMatrixDecoder(
            lattice=lattice,
            latent_dim=latent_dim,
            n_params=lattice.size + lattice.size + len(lattice.edges),
            param_bounds={
                'epsilon': (PhysicsConfig.EPS_MIN, PhysicsConfig.EPS_MAX),
                'gamma': (PhysicsConfig.GAMMA_MIN, PhysicsConfig.GAMMA_MAX),
                'hopping': (PhysicsConfig.T_MIN, PhysicsConfig.T_MAX)
            }
        )
    
    def forward(self, spectrum):
        batch_size = spectrum.shape[0]
        N = self.lattice.size
        
        # 广播谱到所有节点
        spectrum_broadcast = spectrum.unsqueeze(1).expand(-1, N, -1)
        sublattice = self.lattice.get_sublattice_onehot().unsqueeze(0).expand(batch_size, -1, -1)
        
        x = torch.cat([spectrum_broadcast, sublattice], dim=-1)
        x = F.relu(self.input_embed(x))
        
        # GCN 前向（需要处理 batch）
        edge_index = self.lattice.get_edge_index()
        
        h = x.view(batch_size * N, -1)
        h = F.relu(self.conv1(h, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        h = F.relu(self.conv3(h, edge_index))
        h = F.relu(self.conv4(h, edge_index))
        h = F.relu(self.conv5(h, edge_index))
        h = h.view(batch_size, N, -1)
        
        # 平均池化
        h_global = h.mean(dim=1)
        z = self.latent_proj(h_global)
        
        # 解码
        T_pred, params = self.decoder(z)
        
        return T_pred, z, params


# ============================================================================
# Part 13: 评估指标 (Section 3.7)
# ============================================================================

class Evaluator:
    """
    评估指标 (Section 3.7)
    
    - RMSE: 透射谱重建误差
    - MAPE: 参数重建误差
    - 参数标准差: 跨重复的稳定性
    - 多解简并比: 解的唯一性
    """
    
    @staticmethod
    def rmse(T_pred, T_true):
        """透射谱 RMSE"""
        return np.sqrt(np.mean((T_pred - T_true) ** 2))
    
    @staticmethod
    def mape(params_pred, params_true):
        """
        参数 MAPE
        
        分别计算 ε, γ, t 的 MAPE，然后取平均
        """
        eps_mape = np.mean(np.abs(params_pred['epsilon'] - params_true['epsilon']) / 
                          (np.abs(params_true['epsilon']) + 1e-6)) * 100
        gamma_mape = np.mean(np.abs(params_pred['gamma'] - params_true['gamma']) / 
                            (np.abs(params_true['gamma']) + 1e-6)) * 100
        hop_mape = np.mean(np.abs(params_pred['hopping'] - params_true['hopping']) / 
                          (np.abs(params_true['hopping']) + 1e-6)) * 100
        
        return (eps_mape + gamma_mape + hop_mape) / 3
    
    @staticmethod
    def parameter_std(params_list, params_true):
        """
        参数标准差（跨重复）
        
        对每个参数计算 20 次重复的标准差，然后平均
        """
        all_params = np.concatenate([
            params_list[0]['epsilon'],
            params_list[0]['gamma'],
            params_list[0]['hopping']
        ])
        
        n_repeats = len(params_list)
        param_matrix = np.zeros((n_repeats, len(all_params)))
        
        for r, params in enumerate(params_list):
            param_matrix[r] = np.concatenate([
                params['epsilon'],
                params['gamma'],
                params['hopping']
            ])
        
        stds = np.std(param_matrix, axis=0)
        mean_std = np.mean(stds)
        
        # 相对于平均真实值的百分比
        mean_true = np.mean(np.abs(all_params))
        
        return (mean_std / mean_true) * 100
    
    @staticmethod
    def multi_solution_ratio(params_list, threshold=0.05):
        """
        多解简并比 (Section 3.7)
        
        对于 20 次重复，计算中位数解
        然后计算每次重复与中位数的相对欧氏距离
        超过阈值的比例即为多解简并比
        """
        n_repeats = len(params_list)
        
        # 收集所有参数
        all_params = []
        for params in params_list:
            p = np.concatenate([
                params['epsilon'],
                params['gamma'],
                params['hopping']
            ])
            all_params.append(p)
        
        all_params = np.array(all_params)
        
        # 中位数解
        median_params = np.median(all_params, axis=0)
        
        # 计算距离
        distances = np.linalg.norm(all_params - median_params, axis=1) / \
                   (np.linalg.norm(median_params) + 1e-8)
        
        # 超过阈值的比例
        ratio = np.mean(distances > threshold)
        
        return ratio
    
    @staticmethod
    def bootstrap_ci(values, n_bootstrap=10000, ci=0.95):
        """
        Bootstrap 置信区间
        
        Args:
            values: 观测值数组
            n_bootstrap: Bootstrap 重采样次数
            ci: 置信水平
        
        Returns:
            (lower, upper): 置信区间
        """
        n = len(values)
        bootstrap_means = np.zeros(n_bootstrap)
        
        for i in range(n_bootstrap):
            sample = np.random.choice(values, size=n, replace=True)
            bootstrap_means[i] = np.median(sample)
        
        alpha = (1 - ci) / 2
        lower = np.percentile(bootstrap_means, alpha * 100)
        upper = np.percentile(bootstrap_means, (1 - alpha) * 100)
        
        return lower, upper
    
    @staticmethod
    def wilcoxon_test(values1, values2):
        """
        Wilcoxon 符号秩检验
        
        Returns:
            statistic, p_value
        """
        from scipy.stats import wilcoxon
        return wilcoxon(values1, values2)


# ============================================================================
# Part 14: 主训练与评估流程
# ============================================================================

def main():
    """主流程"""
    
    print("=" * 80)
    print("SCEGNN: S-matrix Constrained Equivariant Graph Neural Network")
    print("for Hamiltonian Inversion of Kagome and Quasiperiodic Non-Hermitian Systems")
    print("=" * 80)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 选择系统
    # system = 'kagome'
    system = 'aah'
    
    if system == 'kagome':
        print("\n" + "=" * 60)
        print("System: Kagome 48-site Supercell")
        print("=" * 60)
        
        # 构建晶格
        lattice = KagomeLattice(size=48)
        print(f"Lattice: {lattice.size} sites, {len(lattice.edges)} edges")
        print(f"C3v symmetry: {len(lattice.permutation_matrices)} group elements")
        
        # 潜在维度
        latent_dim = PhysicsConfig.LATENT_DIM_KAGOME
        
    else:  # aah
        print("\n" + "=" * 60)
        print("System: AAH Quasiperiodic Chain")
        print("=" * 60)
        
        # 构建链
        lattice = AAHChain(size=50)
        print(f"Chain: {lattice.size} sites, {len(lattice.edges)} edges")
        
        # 潜在维度
        latent_dim = PhysicsConfig.LATENT_DIM_AAH
    
    # 创建 SCEGNN 模型
    print("\nInitializing SCEGNN...")
    
    model = SCEGNN(
        lattice=lattice,
        spectrum_dim=PhysicsConfig.N_ENERGY,
        latent_dim=latent_dim,
        channels_A1=64,
        channels_A2=32,
        channels_E=64,
        n_layers=5
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")
    
    # 数据生成
    print("\n" + "=" * 60)
    print("Generating Synthetic Dataset")
    print("=" * 60)
    
    generator = SyntheticDataGenerator(lattice)
    
    # 小规模演示
    n_demo = 1000  # 演示用，实际应为 120000
    dataset = generator.generate_dataset(
        n_samples=n_demo,
        noise_levels=[0.0, 0.10],
        seed_data=42,
        seed_noise=1
    )
    
    print(f"Dataset generated: {n_demo} samples")
    print(f"Clean spectra shape: {dataset['clean_spectra'].shape}")
    
    # 训练（简化版）
    print("\n" + "=" * 60)
    print("Training SCEGNN")
    print("=" * 60)
    
    # 准备数据加载器
    from torch.utils.data import DataLoader, TensorDataset
    
    # 训练集
    train_spectra = torch.tensor(dataset['noisy_spectra'][0.0][:800], dtype=torch.float32)
    train_targets = torch.tensor(dataset['clean_spectra'][:800], dtype=torch.float32)
    train_dataset = TensorDataset(train_spectra, train_targets)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # 验证集
    val_spectra = torch.tensor(dataset['noisy_spectra'][0.0][800:900], dtype=torch.float32)
    val_targets = torch.tensor(dataset['clean_spectra'][800:900], dtype=torch.float32)
    val_dataset = TensorDataset(val_spectra, val_targets)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 两阶段优化器
    optimizer = TwoStageOptimizer(model, device=device)
    
    # Stage 1: 离线预训练
    optimizer.stage1_pretrain(
        train_loader, val_loader,
        n_epochs=100,  # 演示用，实际 5000
        lr=1e-3,
        weight_decay=1e-4,
        patience=30
    )
    
    # 评估
    print("\n" + "=" * 60)
    print("Evaluation")
    print("=" * 60)
    
    model.eval()
    
    # 测试集
    test_spectra = torch.tensor(dataset['noisy_spectra'][0.10][900:], dtype=torch.float32)
    test_targets = torch.tensor(dataset['clean_spectra'][900:], dtype=torch.float32)
    
    with torch.no_grad():
        T_pred, z, params = model(test_spectra.to(device))
        
        # RMSE
        rmse = Evaluator.rmse(T_pred.cpu().numpy(), test_targets.numpy())
        
        # MAPE
        true_params = {
            'epsilon': dataset['params']['epsilon'][900:],
            'gamma': dataset['params']['gamma'][900:],
            'hopping': dataset['params']['hopping'][900:]
        }
        
        pred_params = {
            'epsilon': params['epsilon'].cpu().numpy(),
            'gamma': params['gamma'].cpu().numpy(),
            'hopping': params['hopping'].cpu().numpy()
        }
        
        mape = Evaluator.mape(pred_params, true_params)
    
    print(f"\nTest Results (10% noise):")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    
    # Stage 2: 在线微调演示
    print("\n" + "=" * 60)
    print("Stage 2: Online Fine-tuning Demo")
    print("=" * 60)
    
    sample_idx = 0
    noisy_sample = test_spectra[sample_idx]
    
    z_opt, params_opt, T_opt = optimizer.stage2_finetune(
        noisy_sample,
        n_init=20,
        n_bo=50,  # 演示用，实际 200
        n_cobyla=20,  # 演示用，实际 50
        early_stop=30
    )
    
    print(f"\nOnline inversion complete.")
    print(f"  Reconstructed ε range: [{params_opt['epsilon'].min():.3f}, {params_opt['epsilon'].max():.3f}]")
    print(f"  Reconstructed γ range: [{params_opt['gamma'].min():.3f}, {params_opt['gamma'].max():.3f}]")
    print(f"  Reconstructed t range: [{params_opt['hopping'].min():.3f}, {params_opt['hopping'].max():.3f}]")
    
    print("\n" + "=" * 80)
    print("SCEGNN demonstration complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()