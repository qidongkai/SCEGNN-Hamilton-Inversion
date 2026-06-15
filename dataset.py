import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from config import cfg

# ===================== 数据集类 =====================
class LatticeDataset(Dataset):
    def __init__(self):
        self.samples = self._load_or_generate()
        self.adj = self._build_lattice_adj()
        self.scaler = StandardScaler()
        self._normalize()

    def _build_lattice_adj(self):
        """构建晶格邻接矩阵"""
        n = cfg.N_SITES
        adj = np.zeros((n, n), dtype=np.float32)
        for i in range(n-1):
            adj[i, i+1] = 1.0
            adj[i+1, i] = 1.0
        np.fill_diagonal(adj, 1.0)
        return torch.from_numpy(adj).to(cfg.DEVICE)

    def _generate_hamilton_samples(self):
        """拉丁超立方采样生成哈密顿参数（论文标准采样）"""
        from scipy.stats.qmc import LatinHypercube
        sampler = LatinHypercube(d=3*cfg.N_SITES, seed=cfg.SEED)
        sample = sampler.random(n=cfg.TOTAL_SAMPLES)
        # 缩放到物理范围
        eps = cfg.EPS_RANGE[0] + (cfg.EPS_RANGE[1]-cfg.EPS_RANGE[0]) * sample[:, :cfg.N_SITES]
        gamma = cfg.GAMMA_RANGE[0] + (cfg.GAMMA_RANGE[1]-cfg.GAMMA_RANGE[0]) * sample[:, cfg.N_SITES:2*cfg.N_SITES]
        t = cfg.T_RANGE[0] + (cfg.T_RANGE[1]-cfg.T_RANGE[0]) * sample[:, 2*cfg.N_SITES:]
        return np.concatenate([eps, gamma, t], axis=1)

    def _add_gaussian_noise(self, T_clean):
        """添加论文高斯噪声"""
        noise_std = cfg.CURRENT_NOISE * np.std(T_clean)
        noise = np.random.normal(0, noise_std, size=T_clean.shape)
        return T_clean + noise

    def _load_or_generate(self):
        """加载CSV或生成数据集"""
        try:
            df = pd.read_csv(cfg.DATA_CSV_PATH)
            data = df.values.astype(np.float32)
        except:
            print("CSV文件不存在，自动生成数据集...")
            ham_samples = self._generate_hamilton_samples()
            data = []
            from physics_solver import physics_solver
            for params in ham_samples:
                eps = params[:cfg.N_SITES]
                gamma = params[cfg.N_SITES:2*cfg.N_SITES]
                t = params[2*cfg.N_SITES:]
                T_clean = physics_solver.compute_transmission((eps, gamma, t))
                T_noisy = self._add_gaussian_noise(T_clean)
                data.append(np.concatenate([T_noisy, params]))
            data = np.array(data, dtype=np.float32)
        return data

    def _normalize(self):
        """特征归一化"""
        feat = self.samples[:, :cfg.N_ENERGY_POINTS]
        self.samples[:, :cfg.N_ENERGY_POINTS] = self.scaler.fit_transform(feat)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]
        feat = torch.from_numpy(data[:cfg.N_ENERGY_POINTS]).to(cfg.DEVICE)
        label = torch.from_numpy(data[cfg.N_ENERGY_POINTS:]).to(cfg.DEVICE)
        return feat, label, self.adj

# 数据加载器生成
def get_dataloaders():
    dataset = LatticeDataset()
    total = len(dataset)
    train_len = int(total * cfg.TRAIN_RATIO)
    val_len = int(total * cfg.VAL_RATIO)
    test_len = total - train_len - val_len
    train_set, val_set, test_set = torch.utils.data.random_split(
        dataset, [train_len, val_len, test_len], generator=torch.Generator().manual_seed(cfg.SEED)
    )
    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader
