import torch
import os

# ===================== 论文 SCEGNN 全局配置 =====================
class Config:
    # ------------ 硬件与随机种子 ------------
    SEED = 42
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True

    # ------------ 数据路径 ------------
    DATA_CSV_PATH = "./SCEGNN.csv"

    # ------------ 晶格系统选择 ------------
    LATTICE_TYPE = "Kagome"  # 可选: Kagome / AAH
    N_SITES = 48 if LATTICE_TYPE == "Kagome" else 50  # 格点数
    # Kagome: C3v点群 | AAH: 准周期链(置换不变)

    # ------------ 物理参数（论文取值）------------
    GAMMA_L = 0.1    # 左右引线耦合强度
    GAMMA_R = 0.1
    ENERGY_MIN = -3.5
    ENERGY_MAX = 3.5
    N_ENERGY_POINTS = 300  # 能量网格点数
    # 哈密顿参数范围
    EPS_RANGE = [0.3, 0.7]      # 在位势
    GAMMA_RANGE = [0.02, 0.10]  # 耗散系数
    T_RANGE = [0.8, 1.2]        # 跃迁振幅

    # ------------ 噪声配置（0%/2%/5%/10% 高斯噪声）------------
    NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10]
    CURRENT_NOISE = 0.10  # 当前使用噪声等级

    # ------------ 数据集配置 ------------
    TOTAL_SAMPLES = 120000
    TRAIN_RATIO = 0.833   # 100k训练
    VAL_RATIO = 0.083     # 10k验证
    TEST_RATIO = 0.084    # 10k测试

    # ------------ 等变GNN超参数 ------------
    NUM_EQUIV_LAYERS = 5  # 消息传递层数
    # C3v不可约表示通道 (A1, A2, E)
    A1_CHANNELS = 64
    A2_CHANNELS = 32
    E_CHANNELS = 64
    DROPOUT = 0.2

    # ------------ 隐空间维度（论文取值）------------
    LATENT_DIM = 12 if LATTICE_TYPE == "Kagome" else 8

    # ------------ 接口网络 ------------
    INTERFACE_HIDDEN = 128
    INTERFACE_LAYERS = 2

    # ------------ 训练超参数（离线预训练）------------
    BATCH_SIZE = 32
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    EPOCHS = 5000
    EARLY_STOP_PATIENCE = 300
    LR_DECAY_STEP = 1000
    LR_DECAY_RATE = 0.5

    # ------------ 在线优化：贝叶斯 + COBYLA ------------
    BO_INIT_POINTS = 20
    BO_MAX_ITER = 200
    COBYLA_MAX_ITER = 50
    COBYLA_TOL = 1e-6
    LATENT_BOUND = [-3.0, 3.0]  # 隐变量取值范围

    # ------------ 评估指标 ------------
    MULTI_SOLUTION_THRESH = 0.05  # 5%相对距离阈值

# 全局单例配置
cfg = Config()
