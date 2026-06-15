import numpy as np
import torch
from config import cfg
from model import SCEGNN

# ===================== 评估指标（论文定义：RMSE/MAPE/多解率） =====================
def compute_rmse(T_pred, T_true):
    """透射谱RMSE"""
    return np.sqrt(np.mean((T_pred - T_true) ** 2))

def compute_mape(param_pred, param_true):
    """参数平均绝对百分比误差"""
    eps = 1e-6
    return np.mean(np.abs(param_pred - param_true) / (np.abs(param_true) + eps)) * 100

def compute_multi_solution_ratio(param_list):
    """多解退化率（论文5%阈值）"""
    params = np.array(param_list)
    median = np.median(params, axis=0)
    dists = np.linalg.norm(params - median, axis=1) / np.linalg.norm(median)
    cnt = np.sum(dists > cfg.MULTI_SOLUTION_THRESH)
    return cnt / len(params)

def evaluate(model: SCEGNN, test_loader, opt):
    """完整测试评估"""
    model.eval()
    rmse_list = []
    mape_list = []
    param_records = []
    with torch.no_grad():
        for feat, label, adj in test_loader:
            # 在线优化求解隐变量
            best_z = opt.online_bayes_cobyla(feat, adj)
            z = torch.from_numpy(best_z).float().to(cfg.DEVICE)
            T_pred, _ = model(feat, adj)
            ham_pred = model.latent2params(z)
            ham_true = (
                label[:cfg.N_SITES].cpu().numpy(),
                label[cfg.N_SITES:2*cfg.N_SITES].cpu().numpy(),
                label[2*cfg.N_SITES:].cpu().numpy()
            )
            # 计算指标
            rmse_list.append(compute_rmse(T_pred.cpu().numpy(), feat.cpu().numpy()[:cfg.N_ENERGY_POINTS]))
            mape_list.append(compute_mape(np.concatenate(ham_pred), np.concatenate(ham_true)))
            param_records.append(np.concatenate(ham_pred))
    avg_rmse = np.mean(rmse_list)
    avg_mape = np.mean(mape_list)
    multi_ratio = compute_multi_solution_ratio(param_records)
    print(f"测试结果 RMSE: {avg_rmse:.4f} | MAPE: {avg_mape:.2f}% | 多解率: {multi_ratio:.2%}")
    return avg_rmse, avg_mape, multi_ratio
