import numpy as np
import torch
from scipy.optimize import minimize
from emukit.core import ParameterSpace, ContinuousParameter
from emukit.bayesian_optimization.acquisitions import ExpectedImprovement
from emukit.bayesian_optimization.loops import BayesianOptimizationLoop
from emukit.model_wrappers.gpy_model_wrappers import GPyModelWrapper
import GPy
from config import cfg
from model import SCEGNN

# ===================== 论文两阶段优化 =====================
class TwoStageOptimizer:
    def __init__(self, model: SCEGNN):
        self.model = model
        self.latent_dim = cfg.LATENT_DIM
        self.bounds = [cfg.LATENT_BOUND] * self.latent_dim

    def offline_pretrain(self, train_loader, val_loader, optimizer, scheduler):
        """阶段1：GPU离线预训练（论文第一阶段）"""
        self.model.train()
        best_val_loss = float("inf")
        patience_cnt = 0
        for epoch in range(cfg.EPOCHS):
            train_loss = 0.0
            for feat, _, adj in train_loader:
                optimizer.zero_grad()
                T_pred, _ = self.model(feat, adj)
                loss = torch.nn.MSELoss()(T_pred, feat[:cfg.N_ENERGY_POINTS])
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # 验证
            val_loss = self._val_loop(val_loader)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= cfg.EARLY_STOP_PATIENCE:
                    print("离线预训练早停")
                    break
            if epoch % cfg.LR_DECAY_STEP == 0:
                for g in optimizer.param_groups:
                    g["lr"] *= cfg.LR_DECAY_RATE
        # 冻结网络权重
        for param in self.model.parameters():
            param.requires_grad = False

    def _val_loop(self, val_loader):
        self.model.eval()
        loss_total = 0.0
        with torch.no_grad():
            for feat, _, adj in val_loader:
                T_pred, _ = self.model(feat, adj)
                loss = torch.nn.MSELoss()(T_pred, feat[:cfg.N_ENERGY_POINTS])
                loss_total += loss.item()
        return loss_total / len(val_loader)

    def online_bayes_cobyla(self, feat, adj):
        """阶段2：在线贝叶斯优化 + COBYLA局部求精（论文第二阶段）"""
        # 构造参数空间
        space = ParameterSpace([ContinuousParameter(f"z{i}", *cfg.LATENT_BOUND) for i in range(self.latent_dim)])
        # 目标函数
        def loss_func(z_np):
            z = torch.from_numpy(z_np).float().to(cfg.DEVICE)
            T_pred, _ = self.model(feat, adj)
            loss = torch.nn.MSELoss()(T_pred, feat[:cfg.N_ENERGY_POINTS])
            return np.array([[loss.item()]])
        # 贝叶斯优化
        kernel = GPy.kern.Matern52(input_dim=self.latent_dim)
        gpy_model = GPyModelWrapper(GPy.models.GPRegression(np.zeros((1, self.latent_dim)), np.zeros((1, 1)), kernel))
        ei = ExpectedImprovement(gpy_model)
        bo_loop = BayesianOptimizationLoop(model=gpy_model, acquisition=ei, space=space)
        bo_loop.run_loop(loss_func, cfg.BO_MAX_ITER)
        best_z = bo_loop.get_best_x()[0]
        # COBYLA局部求精
        res = minimize(loss_func, best_z, method="COBYLA", bounds=self.bounds, tol=cfg.COBYLA_TOL)
        return res.x
