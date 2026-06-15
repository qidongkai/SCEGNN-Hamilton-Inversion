import torch
from config import cfg
from dataset import get_dataloaders
from model import SCEGNN
from optimizer_stage import TwoStageOptimizer
from train_eval import evaluate

def main():
    # 1. 加载数据
    print("加载数据集...")
    train_loader, val_loader, test_loader = get_dataloaders()
    input_dim = cfg.N_ENERGY_POINTS

    # 2. 初始化模型
    print("初始化SCEGNN模型...")
    model = SCEGNN(input_dim).to(cfg.DEVICE)

    # 3. 优化器与学习率调度
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.ReduceLROnPlateau(optimizer, mode="min", factor=cfg.LR_DECAY_RATE, patience=cfg.LR_DECAY_STEP)

    # 4. 两阶段优化
    print("===== 开始离线预训练 =====")
    two_stage_opt = TwoStageOptimizer(model)
    two_stage_opt.offline_pretrain(train_loader, val_loader, optimizer, scheduler)

    # 5. 测试评估
    print("===== 开始在线测试评估 =====")
    evaluate(model, test_loader, two_stage_opt)

if __name__ == "__main__":
    main()
