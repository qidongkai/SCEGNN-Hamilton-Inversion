import os
import sys
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import scipy.sparse as sp
from typing import Dict, List, Tuple, Optional

# 忽略无关警告
warnings.filterwarnings('ignore')
# 设置随机种子
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# ====================== 1. 配置类（复杂参数管理） ======================
class Config:
    def __init__(self):
        # 数据路径
        self.data_path = "SCEGNN.csv"
        # 设备配置
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # 图构造参数
        self.k_neighbors = 10  # K近邻构造图
        self.graph_norm = True  # 图归一化
        self.self_loop = True  # 自环
        # 模型参数
        self.in_channels = None  # 输入维度（动态确定）
        self.hidden_channels = [128, 256, 128]  # 多尺度隐藏层
        self.out_channels = None  # 输出维度（动态确定）
        self.spatial_heads = 4  # 空间注意力头数
        self.channel_heads = 4  # 通道注意力头数
        self.dropout = 0.3
        self.layer_norm = True
        # 训练参数
        self.batch_size = 32
        self.epochs = 100
        self.lr = 1e-3
        self.weight_decay = 1e-4
        self.patience = 15  # 早停耐心值
        self.min_lr = 1e-6
        # 路径配置
        self.save_path = "./scegnn_checkpoints"
        self.fig_path = "./scegnn_figures"
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.fig_path, exist_ok=True)

# ====================== 2. 数据集处理（复杂预处理） ======================
class SCEGNNDataset(Dataset):
    def __init__(self, config: Config):
        self.config = config
        self.df = self._load_data()
        self.features, self.labels = self._preprocess_data()
        self.adj_matrix = self._construct_adjacency_matrix()
        # 特征归一化
        self.features = self._normalize_features(self.features)

    def _load_data(self) -> pd.DataFrame:
        """加载数据并处理缺失值"""
        df = pd.read_csv(self.config.data_path)
        # 复杂缺失值处理：数值列填充中位数，类别列填充众数
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)
        return df

    def _preprocess_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """特征和标签预处理"""
        # 分离特征和标签（假设最后一列是标签）
        features = self.df.iloc[:, :-1].values
        labels = self.df.iloc[:, -1].values

        # 处理类别特征（标签编码）
        label_encoders = {}
        for i in range(features.shape[1]):
            if isinstance(features[0, i], str):
                le = LabelEncoder()
                features[:, i] = le.fit_transform(features[:, i])
                label_encoders[i] = le

        # 标签编码（分类任务）
        le_label = LabelEncoder()
        labels = le_label.fit_transform(labels)

        # 更新配置的输入/输出维度
        self.config.in_channels = features.shape[1]
        self.config.out_channels = len(np.unique(labels))

        return features.astype(np.float32), labels.astype(np.int64)

    def _construct_adjacency_matrix(self) -> sp.csr_matrix:
        """基于K近邻构造邻接矩阵（复杂图构造逻辑）"""
        # 计算特征相似度（余弦相似度）
        from sklearn.metrics.pairwise import cosine_similarity
        similarity = cosine_similarity(self.features)

        # 构建K近邻图
        n_nodes = similarity.shape[0]
        adj = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            # 取Top-K相似的节点（排除自身）
            top_k_idx = np.argsort(similarity[i])[-(self.config.k_neighbors + 1):-1]
            adj[i, top_k_idx] = 1
            adj[top_k_idx, i] = 1  # 无向图

        # 添加自环
        if self.config.self_loop:
            np.fill_diagonal(adj, 1)

        # 归一化邻接矩阵（对称归一化）
        if self.config.graph_norm:
            adj = sp.csr_matrix(adj)
            row_sum = np.array(adj.sum(1))
            d_inv_sqrt = np.power(row_sum, -0.5).flatten()
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

        return adj

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """特征标准化"""
        scaler = StandardScaler()
        return scaler.fit_transform(features)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """返回单样本：特征、标签、邻接矩阵（批量适配）"""
        # 注：图任务中邻接矩阵是全局的，这里返回全局邻接矩阵的切片（适配批量）
        adj = self.adj_matrix[idx].toarray().astype(np.float32) if self.config.batch_size == 1 else self.adj_matrix.toarray().astype(np.float32)
        return {
            "features": torch.from_numpy(self.features[idx]),
            "labels": torch.from_numpy(np.array(self.labels[idx])),
            "adj": torch.from_numpy(adj)
        }

# ====================== 3. SCEGNN核心模块（复杂网络结构） ======================
class SpatialAttentionLayer(nn.Module):
    """空间增强注意力层（多头部）"""
    def __init__(self, in_channels: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.in_channels = in_channels
        self.head_channels = in_channels // heads
        assert self.head_channels * heads == in_channels, "in_channels must be divisible by heads"

        # 注意力参数
        self.q = nn.Linear(in_channels, in_channels)
        self.k = nn.Linear(in_channels, in_channels)
        self.v = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(in_channels, in_channels)
        self.layer_norm = nn.LayerNorm(in_channels)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 特征矩阵 [B, N, C] (B:批量, N:节点数, C:通道数)
            adj: 邻接矩阵 [B, N, N]
        """
        B, N, C = x.shape
        residual = x

        # 线性变换 + 多头拆分
        q = self.q(x).reshape(B, N, self.heads, self.head_channels).permute(0, 2, 1, 3)  # [B, H, N, C/H]
        k = self.k(x).reshape(B, N, self.heads, self.head_channels).permute(0, 2, 1, 3)
        v = self.v(x).reshape(B, N, self.heads, self.head_channels).permute(0, 2, 1, 3)

        # 注意力计算
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_channels)  # [B, H, N, N]
        # 邻接矩阵掩码（只关注邻接节点）
        adj_mask = (adj == 0).unsqueeze(1).repeat(1, self.heads, 1, 1)  # [B, H, N, N]
        attn_scores.masked_fill_(adj_mask, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 注意力加权
        out = torch.matmul(attn_weights, v)  # [B, H, N, C/H]
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)  # [B, N, C]
        out = self.out_proj(out)
        out = self.dropout(out) + residual
        out = self.layer_norm(out)

        return out

class ChannelAttentionLayer(nn.Module):
    """通道增强注意力层（多头部）"""
    def __init__(self, in_channels: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.in_channels = in_channels
        self.channel_heads = in_channels // heads

        # 通道注意力参数
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_channels // 2, in_channels)
        )
        self.sigmoid = nn.Sigmoid()
        self.layer_norm = nn.LayerNorm(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 特征矩阵 [B, N, C]
        """
        B, N, C = x.shape
        residual = x

        # 空间维度池化
        x_avg = self.avg_pool(x.transpose(1, 2)).transpose(1, 2)  # [B, N, 1]
        x_max = self.max_pool(x.transpose(1, 2)).transpose(1, 2)  # [B, N, 1]
        # 拼接池化特征
        x_pool = torch.cat([x_avg, x_max], dim=-1).squeeze(-1)  # [B, N, 2] -> [B, N]
        # 通道注意力权重
        attn_weights = self.fc(x_pool).reshape(B, N, C)  # [B, N, C]
        attn_weights = self.sigmoid(attn_weights)

        # 通道加权
        out = x * attn_weights
        out = out + residual
        out = self.layer_norm(out)

        return out

class SCEGNNBlock(nn.Module):
    """SCEGNN基本块：空间增强 + 通道增强 + 残差"""
    def __init__(self, in_channels: int, hidden_channels: int, spatial_heads: int, channel_heads: int, dropout: float):
        super().__init__()
        # 空间增强分支
        self.spatial_attn = SpatialAttentionLayer(in_channels, spatial_heads, dropout)
        # 通道增强分支
        self.channel_attn = ChannelAttentionLayer(in_channels, channel_heads, dropout)
        # 特征变换
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, in_channels)
        )
        self.layer_norm = nn.LayerNorm(in_channels) if config.layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # 空间增强
        x_spatial = self.spatial_attn(x, adj)
        # 通道增强
        x_channel = self.channel_attn(x_spatial)
        # MLP变换 + 残差
        out = self.mlp(x_channel) + x
        out = self.layer_norm(out)
        return out

class SCEGNN(nn.Module):
    """完整的SCEGNN网络"""
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.in_channels = config.in_channels
        self.hidden_channels = config.hidden_channels
        self.out_channels = config.out_channels
        self.dropout = config.dropout

        # 输入投影层（适配多尺度）
        self.input_proj = nn.Linear(self.in_channels, self.hidden_channels[0])
        # 多块SCEGNN
        self.blocks = nn.ModuleList()
        for i in range(len(self.hidden_channels)):
            in_c = self.hidden_channels[i-1] if i > 0 else self.hidden_channels[0]
            out_c = self.hidden_channels[i]
            self.blocks.append(
                SCEGNNBlock(
                    in_channels=in_c,
                    hidden_channels=out_c,
                    spatial_heads=config.spatial_heads,
                    channel_heads=config.channel_heads,
                    dropout=config.dropout
                )
            )
        # 输出层
        self.output_proj = nn.Sequential(
            nn.Linear(self.hidden_channels[-1], self.hidden_channels[-1] // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_channels[-1] // 2, self.out_channels)
        )

    def forward(self, features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, C] -> 扩展为 [B, N, C] (N=1 for single sample, N=all nodes for batch)
            adj: [B, N, N]
        """
        # 适配批量维度和节点维度
        if len(features.shape) == 2:
            features = features.unsqueeze(1)  # [B, 1, C]
        if len(adj.shape) == 2:
            adj = adj.unsqueeze(0)  # [1, N, N]

        # 输入投影
        x = self.input_proj(features)  # [B, N, H0]
        # 多块前向
        for block in self.blocks:
            x = block(x, adj)
        # 全局平均池化（节点维度）
        x = torch.mean(x, dim=1)  # [B, H_last]
        # 输出预测
        out = self.output_proj(x)  # [B, num_classes]

        return out

# ====================== 4. 训练/验证/测试（复杂训练流程） ======================
class Trainer:
    def __init__(self, config: Config, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader):
        self.config = config
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 损失函数（分类任务）
        self.criterion = nn.CrossEntropyLoss()
        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            min_lr=config.min_lr,
            verbose=True
        )
        # 早停
        self.early_stopping = EarlyStopping(patience=config.patience, save_path=config.save_path)

        # 记录训练过程
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            features = batch["features"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)
            adj = batch["adj"].to(self.config.device)

            self.optimizer.zero_grad()
            outputs = self.model(features, adj)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # 梯度裁剪
            self.optimizer.step()

            # 计算指标
            preds = torch.argmax(outputs, dim=1)
            acc = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())
            total_loss += loss.item() * features.shape[0]
            total_acc += acc * features.shape[0]

            pbar.set_postfix({"loss": loss.item(), "acc": acc})

        avg_loss = total_loss / len(self.train_loader.dataset)
        avg_acc = total_acc / len(self.train_loader.dataset)
        self.train_losses.append(avg_loss)
        self.train_accs.append(avg_acc)
        return avg_loss, avg_acc

    @torch.no_grad()
    def val_epoch(self) -> Tuple[float, float]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        pbar = tqdm(self.val_loader, desc="Validating")
        for batch in pbar:
            features = batch["features"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)
            adj = batch["adj"].to(self.config.device)

            outputs = self.model(features, adj)
            loss = self.criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)
            acc = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())
            total_loss += loss.item() * features.shape[0]
            total_acc += acc * features.shape[0]

            pbar.set_postfix({"loss": loss.item(), "acc": acc})

        avg_loss = total_loss / len(self.val_loader.dataset)
        avg_acc = total_acc / len(self.val_loader.dataset)
        self.val_losses.append(avg_loss)
        self.val_accs.append(avg_acc)
        return avg_loss, avg_acc

    @torch.no_grad()
    def test(self) -> Dict[str, float]:
        """测试模型"""
        self.model.load_state_dict(torch.load(os.path.join(self.config.save_path, "best_model.pth")))
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        for batch in self.test_loader:
            features = batch["features"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)
            adj = batch["adj"].to(self.config.device)

            outputs = self.model(features, adj)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        # 计算多分类指标
        acc = accuracy_score(all_labels, all_preds)
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_micro = f1_score(all_labels, all_preds, average='micro')
        try:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')
        except:
            auc = 0.0  # 二分类时使用

        metrics = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_micro": f1_micro,
            "auc": auc
        }
        return metrics

    def run(self):
        """运行完整训练流程"""
        best_val_acc = 0.0
        for epoch in range(self.config.epochs):
            print(f"\nEpoch {epoch+1}/{self.config.epochs}")
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.val_epoch()

            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # 学习率调度
            self.scheduler.step(val_acc)

            # 早停
            self.early_stopping(val_acc, self.model)
            if self.early_stopping.early_stop:
                print("Early stopping triggered!")
                break

            # 更新最佳验证精度
            if val_acc > best_val_acc:
                best_val_acc = val_acc

        # 测试
        test_metrics = self.test()
        print("\n===== Test Results =====")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")

        # 可视化训练过程
        self.plot_training_curves()

    def plot_training_curves(self):
        """绘制训练/验证损失和精度曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # 损失曲线
        ax1.plot(self.train_losses, label="Train Loss")
        ax1.plot(self.val_losses, label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training/Validation Loss")
        ax1.legend()
        ax1.grid(True)

        # 精度曲线
        ax2.plot(self.train_accs, label="Train Acc")
        ax2.plot(self.val_accs, label="Val Acc")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Training/Validation Accuracy")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.config.fig_path, "training_curves.png"))
        plt.show()

class EarlyStopping:
    """早停类（复杂早停逻辑）"""
    def __init__(self, patience: int, save_path: str, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_acc: float, model: nn.Module):
        if self.best_score is None:
            self.best_score = val_acc
            self.save_checkpoint(model)
        elif val_acc < self.best_score + self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_acc
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model: nn.Module):
        """保存最佳模型"""
        torch.save(model.state_dict(), os.path.join(self.save_path, "best_model.pth"))
        print(f"Best model saved (val acc: {self.best_score:.4f})")

# ====================== 5. 主函数（整合所有流程） ======================
def main():
    # 初始化配置
    config = Config()

    # 加载数据集
    dataset = SCEGNNDataset(config)
    # 划分训练/验证/测试集（7:1:2）
    train_size = int(0.7 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    # 构建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    # 初始化模型
    model = SCEGNN(config)
    print(f"Model Structure:\n{model}")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 初始化训练器并运行
    trainer = Trainer(config, model, train_loader, val_loader, test_loader)
    trainer.run()

if __name__ == "__main__":
    main()
