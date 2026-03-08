import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pywt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import random
import os

# https://mp.weixin.qq.com/s/7qD9V088DgeiDz3pQqfPcA


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(2025)

# 1) 流量数据
def generate_synthetic_traffic(N=4000, daily_period=24, weekly_period=24*7, spike_prob=0.01, seed=2025):
    """
    生成具备日/周季节、趋势、噪声、偶发尖峰的虚拟流量数据。
    N: 总长度
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N)

    # 基础趋势（缓慢上升）
    trend = 0.001 * t

    # 日周期: 振幅随时间略变
    daily = 10 * np.sin(2*np.pi * t / daily_period) + 0.5*np.sin(2*np.pi * t / (daily_period/2))

    # 周周期
    weekly = 5 * np.sin(2*np.pi * t / weekly_period)

    # 噪声
    noise = rng.normal(0, 1.5, size=N)

    # 偶发尖峰（正向或负向）
    spikes = np.zeros(N)
    spike_positions = rng.random(N) < spike_prob
    spikes[spike_positions] = rng.normal(0, 18, size=spike_positions.sum())

    # 基础水平
    base = 50

    x = base + trend + daily + weekly + noise + spikes
    x = np.maximum(0, x)  # 流量不为负
    return x

series = generate_synthetic_traffic(N=4000)

# 2) 时间切分（避免泄露）
# train: 0%~70%, val: 70%~85%, test: 85%~100%
N = len(series)
train_end = int(N * 0.70)
val_end = int(N * 0.85)

# 3) 小波+滑窗数据制作
def build_windows_with_swt(
    x,
    window_size=128,
    horizon=24,
    level=3,
    wavelet='db2',
    start_idx=0,
    end_idx=None
):
    """
    在[start_idx, end_idx)区间内做滑动窗口。
    对每个窗口做SWT分解，拼成多通道特征：
    [原始, a_level, d1, d2, ..., d_level] -> shape: [L, 2+level]
    返回：
      X: [num_samples, L, C]
      Y: [num_samples, H]
      indices: 每个样本起始位置（便于可视化）
    """
    if end_idx is None:
        end_idx = len(x)

    # 确保窗口与horizon都落在区间内
    max_start = end_idx - window_size - horizon
    if max_start <= start_idx:
        return np.empty((0, window_size, 2+level)), np.empty((0, horizon)), []

    X_list, Y_list, idx_list = [], [], []

    for s in range(start_idx, max_start+1):
        w = x[s: s+window_size]
        y = x[s+window_size: s+window_size+horizon]

        # 注意：SWT长度要求满足 2**level 的倍数
        # 此处window_size=128，level=3，128 % 8 == 0，合法
        coeffs = pywt.swt(w, wavelet, level=level, start_level=0, trim_approx=False)
        # coeffs: list of tuples [(cA1, cD1), (cA2, cD2), (cA3, cD3)]
        # 取最高层近似 a_level，以及各层 d_j
        cA_L = coeffs[-1][0]
        d_channels = [c[1] for c in coeffs]  # [d1, d2, d3]

        # 拼通道: 原始 + cA_L + 所有d_j
        feats = [w, cA_L] + d_channels
        X = np.stack(feats, axis=-1)  # [L, C]
        X_list.append(X)
        Y_list.append(y)
        idx_list.append(s)

    X_arr = np.stack(X_list, axis=0)
    Y_arr = np.stack(Y_list, axis=0)
    return X_arr, Y_arr, idx_list

window_size = 128
horizon = 24
level = 3

# Train windows
X_train_raw, Y_train_raw, idx_train = build_windows_with_swt(
    series, window_size=window_size, horizon=horizon, level=level, wavelet='db2',
    start_idx=0, end_idx=train_end
)

# Val windows
X_val_raw, Y_val_raw, idx_val = build_windows_with_swt(
    series, window_size=window_size, horizon=horizon, level=level, wavelet='db2',
    start_idx=train_end, end_idx=val_end
)

# Test windows
X_test_raw, Y_test_raw, idx_test = build_windows_with_swt(
    series, window_size=window_size, horizon=horizon, level=level, wavelet='db2',
    start_idx=val_end, end_idx=N
)

print("Raw shapes:", X_train_raw.shape, Y_train_raw.shape, X_val_raw.shape, Y_val_raw.shape, X_test_raw.shape, Y_test_raw.shape)

# 4) 标准化（只用训练集拟合，避免泄露）
# 我们为输入特征X与目标Y分别建Scaler
X_scaler = StandardScaler()
Y_scaler = StandardScaler()

# X: 合并所有时间步为二维再拟合
C = X_train_raw.shape[-1]
X_train_2d = X_train_raw.reshape(-1, C)
X_scaler.fit(X_train_2d)

# Y: 目标是H维，统一标准化
Y_train_2d = Y_train_raw.reshape(-1, 1)  # 对标量序列整体标准化
Y_scaler.fit(Y_train_2d)

def transform_XY(X_raw, Y_raw):
    X2d = X_raw.reshape(-1, C)
    X_scaled = X_scaler.transform(X2d).reshape(X_raw.shape)
    Y2d = Y_raw.reshape(-1, 1)
    Y_scaled = Y_scaler.transform(Y2d).reshape(Y_raw.shape)
    return X_scaled.astype(np.float32), Y_scaled.astype(np.float32)

X_train, Y_train = transform_XY(X_train_raw, Y_train_raw)
X_val, Y_val = transform_XY(X_val_raw, Y_val_raw)
X_test, Y_test = transform_XY(X_test_raw, Y_test_raw)

# 5) PyTorch Dataset & DataLoader
class TimeSeriesDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X)  # [N, L, C]
        self.Y = torch.from_numpy(Y)  # [N, H]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.Y[i]

train_ds = TimeSeriesDataset(X_train, Y_train)
val_ds = TimeSeriesDataset(X_val, Y_val)
test_ds = TimeSeriesDataset(X_test, Y_test)

batch_size = 64
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

# 6) 模型：小波特征 + Transformer编码 + 注意力池化 + 预测头
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()*(-np.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer('pe', pe)  # [max_len, d_model]

    def forward(self, x):
        # x: [B, L, D]
        L = x.size(1)
        x = x + self.pe[:L, :].unsqueeze(0)
        return self.dropout(x)

class AttnPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W = nn.Linear(d_model, d_model)
        self.w = nn.Linear(d_model, 1, bias=False)

    def forward(self, H):
        # H: [B, L, D]
        u = torch.tanh(self.W(H))               # [B, L, D]
        e = self.w(u).squeeze(-1)              # [B, L]
        alpha = torch.softmax(e, dim=1)        # [B, L]
        context = torch.sum(H * alpha.unsqueeze(-1), dim=1)  # [B, D]
        return context, alpha  # 返回注意力权重以便可视化

class WaveletTransformer(nn.Module):
    def __init__(self, d_feat, d_model=64, nhead=4, num_layers=2, dim_ff=128, dropout=0.1, out_len=24):
        super().__init__()
        self.proj = nn.Linear(d_feat, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_ff, dropout=dropout,
                                                   batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        self.pool = AttnPooling(d_model)
        self.head = nn.Linear(d_model, out_len)

    def forward(self, x):
        # x: [B, L, C]
        z = self.proj(x)             # [B, L, D]
        z = self.pos(z)              # [B, L, D]
        h = self.encoder(z)          # [B, L, D]
        c, alpha = self.pool(h)      # [B, D], [B, L]
        y_hat = self.head(c)         # [B, out_len]
        return y_hat, alpha

d_feat = X_train.shape[-1]
model = WaveletTransformer(d_feat=d_feat, d_model=64, nhead=4, num_layers=2, dim_ff=128, dropout=0.1, out_len=horizon)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

# 7) 训练配置
epochs = 20
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion = nn.MSELoss()

best_val_loss = np.inf
patience = 5
pat_cnt = 0
train_losses, val_losses = [], []

# 8) 训练循环（早停）
for epoch in range(1, epochs+1):
    model.train()
    train_loss = 0.0
    for Xb, Yb in train_loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        optimizer.zero_grad()
        pred, _ = model(Xb)
        loss = criterion(pred, Yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item() * Xb.size(0)
    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for Xb, Yb in val_loader:
            Xb, Yb = Xb.to(device), Yb.to(device)
            pred, _ = model(Xb)
            loss = criterion(pred, Yb)
            val_loss += loss.item() * Xb.size(0)
    val_loss /= len(val_loader.dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch:02d} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")

    # 早停
    if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss
        pat_cnt = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        pat_cnt += 1
        if pat_cnt >= patience:
            print("Early stopping.")
            break

# 恢复最佳状态
model.load_state_dict(best_state)
model = model.to(device)

# 9) 在测试集上评估
def inverse_transform_y(y_scaled):
    # y_scaled: [N, H]
    y2d = y_scaled.reshape(-1, 1)
    y = Y_scaler.inverse_transform(y2d).reshape(y_scaled.shape)
    return y

def evaluate_on_loader(loader):
    model.eval()
    preds, trues = [], []
    attn_weights = []
    with torch.no_grad():
        for Xb, Yb in loader:
            Xb = Xb.to(device)
            pred, alpha = model(Xb)
            preds.append(pred.cpu().numpy())
            trues.append(Yb.numpy())
            attn_weights.append(alpha.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    attn_weights = np.concatenate(attn_weights, axis=0)
    # 反标准化
    preds_inv = inverse_transform_y(preds)
    trues_inv = inverse_transform_y(trues)
    return preds, trues, preds_inv, trues_inv, attn_weights

preds_test, trues_test, preds_test_inv, trues_test_inv, attn_test = evaluate_on_loader(test_loader)

# 评估指标
def metrics(y_true, y_pred):
    eps = 1e-6
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    mape = np.mean(np.abs((y_true - y_pred)/(y_true + eps))) * 100.0
    return mae, rmse, mape

mae, rmse, mape = metrics(trues_test_inv, preds_test_inv)
print(f"Test MAE={mae:.3f}, RMSE={rmse:.3f}, MAPE={mape:.2f}%")

# 10) 可视化
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 140

# 图1：全局时间序列 + 训练/验证/测试切分
plt.figure(figsize=(12, 3.5))
plt.plot(series, color="#8e44ad", lw=1.5, label="Raw series")
plt.axvspan(0, train_end, color="#2ecc71", alpha=0.15, label="Train")
plt.axvspan(train_end, val_end, color="#f1c40f", alpha=0.15, label="Val")
plt.axvspan(val_end, N, color="#e74c3c", alpha=0.15, label="Test")
plt.title("Synthetic traffic series and time-based splits")
plt.legend()
plt.tight_layout()
plt.show()

# 图2：一个训练样本窗口对应的小波分量可视化
sample_i = min(10, len(X_train_raw)-1)
window_raw = X_train_raw[sample_i]  # [L, C]
t_axis = np.arange(window_size)
plt.figure(figsize=(12, 6))
colors = ["#2980b9", "#e67e22", "#27ae60", "#e74c3c", "#9b59b6"]  # 原始+ a3 + d1 d2 d3
labels = ["Original", "Approx a_L", "Detail d1", "Detail d2", "Detail d3"]
for c in range(window_raw.shape[-1]):
    plt.plot(t_axis, window_raw[:, c], color=colors[c%len(colors)], lw=1.2, label=labels[c] if c < len(labels) else f"ch{c}")
plt.title("Wavelet decomposition (SWT) on one training window")
plt.xlabel("Time in window")
plt.legend(ncol=3)
plt.tight_layout()
plt.show()

# 图3：训练与验证损失曲线
plt.figure(figsize=(10, 3.2))
plt.plot(train_losses, color="#2ecc71", lw=2.0, label="Train Loss")
plt.plot(val_losses, color="#e74c3c", lw=2.0, label="Val Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.show()

# 图4：测试集中随机抽取一个样本，展示未来多步预测 vs 真实值
idx_rand = np.random.randint(0, len(X_test_raw))
hist = X_test_raw[idx_rand][:, 0]  # 原始历史
true_future = Y_test_raw[idx_rand]
# 得到对应的预测（需对该样本做标准化后过模型）
x_in = X_test[idx_rand:idx_rand+1]
model.eval()
with torch.no_grad():
    pred_scaled, attn_alpha = model(torch.from_numpy(x_in).to(device))
pred_future = inverse_transform_y(pred_scaled.cpu().numpy())[0]

plt.figure(figsize=(12, 4))
plt.plot(np.arange(window_size), hist, color="#34495e", lw=1.5, label="History")
plt.plot(np.arange(window_size-1, window_size+horizon), 
         np.r_[hist[-1:], true_future], color="#7f8c8d", ls="--", lw=1.0, label="True Future")
plt.plot(np.arange(window_size-1, window_size+horizon), 
         np.r_[hist[-1:], pred_future], color="#e74c3c", lw=2.0, label="Pred Future")
plt.title("One test sample: multi-step forecast vs ground truth")
plt.xlabel("Time")
plt.legend()
plt.tight_layout()
plt.show()

# 图5：按预测步（horizon）汇总误差柱状图
# 计算每个步长的MAE
per_h_mae = np.mean(np.abs(trues_test_inv - preds_test_inv), axis=0)  # [H]
plt.figure(figsize=(10, 3.2))
bar_colors = sns.color_palette("husl", n_colors=horizon)
plt.bar(np.arange(horizon), per_h_mae, color=bar_colors)
plt.title("Horizon-wise MAE on Test")
plt.xlabel("Forecast step")
plt.ylabel("MAE")
plt.tight_layout()
plt.show()

# 图6 残差分布（直方图），检视误差是否对称、是否有重尾
residuals = (trues_test_inv - preds_test_inv).reshape(-1)
plt.figure(figsize=(8, 3))
plt.hist(residuals, bins=50, color="#9b59b6", alpha=0.85)
plt.axvline(0, color='black', lw=1)
plt.title("Residual distribution (Test)")
plt.tight_layout()
plt.show()

# 图7 平均注意力权重（跨测试样本平均），看模型更关注历史窗口的哪些位置
avg_alpha = attn_test.mean(axis=0)  # [L]
plt.figure(figsize=(10, 3))
plt.plot(np.arange(window_size), avg_alpha, color="#f39c12", lw=1.8)
plt.title("Average attention weights over test samples")
plt.xlabel("Time in window")
plt.ylabel("Attention")
plt.tight_layout()
plt.show()