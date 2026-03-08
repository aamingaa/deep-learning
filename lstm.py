# 基础工具库：随机数、警告处理、时间增量
import random
import warnings
from datetime import timedelta

# 可视化库
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
# 深度学习框架
import torch
import torch.nn as nn
# 数据预处理：归一化
from sklearn.preprocessing import MinMaxScaler
# 进度条显示
from tqdm import tqdm


# 忽略无关警告（如数据类型、绘图警告等）
warnings.simplefilter("ignore")
# 设置seaborn绘图风格，让图表更美观
sns.set()


def set_seed(seed: int = 1234) -> None:
    """
    固定所有随机种子，保证实验可复现
    Args:
        seed: 随机种子值
    Output: None
    """
    random.seed(seed)               # Python原生随机种子
    np.random.seed(seed)            # Numpy随机种子
    torch.manual_seed(seed)         # PyTorch CPU随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # PyTorch GPU随机种子（多卡）


class LSTMModel(nn.Module):
    """
    自定义LSTM时间序列预测模型
    适用于单步/多步时间序列预测，此处用于股票收盘价预测
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_keep_prob):
        """
        模型初始化
        Args:
            input_size: 输入特征维度（如仅预测收盘价则为1）
            hidden_size: LSTM隐藏层维度
            num_layers: LSTM层数
            output_size: 输出特征维度（与输入一致，预测收盘价则为1）
            dropout_keep_prob: Dropout保留概率（防止过拟合）
        """
        super().__init__()
        # 单层LSTM不使用Dropout，多层才用（Dropout=1-保留概率）
        dropout = 0.0 if num_layers == 1 else (1.0 - dropout_keep_prob)
        self.hidden_size = hidden_size  # 保存隐藏层维度
        self.num_layers = num_layers    # 保存LSTM层数

        # 定义LSTM层：batch_first=True → 输入shape为[B, T, F]
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # 批次维度在前
            dropout=dropout,   # 仅多层时生效
        )
        # 全连接层：将LSTM隐藏层输出映射到预测维度
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        """
        模型前向传播
        Args:
            x: LSTM输入张量，shape=[B=1, T=timestamp, F=input_size]
            hidden: LSTM隐藏状态，tuple(h0, c0)，每个shape=[num_layers, B=1, hidden_size]
        Returns:
            logits: 预测值，shape=[T=timestamp, output_size=1]
            hidden: 更新后的隐藏状态，shape同输入hidden
        """
        # LSTM前向传播：output shape=[B=1, T=timestamp, H=hidden_size]
        output, hidden = self.lstm(x, hidden)
        # 挤压batch维度（B=1）→ [T, H]，再经全连接层映射为[T, output_size]
        logits = self.fc(output.squeeze(0))  # squeeze(0)去掉batch维度，shape=[T, 1]
        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        初始化LSTM的隐藏状态和细胞状态（初始值全0）
        Args:
            batch_size: 批次大小（此处固定为1）
            device: 计算设备（cpu/cuda）
        Returns:
            h0: 初始隐藏状态，shape=[num_layers, batch_size, hidden_size]
            c0: 初始细胞状态，shape=[num_layers, batch_size, hidden_size]
        """
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0


def calculate_accuracy(real, predict):
    """
    计算回归任务的准确率（非分类准确率），本质是相对误差的反向指标
    Args:
        real: 真实值数组，shape=[n_samples]
        predict: 预测值数组，shape=[n_samples]
    Returns:
        percentage: 准确率（%），值越高预测越准
    """
    # 加1避免分母为0（防止股价为0时除以0报错）
    real = np.array(real) + 1
    predict = np.array(predict) + 1
    # 计算：1 - 相对误差的均方根 → 转换为百分比
    percentage = 1 - np.sqrt(np.mean(np.square((real - predict) / real)))
    return percentage * 100


def anchor(signal, weight):
    """
    指数平滑函数：平滑预测曲线，减少震荡
    Args:
        signal: 原始预测序列，shape=[n_samples]
        weight: 平滑权重（0<weight<1，越大越平滑）
    Returns:
        buffer: 平滑后的序列，shape=[n_samples]
    """
    buffer = []
    last = signal[0]  # 初始值为第一个点
    for i in signal:
        # 指数平滑公式：当前平滑值 = 上一个平滑值*权重 + 当前值*(1-权重)
        smoothed_val = last * weight + (1 - weight) * i
        buffer.append(smoothed_val)
        last = smoothed_val  # 更新上一个平滑值
    return buffer


def forecast(
    df,
    df_log,
    df_train,
    test_size,
    num_layers,
    size_layer,
    timestamp,
    epoch,
    dropout_rate,
    learning_rate,
    minmax,
    device,
):
    """
    核心训练+预测函数：训练LSTM模型，并用自回归方式预测未来
    Args:
        df: 原始数据框（含日期、收盘价等），shape=[total_samples, n_features]
        df_log: 归一化后的数据集，shape=[total_samples, 1]
        df_train: 训练集（归一化），shape=[train_samples, 1]
        test_size: 预测未来天数（30）
        num_layers: LSTM层数
        size_layer: LSTM隐藏层维度
        timestamp: 时间步长（5，每5天为一个训练块）
        epoch: 训练轮数（300）
        dropout_rate: Dropout保留概率
        learning_rate: 学习率
        minmax: 归一化器（用于反归一化）
        device: 计算设备（cpu/cuda）
    Returns:
        deep_future[-test_size:]: 未来test_size天的预测值（反归一化+平滑），shape=[30]
    """
    # 初始化LSTM模型并移到指定设备
    model = LSTMModel(
        input_size=df_log.shape[1],  # 输入维度=1（仅收盘价）
        hidden_size=size_layer,     # 隐藏层维度=128
        num_layers=num_layers,      # 层数=1
        output_size=df_log.shape[1],# 输出维度=1
        dropout_keep_prob=dropout_rate,
    ).to(device)

    # 优化器：Adam（自适应学习率）
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # 损失函数：均方误差（MSE），适用于回归任务
    criterion = nn.MSELoss()

    # 模型切换为训练模式（启用Dropout、BatchNorm等）
    model.train()
    # 进度条：显示训练轮数进度
    pbar = tqdm(range(epoch), desc="train loop")
    for _ in pbar:
        # 每个epoch初始化隐藏状态（batch_size=1）
        hidden = model.init_hidden(batch_size=1, device=device)
        total_loss, total_acc = [], []  # 记录每轮的损失和准确率

        # 按timestamp分块遍历训练集（步长=timestamp）
        for k in range(0, df_train.shape[0] - 1, timestamp):
            # 取当前块的结束索引（防止越界）
            index = min(k + timestamp, df_train.shape[0] - 1)
            
            # 构建训练批次：X为k到index的序列，Y为k+1到index+1的序列（预测下一个时间步）
            # batch_x shape: [1, timestamp, 1]（扩展batch维度，batch_first=True）
            batch_x = np.expand_dims(df_train.iloc[k:index, :].values.astype(np.float32), axis=0)
            # batch_y shape: [timestamp, 1]（无batch维度，与模型输出对齐）
            batch_y = df_train.iloc[k + 1 : index + 1, :].values.astype(np.float32)

            # 转换为PyTorch张量并移到指定设备
            x_tensor = torch.from_numpy(batch_x).to(device)
            y_tensor = torch.from_numpy(batch_y).to(device)

            # 截断隐藏状态的计算图：避免跨块反向传播导致计算图无限增长（内存泄漏）
            hidden = (hidden[0].detach(), hidden[1].detach())

            # 反向传播三步：清零梯度 → 前向传播 → 计算损失
            optimizer.zero_grad()
            logits, hidden = model(x_tensor, hidden)  # logits shape=[timestamp, 1]
            loss = criterion(logits, y_tensor)        # 计算MSE损失

            # 梯度下降：反向传播 → 更新参数
            loss.backward()
            optimizer.step()

            # 记录损失和准确率（仅取第一列，即收盘价）
            logits_np = logits.detach().cpu().numpy()  # 张量转numpy，脱离计算图
            total_loss.append(loss.item())             # 损失值
            total_acc.append(calculate_accuracy(batch_y[:, 0], logits_np[:, 0]))  # 准确率

        # 更新进度条：显示当前epoch的平均损失和准确率
        pbar.set_postfix(cost=np.mean(total_loss), acc=np.mean(total_acc))

    # 模型切换为评估模式（关闭Dropout、BatchNorm等）
    model.eval()
    # 提取原始数据的日期列，转换为datetime格式，shape=[total_samples]
    date_ori = pd.to_datetime(df.iloc[:, 0]).tolist()
    future_day = test_size  # 预测未来30天

    # 初始化预测结果数组：训练集长度+未来天数，shape=[train_samples+30, 1]
    output_predict = np.zeros((df_train.shape[0] + future_day, df_train.shape[1]), dtype=np.float32)
    output_predict[0] = df_train.iloc[0].values.astype(np.float32)  # 第一个值用训练集初始值
    # 计算训练集按timestamp分块的上边界（整除）
    upper_b = (df_train.shape[0] // timestamp) * timestamp
    # 重新初始化隐藏状态（预测阶段）
    hidden = model.init_hidden(batch_size=1, device=device)

    # 关闭梯度计算（预测阶段无需反向传播，节省内存）
    with torch.no_grad():
        # 第一步：回填训练集的预测值（验证模型对训练数据的拟合效果）
        for k in range(0, upper_b, timestamp):
            # 取当前块的训练数据，shape=[1, timestamp, 1]
            x_chunk = np.expand_dims(df_train.iloc[k : k + timestamp, :].values.astype(np.float32), axis=0)
            x_tensor = torch.from_numpy(x_chunk).to(device)
            # 前向传播预测
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()  # shape=[timestamp, 1]
            # 填充预测结果到对应位置
            output_predict[k + 1 : k + timestamp + 1] = out_logits

        # 处理训练集尾部（不能被timestamp整除的部分）
        if upper_b != df_train.shape[0]:
            # 取尾部数据，shape=[1, remaining_samples, 1]
            x_tail = np.expand_dims(df_train.iloc[upper_b:, :].values.astype(np.float32), axis=0)
            x_tensor = torch.from_numpy(x_tail).to(device)
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()  # shape=[remaining_samples, 1]
            # 填充尾部预测结果
            output_predict[upper_b + 1 : df_train.shape[0] + 1] = out_logits
            future_day -= 1  # 未来预测天数减1（尾部已预测1天）
            date_ori.append(date_ori[-1] + timedelta(days=1))  # 追加日期

        # 第二步：自回归预测未来天数（核心）
        for i in range(future_day):
            # 滑动取最近timestamp个预测值，作为下一个值的输入，shape=[timestamp, 1]
            o = output_predict[-future_day - timestamp + i : -future_day + i]
            # 扩展batch维度，shape=[1, timestamp, 1]
            x_tensor = torch.from_numpy(np.expand_dims(o.astype(np.float32), axis=0)).to(device)
            # 前向传播预测下一个值
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()  # shape=[timestamp, 1]
            # 取最后一个预测值作为未来第i天的结果
            output_predict[-future_day + i] = out_logits[-1]
            # 追加未来日期
            date_ori.append(date_ori[-1] + timedelta(days=1))

    # 反归一化：将预测值从[0,1]还原为真实股价范围，shape=[train_samples+30, 1]
    output_predict = minmax.inverse_transform(output_predict)
    # 指数平滑：让预测曲线更稳定，仅取收盘价列，shape=[train_samples+30]
    deep_future = anchor(output_predict[:, 0], 0.3)
    # 返回最后test_size个值（未来30天的预测结果）
    return deep_future[-test_size:]


def main():
    """
    主函数：数据加载→预处理→训练预测→可视化
    Input: 本地GOOG-year.csv文件（谷歌年度股票数据）
    Output: 预测结果可视化图表，打印模拟次数
    """
    # 固定随机种子，保证可复现
    set_seed(1234)
    # 自动选择计算设备（优先GPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 读取股票数据：GOOG-year.csv（需确保文件在当前目录）
    # df shape: [total_samples, n_features]（列：日期、开盘价、最高价、最低价、收盘价、成交量等）
    df = pd.read_csv("GOOG-year.csv")
    # 数据预处理：仅使用收盘价列（第4列，索引从0开始），归一化到[0,1]
    # minmax: 拟合收盘价列的分布
    minmax = MinMaxScaler().fit(df.iloc[:, 4:5].astype("float32"))
    # df_log: 归一化后的收盘价数据，shape=[total_samples, 1]
    df_log = minmax.transform(df.iloc[:, 4:5].astype("float32"))
    df_log = pd.DataFrame(df_log)  # 转换为DataFrame方便索引

    # 超参数设置
    test_size = 30          # 预测未来30天
    simulation_size = 10    # 模拟预测10次（评估稳定性）
    df_train = df_log.iloc[:-test_size]  # 训练集：去掉最后30天，shape=[train_samples, 1]

    # 模型超参数
    num_layers = 1          # LSTM层数
    size_layer = 128        # LSTM隐藏层维度
    timestamp = 5           # 时间步长（每5天为一个训练块）
    epoch = 300             # 训练轮数
    dropout_rate = 0.8      # Dropout保留概率
    learning_rate = 0.01    # 学习率

    # 存储10次模拟的预测结果
    results = []
    for i in range(simulation_size):
        print(f"simulation {i + 1}")
        # 调用训练+预测函数
        result = forecast(
            df=df,
            df_log=df_log,
            df_train=df_train,
            test_size=test_size,
            num_layers=num_layers,
            size_layer=size_layer,
            timestamp=timestamp,
            epoch=epoch,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            minmax=minmax,
            device=device,
        )
        results.append(result)  # result shape=[30]

    # 计算每次模拟的准确率（对比真实收盘价和预测值）
    accuracies = [calculate_accuracy(df["Close"].iloc[-test_size:].values, r) for r in results]

    # 可视化预测结果
    plt.figure(figsize=(15, 5))  # 设置图表大小
    # 绘制10次模拟的预测曲线
    for no, r in enumerate(results):
        plt.plot(r, label=f"forecast {no + 1}")
    # 绘制真实收盘价曲线（黑色）
    plt.plot(df["Close"].iloc[-test_size:].values, label="true trend", c="black")
    plt.legend()  # 显示图例
    plt.title(f"average accuracy: {np.mean(accuracies):.4f}")  # 标题：平均准确率
    plt.show()  # 显示图表


# 主函数入口
if __name__ == "__main__":
    main()