import random
import warnings
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


warnings.simplefilter("ignore")
sns.set()


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_keep_prob):
        super().__init__()
        dropout = 0.0 if num_layers == 1 else (1.0 - dropout_keep_prob)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        output, hidden = self.lstm(x, hidden)  # output: [B, T, H]
        # 与原 notebook 一致：每个时间步都做一次映射，得到 [T, 1] 序列预测
        logits = self.fc(output.squeeze(0))  # [T, output_size], batch 固定为 1
        return logits, hidden

    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0


def calculate_accuracy(real, predict):
    real = np.array(real) + 1
    predict = np.array(predict) + 1
    percentage = 1 - np.sqrt(np.mean(np.square((real - predict) / real)))
    return percentage * 100


def anchor(signal, weight):
    buffer = []
    last = signal[0]
    for i in signal:
        smoothed_val = last * weight + (1 - weight) * i
        buffer.append(smoothed_val)
        last = smoothed_val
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
    # 该函数复刻原 TF 版本流程：
    # 1) 按 timestamp 分块训练并跨块传递 hidden
    # 2) 先回填训练区间预测，再自回归递推 future_day
    model = LSTMModel(
        input_size=df_log.shape[1],
        hidden_size=size_layer,
        num_layers=num_layers,
        output_size=df_log.shape[1],
        dropout_keep_prob=dropout_rate,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    model.train()
    pbar = tqdm(range(epoch), desc="train loop")
    for _ in pbar:
        # 每个 epoch 从零状态开始，epoch 内部跨窗口沿用 hidden（与原逻辑一致）
        hidden = model.init_hidden(batch_size=1, device=device)
        total_loss, total_acc = [], []

        for k in range(0, df_train.shape[0] - 1, timestamp):
            index = min(k + timestamp, df_train.shape[0] - 1)
            batch_x = np.expand_dims(df_train.iloc[k:index, :].values.astype(np.float32), axis=0)
            batch_y = df_train.iloc[k + 1 : index + 1, :].values.astype(np.float32)

            x_tensor = torch.from_numpy(batch_x).to(device)
            y_tensor = torch.from_numpy(batch_y).to(device)

            # 截断历史计算图，避免跨窗口反向传播导致图无限增长
            hidden = (hidden[0].detach(), hidden[1].detach())

            optimizer.zero_grad()
            logits, hidden = model(x_tensor, hidden)
            loss = criterion(logits, y_tensor)
            loss.backward()
            optimizer.step()

            logits_np = logits.detach().cpu().numpy()
            total_loss.append(loss.item())
            total_acc.append(calculate_accuracy(batch_y[:, 0], logits_np[:, 0]))

        pbar.set_postfix(cost=np.mean(total_loss), acc=np.mean(total_acc))

    model.eval()
    date_ori = pd.to_datetime(df.iloc[:, 0]).tolist()
    future_day = test_size

    # 与原 notebook 相同：前半段填训练区间预测，后半段填未来预测
    output_predict = np.zeros((df_train.shape[0] + future_day, df_train.shape[1]), dtype=np.float32)
    output_predict[0] = df_train.iloc[0].values.astype(np.float32)
    upper_b = (df_train.shape[0] // timestamp) * timestamp
    hidden = model.init_hidden(batch_size=1, device=device)

    with torch.no_grad():
        for k in range(0, upper_b, timestamp):
            x_chunk = np.expand_dims(df_train.iloc[k : k + timestamp, :].values.astype(np.float32), axis=0)
            x_tensor = torch.from_numpy(x_chunk).to(device)
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()
            output_predict[k + 1 : k + timestamp + 1] = out_logits

        if upper_b != df_train.shape[0]:
            # 处理不能整除 timestamp 的尾部窗口
            x_tail = np.expand_dims(df_train.iloc[upper_b:, :].values.astype(np.float32), axis=0)
            x_tensor = torch.from_numpy(x_tail).to(device)
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()
            output_predict[upper_b + 1 : df_train.shape[0] + 1] = out_logits
            future_day -= 1
            date_ori.append(date_ori[-1] + timedelta(days=1))

        for i in range(future_day):
            # 自回归：滑动取最近 timestamp 个点，预测下一个点
            o = output_predict[-future_day - timestamp + i : -future_day + i]
            x_tensor = torch.from_numpy(np.expand_dims(o.astype(np.float32), axis=0)).to(device)
            logits, hidden = model(x_tensor, hidden)
            out_logits = logits.detach().cpu().numpy()
            output_predict[-future_day + i] = out_logits[-1]
            date_ori.append(date_ori[-1] + timedelta(days=1))

    output_predict = minmax.inverse_transform(output_predict)
    # 与原版一致：用指数平滑让曲线更稳定
    deep_future = anchor(output_predict[:, 0], 0.3)
    return deep_future[-test_size:]


def main():
    set_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv("../dataset/GOOG-year.csv")
    # 保持与原 notebook 一致：仅用 Close 列建模
    minmax = MinMaxScaler().fit(df.iloc[:, 4:5].astype("float32"))  # Close index
    df_log = minmax.transform(df.iloc[:, 4:5].astype("float32"))
    df_log = pd.DataFrame(df_log)

    test_size = 30
    simulation_size = 10
    df_train = df_log.iloc[:-test_size]

    num_layers = 1
    size_layer = 128
    timestamp = 5
    epoch = 300
    dropout_rate = 0.8
    learning_rate = 0.01

    results = []
    for i in range(simulation_size):
        print(f"simulation {i + 1}")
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
        results.append(result)

    accuracies = [calculate_accuracy(df["Close"].iloc[-test_size:].values, r) for r in results]

    plt.figure(figsize=(15, 5))
    for no, r in enumerate(results):
        plt.plot(r, label=f"forecast {no + 1}")
    plt.plot(df["Close"].iloc[-test_size:].values, label="true trend", c="black")
    plt.legend()
    plt.title(f"average accuracy: {np.mean(accuracies):.4f}")
    plt.show()


if __name__ == "__main__":
    main()
