import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import CharTokenizer


class CharDataset(Dataset):
    def __init__(self, data: torch.Tensor, block_size: int):
        """
        data: 一维整数张量，形状 (N,)
        block_size: 上下文窗口长度 T（模型一次最多看多少个字符）
        """
        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:
        # 减掉 block_size，保证取 y = data[idx+1 : idx+block_size+1] 时不越界
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # x: 输入序列 -> 形状 (T,)
        x = self.data[idx : idx + self.block_size]
        # y: 目标序列，整体右移 1 位 -> 形状 (T,)
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def create_dataloaders(
    file_path: str = "data/input.txt",
    block_size: int = 8,
    batch_size: int = 4,
    train_ratio: float = 0.9,
):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    # 必须是 torch.long (int64)，因为后续 Embedding 查表和交叉熵损失都要求整型索引
    full_data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # 按 9:1 顺序切分，避免同一段台词同时落入训练集和验证集造成“背题泄密”
    split_idx = int(len(full_data) * train_ratio)
    train_data = full_data[:split_idx]
    val_data = full_data[split_idx:]

    train_dataset = CharDataset(train_data, block_size)
    val_dataset = CharDataset(val_data, block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return tokenizer, train_loader, val_loader


if __name__ == "__main__":
    tokenizer, train_loader, _ = create_dataloaders(block_size=8, batch_size=4)

    # 抽出一个 batch 检查维度
    x, y = next(iter(train_loader))
    print(f"x 形状: {x.shape}, dtype: {x.dtype}")  # 期望: torch.Size([4, 8]) -> (B, T)
    print(f"y 形状: {y.shape}, dtype: {y.dtype}")  # 期望: torch.Size([4, 8]) -> (B, T)

    print("\n--- 第 0 条样本里的 8 个并行训练任务 ---")
    sample_x = x[0].tolist()
    sample_y = y[0].tolist()
    for t in range(len(sample_x)):
        context = tokenizer.decode(sample_x[: t + 1])
        target = tokenizer.decode([sample_y[t]])
        print(f"输入 {context!r:14s} ---> 目标预测 {target!r}")