class CharTokenizer:
    def __init__(self, text: str):
        # 提取文本中所有不重复的字符并排序，保证每次运行编号顺序固定
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)

        # 建立 字符 <-> 整数 ID 的双向映射表
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        """字符串 -> 整数 ID 列表"""
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        """整数 ID 列表 -> 字符串"""
        return "".join([self.itos[i] for i in ids])


if __name__ == "__main__":
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    print(f"数据集总字符数: {len(text)}")
    print(f"词表大小 (vocab_size): {tokenizer.vocab_size}")

    sample = "To be, or not to be!"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print(f"原文: {sample}")
    print(f"编码: {encoded}")
    print(f"解码: {decoded}")
    assert decoded == sample, "编解码结果不一致！"
    print("✅ Tokenizer 自测通过")