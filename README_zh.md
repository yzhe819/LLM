# llm — 清晰易读的 C 语言 GPT-2 项目

[English](./README.md) · [中文](./README_zh.md)

无需安装任何庞杂的 AI 框架，直接在自己的电脑上训练并运行一个 GPT-2 语言模型。

本项目受 [karpathy/llm.c](https://github.com/karpathy/llm.c) 启发，把完整的大语言模型拆成一组短小、单一职责的 C 语言文件——无论是直接上手体验，还是想一层层看懂大模型底层原理，都能轻松切入。

---

## 你可以用它做什么

- **用任意文本训练迷你模型** — 一本书、笔记，或者仓库自带的示例文本都可以
- **随时暂停，下次接着训** — 训练时随时按 `Ctrl+C`，程序会自动安全保存进度，下次一键续训
- **直接运行预训练 GPT-2** — 无需安装 PyTorch，就能从 HuggingFace 拉取 GPT-2 或导入你自己的模型文件生成文本
- **像读地图一样读代码** — 模型的每个环节都放在独立目录和文件中，结构一目了然

---

## 两分钟上手体验

### 1. 编译

```bash
make                # macOS 自动启用 Accelerate 加速；Linux 可使用 `make USE_OPENBLAS=1`
```

### 2. 用自带示例文本开始训练

```bash
# 将示例文本转换为训练数据
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte

# 开始训练（随时按 Ctrl+C 安全暂停保存；支持多分片通配符、--shuffle 洗牌、--grad-accum 梯度累积与 --log-file CSV 日志）
./llm train --config configs/default.conf --init-scratch \
    --train-data data/sample_byte/train.bin \
    --tokenizer data/sample_byte/tokenizer.bin \
    --shuffle --grad-accum 2 --log-file checkpoints/train.csv \
    --steps 0 --checkpoint checkpoints/sample.ckpt
```

想继续训练？直接从上次停下的地方恢复：

```bash
./llm train --resume checkpoints/sample.ckpt \
    --train-data data/sample_byte/train.bin \
    --steps 200 --checkpoint checkpoints/sample.ckpt
```

### 3. 让模型生成文本

```bash
./llm generate --model checkpoints/sample.ckpt \
    --tokenizer data/sample_byte/tokenizer.bin \
    --prompt "Once upon a time"
```

### 或者直接体验预训练 GPT-2

```bash
# 自动下载并转换 OpenAI GPT-2（仅依赖系统自带 Python）
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2

# 让 GPT-2 续写文本
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

> 如果你本地已有模型文件夹或 `.safetensors` 文件，可运行 `python3 tools/import_local_model.py --input <路径> --out-dir models/my_model` 导入。

---

## 代码导航

如果你想了解大语言模型内部是怎么工作的，每个目录都只负责一件事：

```text
llm/
│
├── src/nn/          组成神经网络的 7 个基础计算层（注意力、嵌入、归一化等）
├── src/model/       如何把各层拼装成 GPT-2，以及加速生成的缓存
├── src/train/       模型如何更新参数、记录 CSV 训练指标以及安全保存/恢复进度
├── src/infer/       生成文本时如何挑选下一个词
├── src/data/        读取训练数据，以及文字与数字（Token）的互转
├── src/cli/         命令行入口（`train`、`generate`、`inspect`）
│
├── include/         各模块的头文件接口总览
├── configs/         可直接修改的训练与生成配置（default.conf）
├── tools/           数据预处理与在线/本地模型导入脚本
└── tests/           完整测试套件，运行 `make test` 即可一键验证
```

---

## 参考与协议

- 灵感来源：[karpathy/llm.c](https://github.com/karpathy/llm.c)
- 模型架构：[OpenAI GPT-2](https://github.com/openai/gpt-2)
- 开源协议：[MIT](./LICENSE)
