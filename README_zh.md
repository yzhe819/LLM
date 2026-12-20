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

## 快速开始

### 方式一：用自带示例文本训练迷你模型

```bash
# 编译、转换示例文本并开始训练（随时按 Ctrl+C 安全暂停并自动保存进度）
make
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte
./llm train --init-scratch --train-data data/sample_byte/train.bin --steps 0
```

下次想继续训练，或者直接让模型续写文本：

```bash
# 从上次保存的进度无缝续训
./llm train --resume checkpoints/latest.ckpt --train-data data/sample_byte/train.bin --steps 200

# 生成文本
./llm generate --model checkpoints/latest.ckpt --tokenizer data/sample_byte/tokenizer.bin --prompt "Once upon a time"
```

### 方式二：直接运行预训练 GPT-2

```bash
# 编译、拉取 OpenAI GPT-2（仅用系统自带 Python）并生成文本
make
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

> **提示**：macOS 自动启用 Accelerate 加速，Linux 可用 `make USE_OPENBLAS=1`。本地已有模型目录或 `.safetensors` 文件时，运行 `python3 tools/import_local_model.py --input <路径>` 即可导入。默认参数见 [`configs/default.conf`](./configs/default.conf)，更多选项（`--shuffle`、`--grad-accum`、`--log-file`、多分片通配符等）见 `./llm --help`。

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
