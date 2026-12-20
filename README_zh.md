<img src="./assets/cover.png" alt="llm cover" align="right" width="360" />

# llm — 清晰易读的 C 语言 GPT-2 项目

[English](./README.md) · [中文](./README_zh.md)

无需安装任何庞杂的 AI 框架，直接在自己的电脑上训练并运行一个 GPT-2 语言模型（纯 C11 实现）。

本项目受 [karpathy/llm.c](https://github.com/karpathy/llm.c) 启发，把完整的大语言模型拆成一组短小、
单一职责的 C 语言文件——无论是直接上手体验，还是想一层层看懂底层原理或二次开发，都能轻松切入。

---

## 你可以用它做什么

- **用任意文本训练迷你模型** — 一本书、笔记，或者仓库自带的示例文本都可以
- **随时暂停，下次接着训** — 训练时随时按 `Ctrl+C`，程序会自动安全保存进度，下次一键续训
- **直接运行预训练 GPT-2** — 无需安装 PyTorch，就能从 HuggingFace 拉取 GPT-2 或导入本地
  `.safetensors` / `.bin` 权重生成文本
- **像读地图一样读代码** — 每个计算层、缓存、优化器与工具都放在独立且精炼的文件中

<br clear="right" />

---

## 快速开始

### 方式一：用自带示例文本训练迷你模型

```bash
# 编译、转换示例文本并开始训练（随时按 Ctrl+C 安全暂停并自动保存进度）
make
python3 tools/prepare_dataset.py --input data/sample.txt --out-dir data/sample_byte
./llm train --init-scratch \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --steps 0
```

查看存档信息、无缝继续训练，或者直接让模型续写文本：

```bash
# 查看断点存档结构与训练进度
./llm inspect checkpoints/latest.ckpt

# 从上次保存的进度无缝续训
./llm train --resume checkpoints/latest.ckpt \
    --train-data data/sample_byte/train.bin \
    --val-data data/sample_byte/val.bin \
    --steps 200

# 生成文本
./llm generate --model checkpoints/latest.ckpt \
    --tokenizer data/sample_byte/tokenizer.bin \
    --prompt "Once upon a time"
```

### 方式二：直接运行预训练 GPT-2

```bash
# 编译、拉取 OpenAI GPT-2（仅用系统自带 Python）、查看权重并生成文本
make
python3 tools/import_online_model.py --hf-model gpt2 --out-dir models/gpt2
./llm inspect models/gpt2/model.bin
./llm generate --model models/gpt2/model.bin \
    --tokenizer models/gpt2/tokenizer.bin \
    --merges models/gpt2/raw/merges.txt \
    --prompt "The meaning of life is"
```

### 实用提示

- **硬件加速与线程**：macOS 自动启用 Apple Accelerate BLAS 与多线程；Linux 可使用
  `make USE_OPENBLAS=1` 编译（随时可用 `LLM_NUM_THREADS=4` 指定 CPU 线程数）。
- **数据集与 BPE 分词**：给 `tools/prepare_dataset.py` 传入 `--download-shakespeare` 可自动下载
  Tiny Shakespeare 语料，或用 `--tokenizer gpt2 --vocab-dir models/gpt2/raw` 生成 BPE 分片。
- **模型导入方式**：本地 HuggingFace 目录、`.safetensors` 或 `.bin` 可通过
  `python3 tools/import_local_model.py --input <路径>` 导入；在线导入脚本还支持模型别名
  （如 `gpt2-medium`、`distilgpt2`）、`--url <直链.bin>` 以及 `HF_TOKEN` 环境变量。
- **默认配置与常用参数**：默认参数集中在 [`configs/default.conf`](./configs/default.conf)；运行
  `./llm --help` 可查看 `--shuffle`、`--grad-accum`、`--log-file` 及通配符多分片等选项。

---

## 代码地图与开发者指南

每个目录只负责单一职责，保持严格单向依赖（`core -> nn -> model -> train/infer -> cli`）：

```text
llm/
│
├── src/core/        配置加载、张量内存池、常驻线程池与优雅停止控制
├── src/nn/          7 个独立神经网络算子层（BLAS / SIMD 加速严格收敛于此）
├── src/model/       后端无关的 GPT-2 前反向编排与连续头布局 KV Cache
├── src/train/       AdamW 优化器、CSV 指标日志与原子断点存档（.bin / .ckpt）
├── src/infer/       自回归文本采样器（贪婪、温度、Top-K / Top-P）
├── src/data/        多分片数据加载器、词表读取与纯 C BPE 编码器
├── src/cli/         命令行入口（`train`、`generate`、`inspect`）
│
├── include/         各模块公共头文件与接口契约
├── configs/         可直接修改的训练与生成默认配置（default.conf）
├── tools/           零依赖 Python 数据预处理与在线/本地模型导入脚本
└── tests/           24 套 C Unity 测试套件、Python 集成测试与 FP64 数值对齐校验
```

常用开发与验证命令（`Makefile` 已内置头文件自动依赖追踪）：

```bash
make test       # 运行全部 24 套 C 测试、Python 集成测试与 FP64 GPT-2 数值对齐
make sanitize   # 在 Sanitizer 下运行 C 与对齐测试（Linux ASan/UBSan，macOS UBSan）
make coverage   # 生成 Clang llvm-cov 覆盖率报告（src/ 100% 函数覆盖）
make pure       # 编译零外部依赖的纯单线程 C11 版本
```

---

## 参考与致谢

- 灵感来源：[karpathy/llm.c](https://github.com/karpathy/llm.c)
- 模型架构：[OpenAI GPT-2](https://github.com/openai/gpt-2)
- 封面贴纸来自 [@fenxer](https://github.com/fenxer) 创作的
  [LLM Things](https://df.fenx.work/llm-things/)，特别感谢精彩的贴纸设计！
- 开源协议：[MIT](./LICENSE)
