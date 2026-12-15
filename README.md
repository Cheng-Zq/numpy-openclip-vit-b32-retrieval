# NumPy OpenCLIP ViT-B-32：图像–文本双向检索

> 仓库地址：https://github.com/Cheng-Zq/numpy-openclip-vit-b32-retrieval

用**纯 NumPy**（不依赖 PyTorch / `open_clip` / SciPy）复现微调后 OpenCLIP ViT-B-32 的前向推理，实现「以文搜图」与「以图搜文」两个方向的检索。全部矩阵乘法、注意力、层归一化、GELU、池化与损失函数均由本仓库自行实现，权重直接读取 `openclip.npz` 中的 151,277,313 个 float32 参数。

- 模型：ViT-B-32 双塔。视觉塔 12 层 / 宽 768 / 12 头；文本塔 12 层 / 宽 512 / 8 头；共享 512 维嵌入空间
- 任务：给定任意文字返回最匹配的图片路径；给定任意图片返回最匹配的标题与摘要
- 结果：与教师 FP32 参考实现的最大绝对误差 **4.3×10⁻⁷**（视觉）/ **2.5×10⁻⁷**（文本），10 条精选样例双向 Top-1 **10/10**
- 实验报告：`report/2025681104程宗庆Python大项目作业.pdf`（11 页：封面 + 9 页正文 + 批阅页），排版源 `report/report.html`
- 复验记录：`VERIFICATION.md`（提交前实跑的命令与输出）

## 目录结构

```
.
├── clip.py              # 权重加载、余弦相似度（TODO-08）、对称 InfoNCE 损失（TODO-09）、排序
├── image_encoder.py     # LayerNorm、多头注意力（TODO-02/03）、Transformer 块（TODO-04）、
│                        # 分块（TODO-01）、图像编码（TODO-05/06）
├── text_encoder.py      # 词嵌入 + 位置编码、因果注意力、EOT 池化（TODO-07）
├── preprocess_image.py  # 最短边 BICUBIC 缩放 + 中心裁剪 + CHW 归一化（题目提供）
├── preprocess_text.py   # 原始 49,408 词表 byte-level BPE、SOT/EOT、填充（题目提供）
├── test.py              # 参考数值校验与交互式检索（题目提供，未改动）
├── verify.py            # 独立校验：log-sum-exp 复算损失、余弦定义复算相似度、非平凡输入
├── openclip.npz         # 613 MB 微调权重（未提交，从畅课平台下载后放入本目录）
├── data.csv             # N24News 源数据 20,000 条元信息（24 MB，未提交，见"数据与许可"）
├── demo_data/           # 10 张演示图（images/）、cases.json、教师参考特征 reference.npz，
│                        # 以及 README.md 与 rebuild.py（数据恢复脚本）
├── report/              # 实验报告 PDF、可打印 HTML 排版源与插图
└── VERIFICATION.md      # 提交前实跑记录（--check / verify.py / --text / --image / --output 的原始输出）
```

## 从零复现（空目录起步）

```bash
# 1) 取代码
git clone https://github.com/Cheng-Zq/numpy-openclip-vit-b32-retrieval.git
cd numpy-openclip-vit-b32-retrieval

# 2) 依赖：只需要这两个
python -m pip install numpy pillow

# 3) 放入课程权重：从畅课发布包 Python_Final_Project.zip 取出 openclip.npz，
#    放到仓库根目录（与 test.py 同级）。文件 613 MB，超过 GitHub 单文件限制，故未提交。
#    Windows 示例：copy "C:\path\to\Python_Final_Project\openclip.npz" .

# 4) 自检：与教师 FP32 参考比对 + 10 条检索用例（约 1 分钟）
python test.py --check

# 4b) 独立校验：用独立实现的 log-sum-exp 复算损失，并打印两塔相对参考的最大误差
python verify.py

# 5) 自由查询（文字→图片 / 图片→文字）
python test.py --text "a person riding a bicycle"
python test.py --image "demo_data/images/n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg"
python test.py --interactive
```

`--check` 的输出应包含：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 … I2T-05 PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

补充说明：`--full-gallery`（检索 `data.csv` 对应的 20,000 条候选）依赖教师侧才有的
`datasets/sources.csv`、`datasets/raw/images` 和 `openclip_teacher/runs/current/gallery.npz`，
本仓库不包含这些文件，因此在克隆下来的目录里只能运行 `--check` 与 `demo_data` 的 10 条图库。

## 需要补全的 9 个练习点

| 练习 | 位置 | 空白步骤 | 关键点 |
| --- | --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | 3 | `[B,3,224,224] → [B,3,7,32,7,32] → [B,7,7,3,32,32] → [B,49,3072]` |
| TODO-02 | `MultiHeadAttention.split_heads` | 2 | `[B,L,D] → [B,L,H,64] → [B,H,L,64]` |
| TODO-03 | `MultiHeadAttention.__call__` | 11 | QKV 投影（`weight.T`）、`√64` 缩放、行最大值平移的 softmax、多头合并 |
| TODO-04 | `TransformerBlock.__call__` | 8 | Pre-LN：`x + Attn(LN(x))`，`x + MLP(LN(x))` |
| TODO-05 | `ImageEncoder.embed` | 3 | patch 投影（无偏置）、拼 CLS、加位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 7 | 12 层全可见注意力、CLS 池化、`visual.proj`（不转置）、L2 归一化 |
| TODO-07 | `TextEncoder.__call__` | 4 | 12 层因果注意力、首个 EOT(49407) 池化、`text_projection`（不转置） |
| TODO-08 | `CLIP.similarity` | 1 | `images @ texts.T` → `[N,M]` |
| TODO-09 | `CLIP.contrastive_loss` | 6 | 两个方向的交叉熵取平均，`log Σexp(x−max) − (x_ii−max)` |

上表共 45 个空白步骤（`grep -o "\[TODO-0[0-9]\]" *.py` 可数出），与题目说明的 45 步一致；教师 README 里的「答案行数」统计的是补全后新增的行数，与此列不同。

题目提供的代码（含其原有的常量、逗号间距与注释格式）一律保持原样，只在 `raise NotImplementedError` 处填写空白，便于与框架逐行对照；新增代码另起 `PATCH_SIZE` 之类的模块常量，不改动给定的函数签名与调用结构。

实现约束：只用 `np.array/reshape/transpose/tile/concatenate/stack`、`mean/sum/max`、`sqrt/exp`、矩阵乘法、索引与基本 Python 循环；`math.log`、`math.erf` 为标准库函数。

## 实现要点

1. **权重方向**：原始 checkpoint 的线性层权重为 `[out,in]`，因此一律 `x @ W.T + b`；只有 `visual.proj` 与 `text_projection` 是 `[in,out]`，**不转置**。
2. **数值稳定**：注意力 softmax 与交叉熵都先减去每行最大值，避免 `exp` 溢出；`LayerNorm` 使用 `1e-5`，L2 归一化把长度钳到 `1e-12`，防止除零。
3. **因果掩码**：文本塔在 `scores[:, :, q, q+1:]` 上写 `-1e9`，保证位置 `i` 只能看到 `0..i`。真实 checkpoint 没有 padding-key mask，EOT 之后补的 0（填充位）全在掩码区，因此 EOT 行与填充长度无关。
4. **EOT 池化**：用 `(row == 49407).argmax()` 取每行的首个 EOT 位置，再做索引和 `np.stack`，而不是假设固定第 77 位，这样用户文本里出现 `<end_of_text>` 这个特殊词元时也能正确处理（分词器用 `<end_of_text>` / `<start_of_text>` 作为字面量）。
5. **纯 NumPy 的代价**：GELU 用 `math.erf` 逐元素循环（保持与真实权重一致），是单张图像 0.32 s 推理时间的主要来源之一。

## 实测数据（本机 AMD Ryzen 9 8945HX，Windows 11，NumPy 2.5.5，float32，OpenBLAS 4 线程）

| 指标 | 数值 |
| --- | --- |
| 参数量 | 151,277,313（视觉塔 87.85 M，文本塔 63.43 M，温度 1） |
| 理论计算量 | 8.86 GFLOP / 图，6.00 GFLOP / 文本（乘加计 2） |
| 单图编码 | 0.322 s（5 次中位数） |
| 单条文本编码 | 0.288 s（5 次中位数） |
| 10 图连续编码（逐张调用） | 3.06 s（10 张逐张调用累加，3 次取中位数） |
| 10 文本连续编码（逐条调用） | 2.96 s（10 条逐条调用累加，含分词） |
| 与教师参考最大误差 | 图像 4.3e-7，文本 2.5e-7，token 完全一致 |
| 相似度 | 对角均值 0.7822，非对角均值 0.5475，两者相差 0.2347；逐样本判别间隔（正确对减最强干扰项）平均 0.165，最小 0.096 |
| 双向 Top-1 | 10/10 与 10/10（10 条精选样例，非数据集准确率） |
| 对称 InfoNCE 损失 | 1.29e-5（`exp(logit_scale)=100`，温度 0.01） |

## 重新生成报告 PDF

`report/report.html` 是排版源（A4、1 英寸页边距、与课程 LaTeX 模板同版式：封面、Objectives、Overview、
Implementations、Results、Discussion、批阅页），页码由打印后处理写进正文页脚。改动后可重新打印：

```bash
"C:/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --no-pdf-header-footer \
  --print-to-pdf="report/2025681104程宗庆Python大项目作业.pdf" "file:///C:/Users/John/Desktop/Python_Final_Project/report/report.html"
```

## 数据与许可

`demo_data` 中的图片与文本来自 N24News（The New York Times 新闻图文对）子集，仅用于课程实验；`data.csv` 保留 20,000 条源记录与原始链接，24 MB，未随仓库提交（课程发布包内自带，或按畅课平台说明获取）。

`demo_data/rebuild.py` 是题目提供的恢复脚本，它按教师发布包的目录布局读取 `demo_data/data.csv` 与
`openclip_teacher/runs/current/demo_reference.npz`；这两处在本仓库中都不存在，因此克隆后无需运行它——
演示图片、`cases.json` 与教师参考特征 `reference.npz` 已经直接提交。`openclip.npz` 体积 613 MB，超过 GitHub 单文件限制，未随仓库提交；按课程要求从畅课平台获取后放在本目录即可运行。
