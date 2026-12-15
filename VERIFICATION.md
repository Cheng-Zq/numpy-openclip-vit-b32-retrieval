# 提交前复验记录

2026-12-15 提交前在本机实际执行的命令与原始输出。环境：Windows 11、Python 3.13、NumPy 2.5.5、
Pillow 13.0.0，float32，OpenBLAS 4 线程。所有命令都在仓库根目录执行（`openclip.npz` 已放在该目录）。

## 1. 与教师 FP32 参考对齐 + 10 条检索用例

```
$ python test.py --check
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

## 2. 独立校验（不依赖模型自身的损失与相似度实现）

```
$ python verify.py
PASS  image tower vs teacher reference                 max |d| = 4.321e-07
PASS  text tower vs teacher reference                  max |d| = 2.459e-07
PASS  loss = independent log-sum-exp (own embeddings)  model 0.0000129219 vs ref 0.0000129700
PASS  loss is not a constant                           a stub returning 0 would fail this check
PASS  loss on reference embeddings agrees              model 0.0000129219 vs teacher-feature 0.0000129700
PASS  similarity = cosine definition                   max |d| = 1.192e-07
PASS  similarity shape                                 shape = (3, 4)
PASS  text queries encode to unit vectors              norm range = 0.99999994 .. 1.00000000
PASS  long query is truncated to 77 tokens             tokens = 77, last id = 49407
PASS  text->image scores are finite and in [-1,1]      shape = (6, 10), range = 0.3444 .. 0.6440
PASS  image->text equals transpose of text->image      max |d| = 5.960e-08
PASS  padding does not change the EOT vector           max |d| = 1.341e-07

12/12 checks passed
```

## 3. 自由查询

```
$ python test.py --text "a person riding a bicycle"
C:\Users\John\Desktop\Python_Final_Project\demo_data\images\n24_03abf0c4-9202-55fc-abf2-2e2f3427b322.jpg

$ python test.py --image "demo_data/images/n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg"
caption: Naomi Watts at home with “Swing,” a 2011 work in graphite and ink on paper by Alison Simmons, left, and “Tumbling Boy” by Scott Avett.
headline: For Naomi Watts, Art Is Like a Tattoo. She Explains How.
```

## 4. 结果导出

```
$ python test.py --text "a basketball player" --output _ver_tmp/out
C:\Users\John\Desktop\Python_Final_Project\demo_data\images\n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg
$ ls -R _ver_tmp/out
_ver_tmp/out:
text

_ver_tmp/out/text:
01.jpg
01.txt
results.json
```

## 5. 结论

- `test.py --check` 与教师 FP32 参考逐位对齐：token 完全一致，图像/文本嵌入最大绝对误差 4.32e-7 / 2.46e-7，
  对称损失 1.2922e-5，10 条用例双向 Top-1 全部命中。
- `verify.py` 的 12 项独立检查全部通过：损失与独立 log-sum-exp 复算一致（差 4.8e-8，来自 float32 舍入），
  相似度与余弦定义一致（差 1.2e-7），文→图分数落在 [-1,1] 且与图→文矩阵互为转置（差 6.0e-8，说明
  两个方向用的是同一套 512 维嵌入），非平凡输入（中文、长句、纯标点）都得到单位向量，因果掩码对填充不敏感。
- 三条命令行入口（`--text`、`--image`、`--output`）实跑正常，导出目录含 `01.jpg`、`01.txt` 与 `results.json`。

记录中的路径以 `<repo>` 表示仓库根目录；`_ver_tmp/` 只是本次复验的临时目录，未提交。
