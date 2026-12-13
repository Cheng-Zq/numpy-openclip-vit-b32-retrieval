> **本仓库的说明**：`images/`、`cases.json` 与教师参考特征 `reference.npz` 已随仓库提交，克隆后可直接运行
> `python test.py`。下面的 `rebuild.py` 是题目提供的恢复脚本，它按教师发布包的布局读取
> `demo_data/data.csv` 与 `openclip_teacher/runs/current/demo_reference.npz`；这两处在学生仓库里并不存在，
> 因此本仓库不需要、也无法运行它。

# Retrieval demo data

Five text-to-image and five image-to-text cases share ten local images and their caption+headline text. The cases are curated fine-tuned-model successes, not a full-dataset accuracy estimate. `test.py` calculates its own NumPy embeddings after the exercises are completed; `reference.npz` is an independent teacher FP32 reference.

`data.csv` preserves the ten source records, original URLs and image hashes. `rebuild.py` restores all generated demo files without running the unfinished student encoder.

From the enclosing student directory:

```powershell
python demo_data/rebuild.py
```

Missing images are downloaded and converted to the original 512-pixel/JPEG format, then checked against the CSV SHA-256. Cases are reconstructed from CSV order. The independent reference is restored from `openclip_teacher/runs/current/demo_reference.npz`.

For an already-restored dataset:

```powershell
python demo_data/rebuild.py --source-root "C:\path\to\datasets"
```

The local source folder must contain raw/images paths from the CSV. Keep data.csv and rebuild.py when deleting generated demo files; these recovery files and the teacher reference restore images, cases.json and reference.npz.
