# LeRobot MP4 视频编码修复总结

## 问题描述

使用 `export_format: "lerobot"` 采集数据时，虽然配置了 `use_videos=True`，但实际上没有生成 mp4 视频文件，只有 PNG 图像序列。日志显示 `total_videos: 0`。

## 根本原因

LeRobot 的视频编码逻辑依赖于 feature schema 中相机的 `dtype` 字段：
- `dtype="video"` → 编码为 mp4
- `dtype="image"` → 保存为 PNG 序列

在 `rlinf/data/storage/lerobot/writer.py` 中，所有相机 features 被硬编码为 `dtype="image"`，没有考虑 `use_videos` 参数。

## 修复内容

**文件：** `rlinf/data/storage/lerobot/writer.py`

**修改位置：** 第 152-168 行

**修改前：**
```python
if has_image:
    features["image"] = {
        "dtype": "image",  # 硬编码为 "image"
        "shape": list(image_shape),
        "names": ["height", "width", "channel"],
    }
for keys in (wrist_image_keys, extra_view_image_keys):
    if keys:
        for key, shape in keys.items():
            features[key] = {
                "dtype": "image",  # 硬编码为 "image"
                "shape": list(shape),
                "names": ["height", "width", "channel"],
            }
```

**修改后：**
```python
# Use "video" dtype when use_videos=True so LeRobot encodes to mp4
camera_dtype = "video" if use_videos else "image"

if has_image:
    features["image"] = {
        "dtype": camera_dtype,  # 根据 use_videos 动态设置
        "shape": list(image_shape),
        "names": ["height", "width", "channel"],
    }
for keys in (wrist_image_keys, extra_view_image_keys):
    if keys:
        for key, shape in keys.items():
            features[key] = {
                "dtype": camera_dtype,  # 根据 use_videos 动态设置
                "shape": list(shape),
                "names": ["height", "width", "channel"],
            }
```

## 验证结果

运行测试后确认：

```
=== Feature dtypes ===
image: dtype=video
wrist_image-0: dtype=video
wrist_image-1: dtype=video

=== Video keys ===
video_keys: ['image', 'wrist_image-0', 'wrist_image-1']
total_videos: 3

=== Video files ===
Found 3 mp4 files:
  videos/chunk-000/image/episode_000000.mp4
  videos/chunk-000/wrist_image-0/episode_000000.mp4
  videos/chunk-000/wrist_image-1/episode_000000.mp4
```

✅ 所有相机成功编码为 mp4 视频

## 配置说明

### 配置文件修改

**文件：** `examples/embodiment/config/realworld_collect_data_ur5e.yaml`

```yaml
episode_video:
  enabled: false  # 禁用独立录制，避免重复
  # LeRobot 格式自带 mp4 编码，无需额外录制
```

### 数据集结构

```
<save_dir>/rank_0/id_0/
├── videos/chunk-000/
│   ├── image/episode_000000.mp4
│   ├── wrist_image-0/episode_000000.mp4
│   ├── wrist_image-1/episode_000000.mp4
│   └── wrist_image-2/episode_000000.mp4
├── data/chunk-000/episodes.parquet
└── episodes.jsonl
```

## 视频编码参数

LeRobot 使用以下编码设置：
- **编码器：** `libsvtav1` (SVT-AV1)
- **质量：** CRF=30
- **像素格式：** yuv420p
- **预设：** preset 8 (fast encoding)
- **帧率：** 从配置中的 `fps` 继承（默认 10 fps）

## 使用说明

1. 确保配置文件中 `export_format: "lerobot"`
2. 默认 `use_videos=True`，会自动生成 mp4
3. 如需 PNG 序列，可在代码中设置 `use_videos=False`
4. 禁用 `episode_video.enabled` 避免重复录制

## 相关文件

- `rlinf/data/storage/lerobot/writer.py` - 主要修复
- `examples/embodiment/config/realworld_collect_data_ur5e.yaml` - 配置修改
- `rlinf/data/storage/lerobot/compat.py` - 数据添加逻辑（未修改）

---

**修复时间：** 2026-08-19  
**测试状态：** ✅ 通过
