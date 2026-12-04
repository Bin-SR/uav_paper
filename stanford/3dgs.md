# 对场景重建  
```
cd ~/Bin_SR

mkdir -p gradnav_scene/lab_v1/{raw,data,outputs,exports,point_cloud}

cd gradnav_scene/lab_v1

tree -d
```  
```
conda activate grad_nav

which python
which ns-process-data
which ns-train
which ns-export
which colmap
which ffmpeg
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

# 安装COLMAP 
# sudo apt update
# sudo apt install colmap ffmpeg
colmap -h
```  

```
cd ~/Bin_SR/gradnav_scene/lab_v1

ffprobe -v error \
    -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate,duration \
    -of default=noprint_wrappers=1 \
    raw/lab_v1.mp4
```

开始抽帧和COLMAP重建  
```
ns-process-data video \
    --data raw/lab_v1.mp4 \
    --output-dir data \
    --num-frames-target 500
```  
得到目录结构：  
```
data/
├── images/
│   ├── frame_00001.png
│   ├── frame_00002.png
│   └── ...
├── images_2/
├── images_4/
├── images_8/
├── colmap/
│   ├── database.db
│   └── sparse/
│       └── 0/
│           ├── cameras.bin
│           ├── images.bin
│           └── points3D.bin
└── transforms.json
```  
| 文件 | 内容 |
|---|---|
| `cameras.bin` | 相机内参、相机模型 |
| `images.bin` | 图像名称、相机外参、二维特征 |
| `points3D.bin` | SfM 稀疏三维点云 |
| `transforms.json` | 转换为 Nerfstudio 格式的相机参数和位姿 |  

判断COLMAP是否重建成功`colmap model_analyzer --path data/colmap/sparse/0`  
```
python - <<'PY'
import json

with open("data/transforms.json") as f:
    data = json.load(f)

print("Registered frames:", len(data["frames"]))
print("Camera model:", data.get("camera_model"))
print("Image width:", data.get("w"))
print("Image height:", data.get("h"))
print("fx:", data.get("fl_x"))
print("fy:", data.get("fl_y"))
PY
```  

开始训练：  
```
conda activate grad_nav

cd ~/Bin_SR/gradnav_scene/lab_v1

ns-train splatfacto \
    --data "$(pwd)/data" \
    --output-dir "$(pwd)/outputs" \
    --experiment-name lab_v1 \
    --max-num-iterations 30000
```  

预期得到目录结构:  
```
outputs/
└── lab_v1/
    └── splatfacto/
        └── <timestamp>/
            ├── config.yml
            ├── dataparser_transforms.json
            └── nerfstudio_models/
                └── step-000029999.ckpt
```  
| 文件 | 作用 |
|---|---|
| `config.yml` | 模型配置、数据路径、训练参数 |
| `dataparser_transforms.json` | 数据坐标变换与尺度信息 |
| `step-000029999.ckpt` | 训练完成的高斯模型参数 |
| `data/transforms.json` | 输入图像对应的相机参数和位姿 |
| `data/images/` | 原始训练图像 |
| `data/colmap/` | COLMAP 重建数据 |  

查看训练结果`ns-viewer --load-config outputs/lab_v1/splatfacto/<timestamp>/config.yml`  

导出`splat.ply`  
```
ns-export gaussian-splat \
    --load-config outputs/lab_v1/splatfacto/<timestamp>/config.yml \
    --output-dir exports/splat
```