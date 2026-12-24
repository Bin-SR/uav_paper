# 新场景进行重建的步骤  
## 预备工作
首先要确保，根据`/setup/env_backup/setup.md`，把环境配置好  

组织目录
```
├── dependencies/
│   ├── nerfstudio/
│   └── tiny-cuda-nn/
├── dependencies/
├── uav_paper/
└── uav_scene_01/
    ├── raw_videos/ 放的是原始视频
    ├── images/     放的是视频抽帧图片   
    ├── colmap/
    ├── nerfstudio/
    ├── exports/
```  

检查COLMAP 和 FFmepg  
```
conda activate grad_nav

which ffmpeg
ffmpeg -version

which colmap
colmap -h
```  

### 安装带有cuda版本的colmap(可以使用GPU)  
```
sudo apt update
sudo apt install -y \
    git \
    build-essential \
    cmake \
    ninja-build \
    libboost-program-options-dev \
    libboost-graph-dev \
    libboost-system-dev \
    libeigen3-dev \
    libopenimageio-dev \
    openimageio-tools \
    libmetis-dev \
    libgoogle-glog-dev \
    libgtest-dev \
    libgmock-dev \
    libsqlite3-dev \
    libglew-dev \
    qt6-base-dev \
    libqt6opengl6-dev \
    libqt6openglwidgets6 \
    # qt6-svg-dev \       # ubuntu 24的包名
    libqt6svg6-dev \    # ubuntu 22的包名
    libcgal-dev \
    libceres-dev \
    libsuitesparse-dev \
    libcurl4-openssl-dev \
    libssl-dev \
    libopenblas-openmp-dev
```  

检查CUDA 编译器  
```
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH}

export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11

nvcc --version
```  

下载COLMAP的最新源码  
```
mkdir -p ~/Bin_SR/dependencies/src
cd ~/Bin_SR/dependencies/src
git clone --depth 1 https://github.com/colmap/colmap.git
cd colmap  

mkdir -p build
cd build
```  

执行cmake  
cmake对版本有要求, 因此在cmake时可能汇报错，报错后要删除之前的配置：`rm -rf build`
解决方法： `conda install -c conda-forge "cmake>=3.31,<4"` 
```
cmake .. -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$HOME/Bin_SR/dependencies/colmap-cuda \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCUDA_ENABLED=ON \
    -DHIP_ENABLED=OFF \
    -DBLA_VENDOR=OpenBLAS \
    -DFETCH_BOOST=ON
```   

cmake配置成功后编译 `ninja -j4`  

编译完成改安装 `ninja install` 会安装到`~/Bin_SR/dependencies/colmap-cuda/`

验证  
```
conda activate grad_nav
export COLMAP_CUDA=$HOME/Bin_SR/dependencies/colmap-cuda/bin/colmap
export PATH=$HOME/Bin_SR/dependencies/colmap-cuda/bin:$PATH
hash -r
which colmap
colmap -h | head -n 5
```
确保使用的是：`/home/czy/Bin_SR/dependencies/colmap-cuda/bin/colmap`  


检查Nerfstudio 的实际命令参数
```
ns-process-data --help
ns-process-data images --help
ns-process-data video --help
ns-train splatfacto --help
```  

## 视频抽帧 
创建目录 `mkdir -p uav_scene_01/{raw_videos,images,colmap,nerfstudio,exports,metadata}`, 把录制的视频放到对应文件夹中  

建议同时记录视频的分辨率、帧率、时长和编码  
```
for f in raw_videos/*.mp4; do
    echo "========== $f =========="
    ffprobe -v error \
        -select_streams v:0 \
        -show_entries stream=width,height,r_frame_rate,codec_name \
        -show_entries format=duration \
        -of default=noprint_wrappers=1 "$f"
done
```  

视频抽帧  
```
# A01：全局环绕，1 FPS
ffmpeg -y -i raw_videos/A01_global.mp4 \
    -vf "fps=1,scale=2048:-2" \
    -q:v 2 \
    images/A01_%05d.jpg

# A02：木箱A，1 FPS
ffmpeg -y -i raw_videos/A02_A_Box.mp4 \
    -vf "fps=1,scale=2048:-2" \
    -q:v 2 \
    images/A02_%05d.jpg

# A03：木箱B，1 FPS
ffmpeg -y -i raw_videos/A03_B_Box.mp4 \
    -vf "fps=1,scale=2048:-2" \
    -q:v 2 \
    images/A03_%05d.jpg

# A04：椅子前左，2 FPS
ffmpeg -y -i raw_videos/A04_FL_Chair.mp4 \
    -vf "fps=2,scale=2048:-2" \
    -q:v 2 \
    images/A04_%05d.jpg

# A05：椅子前右，2 FPS
ffmpeg -y -i raw_videos/A05_FR_Chair.mp4 \
    -vf "fps=2,scale=2048:-2" \
    -q:v 2 \
    images/A05_%05d.jpg

# B01：左侧路线，2 FPS
ffmpeg -y -i raw_videos/B01_Left.mp4 \
    -vf "fps=2,scale=2048:-2" \
    -q:v 2 \
    images/B01_%05d.jpg

# B02：中间路线，2 FPS
ffmpeg -y -i raw_videos/B02_Mid.mp4 \
    -vf "fps=2,scale=2048:-2" \
    -q:v 2 \
    images/B02_%05d.jpg

# B03：右侧路线，2 FPS
ffmpeg -y -i raw_videos/B03_Right.mp4 \
    -vf "fps=2,scale=2048:-2" \
    -q:v 2 \
    images/B03_%05d.jpg
```  

抽帧结果检查  
```
echo "图片总数："
find images -maxdepth 1 -name '*.jpg' | wc -l

echo "各视频图片数量："
for prefix in A01 A02 A03 A04 A05 B01 B02 B03; do
    printf "%s: " "$prefix"
    find images -maxdepth 1 -name "${prefix}_*.jpg" | wc -l
done

echo "图片目录大小："
du -sh images
```  

## COLMAP GPU 特征提取  
在`uav_scene_01`创建目录: `mkdir -p colmap/sparse`  
此时的目录结构：  
```
uav_scene_01/
├── raw_videos/             # 8段原始视频
├── images/                 # 约412张抽帧图像
├── colmap/
│   └── sparse/
├── nerfstudio/
├── exports/
```  

执行 GPU 特征提取  
```
CUDA_VISIBLE_DEVICES=0 colmap feature_extractor \
    --database_path colmap/database.db \
    --image_path images \
    --ImageReader.camera_model OPENCV \
    --ImageReader.camera_mode SINGLE \
    --FeatureExtraction.type SIFT \
    --FeatureExtraction.use_gpu 1 \
    --FeatureExtraction.gpu_index 0 \
    --FeatureExtraction.max_image_size 2048 \
    --SiftExtraction.max_num_features 8192 \
    2>&1 | tee metadata/01_feature_extraction.log
```  
提取完毕后检查db: `ls -lh colmap/database.db`,db主要保存图像信息、相机内参、特征点和特征描述子  

GPU 穷举特征匹配  
```
CUDA_VISIBLE_DEVICES=0 colmap exhaustive_matcher \
    --database_path colmap/database.db \
    --FeatureMatching.type SIFT_BRUTEFORCE \
    --FeatureMatching.use_gpu 1 \
    --FeatureMatching.gpu_index 0 \
    --FeatureMatching.guided_matching 1 \
    2>&1 | tee metadata/02_feature_matching.log
```  
这个过程有些耗时  


执行 Mapper 稀疏重建  
```
CUDA_VISIBLE_DEVICES=0 colmap mapper \
    --database_path colmap/database.db \
    --image_path images \
    --output_path colmap/sparse \
    2>&1 | tee metadata/03_mapper.log
```  
检查：
```  
ls colmap/sparse/
for model in colmap/sparse/*; do
    if [ -d "$model" ]; then
        echo "========== $model =========="
        colmap model_analyzer --path "$model"
    fi
done
```

查看gui： `colmap gui`  
打开界面后，在菜单栏选择file->Import model->`/uav_scene_01/colmap/sparse/0`  

导出点云ply：  
```
cd ~/Bin_SR/uav_scene_01

colmap model_converter \
    --input_path colmap/sparse/0 \
    --output_path colmap/sparse_points.ply \
    --output_type PLY
```  

## 进入 Nerfstudio 数据转换  
在`uav_scene_01`目录中,创建:  
```
mkdir -p nerfstudio/images
mkdir -p nerfstudio/colmap/sparse/0
```  

```
cp -a images/*.jpg nerfstudio/images/
cp -a colmap/sparse/0/. nerfstudio/colmap/sparse/0/

# 检查
ls nerfstudio/colmap/sparse/0/
find nerfstudio/images -name '*.jpg' | wc -l
```  

生成 transforms.json  
```
ns-process-data images \
    --data images \
    --output-dir nerfstudio \
    --skip-colmap \
    --skip-image-processing \
    --colmap-model-path colmap/sparse/0 \
    --num-downscales 0 \
    2>&1 | tee metadata/04_nerfstudio_process.log
```  
检查 transforms.json  
```
python - <<'PY'
import json
from pathlib import Path

root = Path("nerfstudio")

with open(root / "transforms.json") as f:
    data = json.load(f)

print("========== Camera Parameters ==========")

for key in [
    "camera_model",
    "w", "h",
    "fl_x", "fl_y",
    "cx", "cy",
    "k1", "k2",
    "p1", "p2",
    "ply_file_path",
    "applied_transform",
    "applied_scale"
]:
    print(f"{key}: {data.get(key)}")

frames = data["frames"]

print("\n========== Frames ==========")
print("Total frames:", len(frames))

missing = []

for frame in frames:
    path = root / frame["file_path"]
    if not path.exists():
        missing.append(str(path))

print("Missing images:", len(missing))

print("\nFirst frame:")
print(json.dumps(frames[0], indent=4))

if missing:
    print("\nMissing paths:")
    print("\n".join(missing[:10]))
PY
```  

## 训练  
```
cd uav_scene_01

set -o pipefail

CUDA_VISIBLE_DEVICES=0 ns-train splatfacto \
    --data nerfstudio \
    --experiment-name uav_scene_01 \
    --max-num-iterations 30000 \
    --pipeline.model.random-init False \
    --vis viewer+tensorboard \
    2>&1 | tee metadata/05_splatfacto_train_retry.log
```  
这里可能会报错，由于Pillow版本的问题：   
```
python -m pip show Pillow

# 安装旧版
python -m pip install "Pillow==11.3.0"

python -c "import PIL; print(PIL.__version__)"
python -m pip check
```  

记录训练和评估指标  
`tensorboard --logdir outputs --port 6006`  

在训练过程中检查重建效果：`http://localhost:7007`  
训练结束后,会生成`/output目录`：
```
RUN=outputs/uav_scene_01/splatfacto/<Time_Stamp>
ns-viewer --load-config $RUN/config.yml
# 可能会由于torch旧版的api报错，以下是解决
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 ns-viewer --load-config $RUN/config.yml
# 导出3DGS同理
```  
## 导出3DGS模型  
```
cd uav_scene_01
mkdir -p exports/gaussian_splat_v1

ns-export gaussian-splat \
    --load-config $RUN/config.yml \
    --output-dir exports/gaussian_splat_v1  

ls -lh exports/gaussian_splat_v1/
```

最终目录结构：  
```
uav_scene_01/
│
├── raw_videos/
│   ├── A01_global.mp4
│
├── images/
│
├── colmap/
│   ├── sparse/0/
│   └── sparse_points.ply
│
├── nerfstudio/
│   ├── images/
│   ├── colmap/
│   ├── transforms.json
│   └── sparse_pc.ply
│
├── outputs/
│
├── exports/
│   └── gaussian_splat_v1/
│       └── splat.ply

```