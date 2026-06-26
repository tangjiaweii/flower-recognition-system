# 🌸 花朵识别系统

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Flask-2.3+-green?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/ResNet--18-Transfer%20Learning-orange" alt="ResNet18">
  <img src="https://img.shields.io/badge/License-Learning--Only-yellow" alt="License">
</p>

基于 **PyTorch + ResNet18 迁移学习** 的花朵图像分类系统，能够识别 5 种花卉。采用两阶段训练策略，支持命令行预测和 Web 界面拖拽识别。

---

## ✨ 功能特性

| 特性 | 说明 |
|------|------|
| 🧠 迁移学习 | 基于 ImageNet 预训练 ResNet18，小数据集也能高精度 |
| 📚 两阶段训练 | 阶段1 冻结骨干网络快速收敛 → 阶段2 全网络微调提升精度 |
| 🔄 数据增强 | 翻转、旋转、颜色抖动、随机擦除等 8 种变换，防止过拟合 |
| ⏹️ 早停机制 | 验证准确率 7 轮无提升自动停止 |
| 📉 学习率衰减 | 验证损失 3 轮无改善自动减半学习率 |
| 🌐 Web 界面 | Flask 网页版，支持拖拽上传 + 动画概率条 |
| 🔌 REST API | `POST /predict` 接口，返回 JSON 格式识别结果 |
| ⚡ 一键运行 | Windows 批处理脚本，双击即可训练和预测 |

---

## 🌺 支持识别的花卉

| 类别 | 英文名 | 样本数 |
|------|--------|--------|
| 🌼 雏菊 | Daisy | 633 |
| 🌿 蒲公英 | Dandelion | 898 |
| 🌹 玫瑰 | Roses | 641 |
| 🌻 向日葵 | Sunflowers | 699 |
| 🌷 郁金香 | Tulips | 799 |

> 数据集来源：TensorFlow Flowers，共 3,670 张图片

---

## 🏗️ 技术架构

```
输入图片 (224×224×3)
    │
    ▼
┌─────────────────────────────┐
│     ResNet18 骨干网络        │  ← ImageNet 预训练权重
│  (卷积层 + 残差连接 × 18层)  │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│     自定义分类器             │  ← 新训练
│  Dropout(0.5)               │
│  Linear(512 → 256) + ReLU   │
│  Dropout(0.3)               │
│  Linear(256 → 5)            │
└─────────────────────────────┘
    │
    ▼
输出：5 类花卉概率
```

### 两阶段训练策略

```
阶段1：特征提取（10 轮）
├── 冻结 ResNet18 骨干网络
├── 仅训练自定义分类器 + layer4
├── 学习率：0.001
└── 目的：快速学会大致分类
        ↓
阶段2：微调（最多 20 轮）
├── 解冻所有层
├── 学习率：0.0001（阶段1 的 1/10）
├── 早停：7 轮无提升自动停止
└── 目的：精细调整，适应花朵特征
```

### 数据增强策略

| 变换 | 说明 | 参数 |
|------|------|------|
| RandomResizedCrop | 随机裁剪 | 224×224，面积 64%~100% |
| RandomHorizontalFlip | 水平翻转 | 50% 概率 |
| RandomVerticalFlip | 垂直翻转 | 10% 概率 |
| RandomRotation | 随机旋转 | ±45° |
| ColorJitter | 颜色抖动 | 亮度/对比度/饱和度 ±30% |
| RandomAffine | 仿射变换 | 平移 ±10%，缩放 95%~105% |
| RandomErasing | 随机擦除 | 20% 概率，面积 2%~10% |

---

## 🚀 快速开始

### 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 10/11 |
| Python | 3.8+（推荐 3.10+） |
| 内存 | 4GB 以上 |
| GPU | 可选（NVIDIA 显卡 + CUDA 可加速训练） |

### 安装与运行

```bash
# 1. 克隆仓库
git clone https://github.com/tangjiaweii/flower-recognition-system.git
cd flower-recognition-system

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载数据集
# 从 TensorFlow Flowers 数据集下载，解压到 flower_photos/ 目录
# 或使用自己的花卉图片数据集（每个类别一个子文件夹）

# 4. 训练模型（两阶段，推荐）
python train.py --two-stage

# 5. 启动 Web 界面
python app.py
```

启动后访问 **http://127.0.0.1:5000**，拖拽花卉图片即可识别。

### 一键运行（Windows）

| 脚本 | 功能 |
|------|------|
| `one_click_run.bat` | 安装依赖 + 两阶段训练 + 预测演示 |
| `run.bat` | 快速运行（自动检测是否需要训练） |
| `start_web.bat` | 启动 Web 识别界面 |

### 命令行用法

```bash
# 完整流程：检查依赖 → 检查数据 → 训练 → 预测
python run.py

# 跳过训练，直接预测
python run.py --no-train

# 强制重新训练
python run.py --train

# 预测指定图片
python run.py --predict "path/to/flower.jpg"

# 启动 Web 版
python run.py --web

# 单独训练
python train.py                # 标准单阶段
python train.py --two-stage    # 两阶段（推荐）

# 单独预测
python predict.py <图片路径>

# 查看数据集统计
python utils.py
```

---

## 🌐 Web 界面

<p align="center">
  <em>拖拽上传 · 动画概率条 · 识别历史 · 花卉百科</em>
</p>

### API 接口

```bash
# POST /predict
curl -X POST -F "file=@flower.jpg" http://127.0.0.1:5000/predict

# 返回 JSON
{
  "class": "玫瑰",
  "class_en": "roses",
  "confidence": 95.23,
  "all_probs": {
    "玫瑰": 95.23,
    "雏菊": 2.15,
    "蒲公英": 1.32,
    "向日葵": 0.87,
    "郁金香": 0.43
  }
}
```

---

## 📁 项目结构

```
花朵识别系统/
├── run.py                  # 主入口（一键运行）
├── config.py               # 配置文件（路径、超参数、类别名）
├── model.py                # CNN 模型定义（ResNet18 迁移学习）
├── train.py                # 模型训练（两阶段策略）
├── predict.py              # 单张图片预测
├── data_loader.py          # 数据加载与数据增强
├── app.py                  # Flask Web 应用
├── utils.py                # 工具函数（统计、可视化）
├── requirements.txt        # Python 依赖
├── one_click_run.bat       # 一键训练脚本
├── run.bat                 # 快速运行脚本
├── start_web.bat           # Web 版启动脚本
├── templates/
│   └── index.html          # Web 前端页面
├── flower_photos/          # 数据集（需单独下载）
│   ├── daisy/
│   ├── dandelion/
│   ├── roses/
│   ├── sunflowers/
│   └── tulips/
├── saved_models/           # 训练好的模型权重
│   ├── best_model.pth
│   └── final_model.pth
└── outputs/                # 生成的可视化结果
    ├── training_curves_*.png
    └── prediction_result.png
```

---

## ⚙️ 配置说明

编辑 `config.py` 可调整参数：

```python
# 图像尺寸
IMG_HEIGHT = 224
IMG_WIDTH = 224

# 训练参数
BATCH_SIZE = 32          # 批次大小（内存不够可改小）
EPOCHS = 50              # 最大训练轮数
LEARNING_RATE = 0.001    # 初始学习率
VALIDATION_SPLIT = 0.2   # 验证集比例

# 类别配置
NUM_CLASSES = 5
CLASS_NAMES = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
CLASS_NAMES_CN = {'daisy': '雏菊', 'dandelion': '蒲公英', ...}
```

---

## 📊 预期性能

| 指标 | 预期值 |
|------|--------|
| 训练集准确率 | 90-98% |
| 验证集准确率 | 85-93% |
| CPU 训练时间 | 15-30 分钟 |
| GPU 训练时间 | 3-8 分钟 |
| 单张预测时间 | < 1 秒 |

---

## ❓ 常见问题

<details>
<summary><b>Q: 缺少 torch 模块？</b></summary>

```bash
pip install torch torchvision
# 如需 GPU 支持，访问 https://pytorch.org 获取对应版本
```
</details>

<details>
<summary><b>Q: 训练速度很慢？</b></summary>

- 有 NVIDIA 显卡：安装 CUDA 版 PyTorch 加速
- 仅 CPU：减小 `BATCH_SIZE`（如 16）和 `EPOCHS`（如 20）
</details>

<details>
<summary><b>Q: 中文显示为方块？</b></summary>

确保系统安装了「微软雅黑」字体（Windows 默认已安装）。
</details>

<details>
<summary><b>Q: 端口 5000 被占用？</b></summary>

修改 `app.py` 中的端口号：
```python
app.run(host='127.0.0.1', port=8080)
```
</details>

<details>
<summary><b>Q: 想用自己的数据集？</b></summary>

1. 创建 `flower_photos/` 目录，每个类别一个子文件夹
2. 修改 `config.py` 中的 `CLASS_NAMES`、`CLASS_NAMES_CN`、`NUM_CLASSES`
3. 运行 `python train.py --two-stage` 重新训练
</details>

---

## 📦 依赖说明

```
torch>=2.0.0           # 深度学习框架
torchvision>=0.15.0    # 预训练模型、数据增强
numpy>=1.21.0          # 数值计算
matplotlib>=3.5.0      # 训练曲线可视化
Pillow>=9.0.0          # 图片处理
flask>=2.3.0           # Web 服务器
```

---

## 📄 许可证

本项目仅供学习和研究使用。

---

<p align="center">
  ⭐ 如果这个项目对你有帮助，请给个 Star 支持一下！
</p>
