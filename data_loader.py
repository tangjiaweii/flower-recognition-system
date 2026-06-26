# -*- coding: utf-8 -*-
"""
================================================================================
数据加载与预处理模块 - 负责读取和处理图片数据
================================================================================
这个文件的作用：
  1. 从 flower_photos 文件夹读取所有花朵图片
  2. 把图片分成"训练集"（用来训练模型）和"验证集"（用来检验效果）
  3. 对图片进行"数据增强"（让图片变着花样出现，防止模型死记硬背）
  4. 把处理好的图片打包成"批次"，方便模型训练

什么是数据增强？
  想象你在教小朋友认花，你会给他看不同角度、不同光线、不同大小的花，
  这样他就能认出各种各样的花，而不是只会认一种样子。
  数据增强就是把一张图片变成很多张"不一样"的图片：
  - 翻转（左右翻、上下翻）
  - 旋转（转个角度）
  - 变色（亮一点、暗一点、颜色深一点）
  - 裁剪（只取图片的一部分）
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
import os           # 处理文件路径
import random       # 随机数（用于打乱数据顺序）
import torch        # PyTorch 深度学习框架
from torchvision import datasets, transforms  # 图像数据集加载和图像变换工具
from torch.utils.data import DataLoader, random_split  # 数据加载器和数据集划分工具
import config       # 导入我们的配置文件


# ============================================================
# 数据预处理/数据增强函数
# ============================================================
def get_transforms(is_train=True):
    """
    获取图像预处理的"流水线"（一系列处理步骤）

    参数：
      is_train: 是否为训练集
        - True（训练集）：做数据增强（翻转、旋转、变色等）+ 归一化
        - False（验证集）：只做缩放和归一化（不做增强，保持原样）

    返回：
      transform: 一个"流水线"，会按顺序执行所有处理步骤

    为什么训练集要做数据增强？
      因为训练集的图片数量有限，通过数据增强可以"制造"出更多不一样的图片，
      让模型学到更本质的特征，而不是死记硬背某张图片的样子。
    """
    if is_train:
        # ====== 训练集的数据增强流水线 ======
        # 每个步骤都会对图片做一种变换，让图片变得"不一样"
        return transforms.Compose([
            # 步骤1：先把图片缩放到 256x256 像素
            # 为什么？因为原始图片大小不一，先统一缩放到稍大的尺寸
            transforms.Resize((256, 256)),

            # 步骤2：随机裁剪到 224x224 像素
            # 每次随机取图片的一部分，相当于看到了花的不同部位
            # scale=(0.64, 1.0) 表示裁剪面积占原图的 64%~100%
            # ratio=(0.75, 1.33) 表示宽高比在 0.75 到 1.33 之间
            transforms.RandomResizedCrop(
                size=config.IMG_SIZE,       # 裁剪后的目标尺寸 (224, 224)
                scale=(0.64, 1.0),         # 裁剪面积范围
                ratio=(0.75, 1.33)         # 宽高比范围
            ),

            # 步骤3：随机水平翻转（左右翻）- 50% 的概率
            # 想象把花的照片左右镜像，花还是花，但样子不一样了
            transforms.RandomHorizontalFlip(p=0.5),

            # 步骤4：随机垂直翻转（上下翻）- 10% 的概率
            # 花一般不会倒着长，所以概率设低一点
            transforms.RandomVerticalFlip(p=0.1),

            # 步骤5：随机旋转，最多转 45 度
            # 拍照时花可能歪了一点，这样模型就能认出各种角度的花
            transforms.RandomRotation(degrees=45),

            # 步骤6：颜色抖动（让颜色变一变）
            # brightness=0.3：亮度变化 ±30%
            # contrast=0.3：对比度变化 ±30%
            # saturation=0.3：饱和度变化 ±30%（颜色深浅）
            # hue=0.15：色调变化 ±15%（颜色偏移）
            transforms.ColorJitter(
                brightness=0.3,    # 亮度
                contrast=0.3,      # 对比度
                saturation=0.3,    # 饱和度
                hue=0.15           # 色调
            ),

            # 步骤7：随机仿射变换（轻微的平移和缩放）
            # translate=(0.1, 0.1)：水平和垂直方向最多平移 10%
            # scale=(0.95, 1.05)：缩放比例在 95%~105% 之间
            transforms.RandomAffine(
                degrees=0,                  # 不额外旋转（前面已经旋转过了）
                translate=(0.1, 0.1),       # 平移范围
                scale=(0.95, 1.05)          # 缩放范围
            ),

            # 步骤8：转为张量（Tensor）
            # 图片从 PIL Image 格式转为 PyTorch 能处理的张量格式
            # 像素值从 0~255 变成 0.0~1.0
            transforms.ToTensor(),

            # 步骤9：归一化（用 ImageNet 数据集的均值和标准差）
            # 为什么要归一化？因为预训练的 ResNet18 模型就是这样训练的
            # mean 是均值（平均值），std 是标准差（波动大小）
            # 这三个数分别对应 R、G、B 三个颜色通道
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet 数据集的 R、G、B 均值
                std=[0.229, 0.224, 0.225]    # ImageNet 数据集的 R、G、B 标准差
            ),

            # 步骤10：随机擦除（随机遮住图片的一小块）
            # 作用：防止模型过度依赖图片的某个局部特征
            # p=0.2：20% 的概率执行
            # scale=(0.02, 0.1)：擦除面积占图片的 2%~10%
            transforms.RandomErasing(
                p=0.2,              # 执行概率
                scale=(0.02, 0.1),  # 擦除面积范围
                ratio=(0.3, 3.3)    # 擦除区域的宽高比
            ),
        ])
    else:
        # ====== 验证集的预处理流水线（不做数据增强） ======
        # 验证集只做最基本的处理，不加任何"花样"
        # 因为我们要用真实的图片来检验模型效果
        return transforms.Compose([
            # 步骤1：缩放到 256x256
            transforms.Resize((256, 256)),

            # 步骤2：中心裁剪到 224x224
            # 和训练集的"随机裁剪"不同，这里是从正中间裁剪
            transforms.CenterCrop(config.IMG_SIZE),

            # 步骤3：转为张量
            transforms.ToTensor(),

            # 步骤4：归一化（和训练集用同样的参数）
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet 均值
                std=[0.229, 0.224, 0.225]    # ImageNet 标准差
            ),
        ])


# ============================================================
# 创建数据加载器的主函数
# ============================================================
def create_dataloaders():
    """
    创建训练集和验证集的数据加载器（DataLoader）

    工作流程：
      1. 从 flower_photos 文件夹读取所有图片
      2. 按比例随机分成训练集（80%）和验证集（20%）
      3. 分别打包成"批次"（batch），方便模型训练

    返回：
      train_loader: 训练集的数据加载器（用来训练模型）
      val_loader:   验证集的数据加载器（用来检验效果）
      class_names:  类别名列表（['daisy', 'dandelion', ...]）

    什么是 DataLoader？
      把一大堆图片分成一个个小批次（比如每批 32 张），
      这样模型就能一批一批地学习，而不是一次学全部。
    """

    # 设置随机种子，保证每次运行结果一样
    # 为什么要固定随机？因为这样每次划分的训练集和验证集都是一样的，
    # 方便对比不同模型的效果
    generator = torch.Generator().manual_seed(42)

    # ---- 第一步：加载完整数据集 ----
    # ImageFolder 会自动读取文件夹里的图片
    # 它会根据子文件夹的名字来确定图片的类别
    # 比如 flower_photos/daisy/ 里的图片，类别就是 "daisy"

    # 加载训练集（使用训练用的数据增强）
    full_train_dataset = datasets.ImageFolder(
        root=config.DATA_DIR,                    # 数据集根目录
        transform=get_transforms(is_train=True)  # 使用训练集的变换流水线
    )

    # 加载验证集（使用验证集的预处理，不做数据增强）
    full_val_dataset = datasets.ImageFolder(
        root=config.DATA_DIR,                     # 数据集根目录
        transform=get_transforms(is_train=False)  # 使用验证集的变换流水线
    )

    # 获取类别名列表（按字母顺序排列）
    # 例如：['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
    class_names = full_train_dataset.classes

    # ---- 第二步：划分训练集和验证集 ----
    total = len(full_train_dataset)                        # 总图片数量
    val_size = int(total * config.VALIDATION_SPLIT)        # 验证集数量（20%）
    train_size = total - val_size                          # 训练集数量（80%）

    # 生成随机索引，用于划分数据集
    indices = list(range(total))    # [0, 1, 2, ..., total-1]
    random.shuffle(indices)         # 打乱顺序

    # 前 80% 作为训练集，后 20% 作为验证集
    train_indices = indices[:train_size]   # 训练集的索引
    val_indices = indices[train_size:]     # 验证集的索引

    # 创建训练集和验证集的子集
    # SubSet 是从完整数据集中取一部分数据
    train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)

    # ---- 第三步：创建 DataLoader（数据加载器） ----
    # DataLoader 会把数据分成一个个小批次，并在训练时自动打乱顺序

    train_loader = DataLoader(
        train_dataset,                # 训练数据集
        batch_size=config.BATCH_SIZE, # 每批 32 张图片
        shuffle=True,                 # 每个 epoch 都打乱顺序（训练时需要）
        num_workers=0,                # Windows 下设为 0，避免多进程问题
        pin_memory=True               # 加速数据传输到 GPU
    )

    val_loader = DataLoader(
        val_dataset,                  # 验证数据集
        batch_size=config.BATCH_SIZE, # 每批 32 张图片
        shuffle=False,                # 验证时不需要打乱顺序
        num_workers=0,                # Windows 下设为 0
        pin_memory=True               # 加速数据传输到 GPU
    )

    # 返回训练集加载器、验证集加载器、类别名列表
    return train_loader, val_loader, class_names


# ============================================================
# 独立测试（直接运行 data_loader.py 时执行）
# ============================================================
if __name__ == '__main__':
    """
    如果直接运行这个文件（python data_loader.py），会执行下面的代码
    用来测试数据加载是否正常工作
    """
    import torch

    print('=' * 50)
    print('数据加载模块测试')
    print('=' * 50)

    # 创建数据加载器
    train_loader, val_loader, class_names = create_dataloaders()

    # 打印基本信息
    print(f'\n类别: {class_names}')
    print(f'训练集批次数: {len(train_loader)}')
    print(f'验证集批次数: {len(val_loader)}')

    # 查看一个批次的数据形状
    images, labels = next(iter(train_loader))
    print(f'\n图像批次形状: {images.shape}  (批次大小, 通道数, 高度, 宽度)')
    print(f'标签批次形状: {labels.shape}')
    print(f'图像值范围: [{images.min():.3f}, {images.max():.3f}]')
