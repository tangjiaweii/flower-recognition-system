# -*- coding: utf-8 -*-
"""
================================================================================
模型预测脚本 - 用训练好的模型识别花朵
================================================================================
这个文件用来对单张图片进行花朵分类预测。

使用方式：
  python predict.py <图片路径>    # 预测指定图片
  python predict.py               # 使用数据集中的样例图片

预测流程：
  1. 加载训练好的模型
  2. 读取并预处理图片
  3. 把图片送入模型，得到预测结果
  4. 显示预测类别和置信度
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
import os               # 处理文件路径
import sys              # 系统相关（获取命令行参数）
import numpy as np      # 数值计算库
import matplotlib
matplotlib.use('Agg')   # 设置 matplotlib 为非交互模式
import matplotlib.pyplot as plt  # 绘图库

# 配置中文字体（Windows 下使用微软雅黑）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
from PIL import Image   # 图片处理库（读取、转换图片）
import torch            # PyTorch 深度学习框架
from torchvision import transforms  # 图像变换工具

import config           # 导入配置文件
from model import FlowerCNN  # 导入模型定义


# ============================================================
# 加载模型函数
# ============================================================
def load_model():
    """
    加载已训练好的模型

    返回：
      model: 已加载权重的模型，设置为评估模式

    模型文件说明：
      - best_model.pth：训练过程中验证准确率最高的模型
      - final_model.pth：两阶段训练完成后的最终模型
      优先加载 best_model.pth（通常效果更好）
    """
    # 创建模型实例（不加载预训练权重，因为我们有自己的训练好的权重）
    model = FlowerCNN(num_classes=config.NUM_CLASSES)
    model = model.to(config.DEVICE)

    # 确定加载哪个模型文件
    if os.path.exists(config.BEST_MODEL_PATH):
        model_path = config.BEST_MODEL_PATH
    elif os.path.exists(config.FINAL_MODEL_PATH):
        model_path = config.FINAL_MODEL_PATH
    else:
        # 如果两个模型文件都不存在，报错
        raise FileNotFoundError(
            f'未找到模型文件！请先运行 python train.py 训练模型。\n'
            f'期望路径: {config.BEST_MODEL_PATH}'
        )

    # 加载模型权重
    # weights_only=True：只加载权重，不加载其他信息（更安全）
    print(f'加载模型: {model_path}')
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE, weights_only=True))

    # 设置为评估模式（关闭 Dropout）
    model.eval()

    return model


# ============================================================
# 图片预处理函数
# ============================================================
def preprocess_image(image_path):
    """
    对图片进行预处理，使其符合模型输入要求

    参数：
      image_path: 图片文件的路径

    返回：
      tensor: 预处理后的张量，形状为 (1, 3, 224, 224)
              1 = 批次大小（一次处理一张图片）
              3 = RGB 三个颜色通道
              224, 224 = 图片的高度和宽度
      img_pil: 原始的 PIL Image 对象（用于显示原图）
    """
    # 读取图片
    img_pil = Image.open(image_path)

    # 确保图片是 RGB 格式（有些图片可能是灰度图或 RGBA 格式）
    if img_pil.mode != 'RGB':
        img_pil = img_pil.convert('RGB')

    # 定义预处理流水线（和验证集的预处理一样）
    transform = transforms.Compose([
        transforms.Resize(config.IMG_SIZE),  # 缩放到 224x224
        transforms.ToTensor(),               # 转为张量
        transforms.Normalize(                 # 归一化
            mean=[0.485, 0.456, 0.406],       # ImageNet 均值
            std=[0.229, 0.224, 0.225]         # ImageNet 标准差
        ),
    ])

    # 应用预处理，并增加一个维度（batch 维度）
    # unsqueeze(0) 把 (3, 224, 224) 变成 (1, 3, 224, 224)
    tensor = transform(img_pil).unsqueeze(0)

    return tensor, img_pil


# ============================================================
# 预测函数
# ============================================================
def predict(image_path, save_result=True):
    """
    对单张图片进行花朵分类预测

    参数：
      image_path:    图片文件的路径
      save_result:   是否保存可视化结果图片

    返回：
      predicted_class: 预测的类别英文名（如 'roses'）
      predicted_cn:    预测的类别中文名（如 '玫瑰'）
      confidence:      置信度（0~1 之间，越高越确定）
      probabilities:   各类别的概率数组
    """
    # 加载模型
    model = load_model()

    # 预处理图片
    tensor, img_pil = preprocess_image(image_path)
    tensor = tensor.to(config.DEVICE)

    # 进行预测
    # torch.no_grad()：不计算梯度（预测时不需要）
    with torch.no_grad():
        outputs = model(tensor)                          # 模型输出原始得分
        probabilities = torch.softmax(outputs, dim=1)    # 转为概率（和为 1）
        probabilities = probabilities.cpu().numpy()[0]   # 转为 numpy 数组

    # 获取预测结果
    predicted_index = np.argmax(probabilities)           # 概率最大的类别索引
    confidence = probabilities[predicted_index]          # 最大概率（置信度）
    predicted_class = config.CLASS_NAMES[predicted_index]  # 类别英文名
    predicted_cn = config.CLASS_NAMES_CN.get(predicted_class, predicted_class)  # 类别中文名

    # 打印预测结果
    print('\n' + '=' * 50)
    print('       花朵识别预测结果')
    print('=' * 50)
    print(f'  输入图片:    {image_path}')
    print(f'  预测类别:    {predicted_class} ({predicted_cn})')
    print(f'  置信度:      {confidence:.4f} ({confidence * 100:.2f}%)')
    print(f'\n  各类别概率:')

    # 按概率从高到低排序，打印各类别的概率
    sorted_indices = np.argsort(probabilities)[::-1]  # 从大到小排序
    for i, idx in enumerate(sorted_indices):
        name = config.CLASS_NAMES[idx]
        name_cn = config.CLASS_NAMES_CN.get(name, name)
        prob = probabilities[idx]
        bar = '#' * int(prob * 30)  # 用 # 号画一个简单的柱状图
        marker = ' <-- 预测' if idx == predicted_index else ''
        print(f'    {i + 1}. {name:12s} ({name_cn:4s}): {prob:.4f} {bar}{marker}')

    print('=' * 50)

    # 保存可视化结果
    if save_result:
        save_prediction_image(img_pil, predicted_class, predicted_cn, confidence, probabilities)

    return predicted_class, predicted_cn, confidence, probabilities


# ============================================================
# 保存预测结果图片
# ============================================================
def save_prediction_image(img_pil, predicted_class, predicted_cn, confidence, probabilities):
    """
    保存预测结果的可视化图片

    参数：
      img_pil: 原始图片
      predicted_class: 预测类别英文名
      predicted_cn: 预测类别中文名
      confidence: 置信度
      probabilities: 各类别概率
    """
    # 创建输出目录
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 创建一个 12x5 英寸的图，包含 2 个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 子图1：显示原图和预测结果
    ax1.imshow(img_pil)
    ax1.set_title(f'预测: {predicted_cn}\n置信度: {confidence:.2%}',
                  fontsize=14, fontweight='bold')
    ax1.axis('off')  # 不显示坐标轴

    # 子图2：显示各类别的概率柱状图
    # 预测的类别用蓝色，其他用红色
    colors = ['#ff9999' if i != config.CLASS_NAMES.index(predicted_class)
              else '#66b3ff' for i in range(config.NUM_CLASSES)]
    cn_labels = [config.CLASS_NAMES_CN.get(n, n) for n in config.CLASS_NAMES]
    bars = ax2.barh(cn_labels, probabilities, color=colors)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel('概率')
    ax2.set_title('各类别概率', fontsize=14)

    # 在柱状图上显示概率值
    for bar, prob in zip(bars, probabilities):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{prob:.3f}', va='center', fontsize=10)

    # 保存图片
    plt.tight_layout()
    save_path = os.path.join(config.OUTPUT_DIR, 'prediction_result.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n  预测结果图已保存至: {save_path}')


# ============================================================
# 主程序入口
# ============================================================
if __name__ == '__main__':
    """
    如果直接运行这个文件（python predict.py），会执行下面的代码

    使用方式：
      python predict.py <图片路径>    # 预测指定图片
      python predict.py               # 使用数据集中的样例图片
    """
    # 获取图片路径
    if len(sys.argv) > 1:
        # 如果命令行指定了图片路径，使用指定的路径
        image_path = sys.argv[1]
    else:
        # 如果没有指定，使用数据集中的样例图片
        sample_dir = os.path.join(config.DATA_DIR, 'roses')
        if os.path.exists(sample_dir):
            samples = [f for f in os.listdir(sample_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if samples:
                image_path = os.path.join(sample_dir, samples[0])
                print(f'未指定图片，使用样例: {image_path}')
            else:
                print('错误: 数据集中未找到图片')
                sys.exit(1)
        else:
            print(f'错误: 数据目录不存在: {config.DATA_DIR}')
            print('用法: python predict.py <图片路径>')
            sys.exit(1)

    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f'错误: 图片不存在: {image_path}')
        sys.exit(1)

    # 进行预测
    predict(image_path)
