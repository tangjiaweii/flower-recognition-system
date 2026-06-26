# -*- coding: utf-8 -*-
"""
================================================================================
模型训练脚本 - 让模型学会识别花朵
================================================================================
这个文件是整个项目的核心，负责"训练"模型。

什么是训练？
  训练就像教小朋友认花：
  1. 给模型看一张花的图片（输入）
  2. 模型猜这是什么花（预测）
  3. 告诉模型正确答案（标签）
  4. 模型发现自己猜错了，就调整自己的"大脑"（更新参数）
  5. 重复这个过程几千次，模型就越来越准了

训练过程中的重要概念：
  - Epoch（轮）：把所有训练图片都看一遍，叫做一个 Epoch
  - Batch（批次）：一次送入模型的图片数量（比如 32 张）
  - Loss（损失）：模型猜错的程度，越小越好
  - Accuracy（准确率）：模型猜对的比例，越高越好
  - 学习率：每次调整参数的步子大小

两阶段训练策略：
  阶段1：冻结骨干网络，只训练分类器（快速学会大致分类）
  阶段2：解冻所有层，微调整个网络（精细调整，提升准确率）

为什么用两阶段？
  想象你在学骑自行车：
  阶段1：先学会保持平衡（基础能力）
  阶段2：再学会转弯、加速（高级技巧）
  如果一开始就学所有东西，很容易摔倒（过拟合）
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
import os           # 处理文件路径
import time         # 计时（记录训练用了多长时间）
import copy         # 复制对象（保存最优模型时用）

import matplotlib
matplotlib.use('Agg')  # 设置 matplotlib 为非交互模式（服务器环境也能用）
import matplotlib.pyplot as plt  # 绘图库（画训练曲线）

# 配置中文字体（Windows 下使用微软雅黑）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

import torch                        # PyTorch 深度学习框架
import torch.nn as nn               # 神经网络模块
import torch.optim as optim         # 优化器（用来更新模型参数）
from torch.optim.lr_scheduler import ReduceLROnPlateau  # 学习率调度器

import config                       # 导入配置文件
from data_loader import create_dataloaders  # 导入数据加载函数
from model import FlowerCNN         # 导入模型定义


# ============================================================
# 训练一个 Epoch（轮）
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    训练模型一个 Epoch（把所有训练图片都看一遍）

    参数：
      model:     要训练的模型
      loader:    训练集的数据加载器（提供一批批的图片）
      criterion: 损失函数（衡量模型猜错的程度）
      optimizer: 优化器（决定如何调整模型参数）
      device:    计算设备（CPU 或 GPU）

    返回：
      avg_loss: 这一轮的平均损失（越小越好）
      accuracy: 这一轮的准确率（越高越好）

    训练流程（每一批图片）：
      1. 把图片送入模型，得到预测结果
      2. 用损失函数计算预测结果和正确答案的差距
      3. 用反向传播计算每个参数应该怎么调整
      4. 用优化器更新参数
    """
    # 设置模型为训练模式
    # 训练模式下，Dropout 层会随机关闭神经元
    model.train()

    # 初始化统计变量
    running_loss = 0.0   # 累计损失
    correct = 0          # 猜对的数量
    total = 0            # 总共看过的图片数量

    # 遍历每一批图片
    for images, labels in loader:
        # 把图片和标签送到计算设备（CPU 或 GPU）
        images = images.to(device)
        labels = labels.to(device)

        # ---- 第一步：前向传播（模型"思考"） ----
        # 把图片送入模型，得到预测结果
        outputs = model(images)

        # 计算损失（预测结果和正确答案的差距）
        loss = criterion(outputs, labels)

        # ---- 第二步：反向传播（计算梯度） ----
        # 清零之前的梯度（PyTorch 会累积梯度，所以每次要清零）
        optimizer.zero_grad()

        # 反向传播：计算每个参数的梯度（应该怎么调整）
        loss.backward()

        # ---- 第三步：更新参数 ----
        # 优化器根据梯度更新模型参数
        optimizer.step()

        # ---- 统计训练结果 ----
        # loss.item() 获取损失值（一个数字）
        # images.size(0) 获取这批图片的数量
        running_loss += loss.item() * images.size(0)

        # 获取预测结果（取概率最大的类别）
        _, predicted = torch.max(outputs, 1)

        # 统计正确数量
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # 计算平均损失和准确率
    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ============================================================
# 验证模型
# ============================================================
def validate(model, loader, criterion, device):
    """
    验证模型的效果（不更新参数，只评估）

    参数：
      model:     要验证的模型
      loader:    验证集的数据加载器
      criterion: 损失函数
      device:    计算设备

    返回：
      avg_loss: 平均损失
      accuracy: 准确率

    为什么需要验证集？
      训练集：用来训练模型（模型"看"过这些图片）
      验证集：用来检验效果（模型"没看过"这些图片）
      
      如果训练集准确率高但验证集准确率低，说明模型在"死记硬背"（过拟合）
      我们希望模型在没见过的图片上也能表现好
    """
    # 设置模型为评估模式
    # 评估模式下，Dropout 层不会关闭神经元
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    # torch.no_grad()：不计算梯度（验证时不需要更新参数，节省内存）
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 统计
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ============================================================
# 绘制训练曲线
# ============================================================
def plot_training_curves(history, suffix=''):
    """
    绘制训练过程中的损失和准确率变化曲线

    参数：
      history: 训练历史数据，格式为字典：
        {
          'train_loss': [第1轮损失, 第2轮损失, ...],
          'train_acc': [第1轮准确率, 第2轮准确率, ...],
          'val_loss': [第1轮验证损失, 第2轮验证损失, ...],
          'val_acc': [第1轮验证准确率, 第2轮验证准确率, ...]
        }
      suffix: 文件名后缀（用于区分不同阶段的训练曲线）

    训练曲线的作用：
      - 观察模型是否在学习（损失是否在下降）
      - 观察是否过拟合（训练准确率高但验证准确率低）
      - 观察是否收敛（曲线是否趋于平稳）
    """
    # 创建输出目录
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 创建一个 14x5 英寸的图，包含 2 个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 生成 x 轴数据（epoch 编号，从 1 开始）
    epochs = range(1, len(history['train_loss']) + 1)

    # ---- 子图1：准确率曲线 ----
    ax1.plot(epochs, history['train_acc'], label='训练集准确率', linewidth=2)
    ax1.plot(epochs, history['val_acc'], label='验证集准确率', linewidth=2)
    ax1.set_title('模型准确率变化曲线', fontsize=14)
    ax1.set_xlabel('Epoch（轮）')
    ax1.set_ylabel('准确率')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)  # 添加网格线

    # ---- 子图2：损失曲线 ----
    ax2.plot(epochs, history['train_loss'], label='训练集损失', linewidth=2)
    ax2.plot(epochs, history['val_loss'], label='验证集损失', linewidth=2)
    ax2.set_title('模型损失变化曲线', fontsize=14)
    ax2.set_xlabel('Epoch（轮）')
    ax2.set_ylabel('损失值')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)

    # 保存图片
    plt.tight_layout()
    save_path = os.path.join(config.OUTPUT_DIR, f'training_curves{suffix}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n训练曲线已保存至: {save_path}')


# ============================================================
# 主训练流程
# ============================================================
def train(model=None, train_loader=None, val_loader=None, 
          class_names=None, epochs=None, stage_name="训练"):
    """
    主训练流程（支持两阶段训练）

    参数：
      model: 模型实例（可选，不提供则新建）
      train_loader, val_loader: 数据加载器（可选，不提供则新建）
      class_names: 类别名（可选）
      epochs: 训练轮数（可选，默认使用配置文件中的值）
      stage_name: 阶段名称（用于打印信息）

    返回：
      model: 训练好的模型
      history: 训练历史数据

    训练流程：
      1. 加载数据
      2. 构建模型
      3. 训练循环（每个 epoch 都训练+验证）
      4. 绘制训练曲线
    """
    # 获取计算设备（CPU 或 GPU）
    device = config.DEVICE

    # 如果没有指定训练轮数，使用配置文件中的值
    if epochs is None:
        epochs = config.EPOCHS

    # 打印训练配置信息
    print('=' * 60)
    print(f'       {stage_name} - 花朵识别 CNN 模型 (ResNet18)')
    print('=' * 60)
    print(f'\n[配置信息]')
    print(f'  计算设备:    {device}')
    print(f'  数据集路径:  {config.DATA_DIR}')
    print(f'  图像尺寸:    {config.IMG_SIZE}')
    print(f'  批次大小:    {config.BATCH_SIZE}')
    print(f'  训练轮数:    {epochs}')
    print(f'  初始学习率:  {config.LEARNING_RATE}')
    print(f'  验证集比例:  {config.VALIDATION_SPLIT}')

    # ---- 第一步：加载数据 ----
    if train_loader is None or val_loader is None:
        print(f'\n[1/3] 加载数据...')
        train_loader, val_loader, class_names = create_dataloaders()
        print(f'  类别: {class_names}')
        print(f'  训练集批次数: {len(train_loader)}')
        print(f'  验证集批次数: {len(val_loader)}')

    # ---- 第二步：构建/获取模型 ----
    if model is None:
        print(f'\n[2/3] 构建 CNN 模型 (ResNet18 预训练)...')
        model = FlowerCNN(num_classes=config.NUM_CLASSES, pretrained=True).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'  总参数量: {total_params:,}')
        print(f'  可训练参数量: {trainable_params:,}')

    # 定义损失函数、优化器、学习率调度器

    # 损失函数：交叉熵损失（分类问题的标准损失函数）
    # 它衡量模型预测的概率分布和真实分布的差距
    criterion = nn.CrossEntropyLoss()

    # 优化器：Adam（自适应学习率优化器）
    # 它会自动调整每个参数的学习率
    # filter(lambda p: p.requires_grad, ...) 只优化需要更新的参数
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE
    )

    # 学习率调度器：当验证损失不再下降时，自动降低学习率
    # mode='min'：监控验证损失（越小越好）
    # factor=0.5：学习率乘以 0.5（减半）
    # patience=3：连续 3 轮没有改善才降低学习率
    # min_lr=1e-6：学习率最小值
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )

    # ---- 第三步：训练循环 ----
    print(f'\n[3/3] 开始{stage_name}...')
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # 初始化训练历史记录
    history = {
        'train_loss': [],  # 训练损失列表
        'train_acc': [],   # 训练准确率列表
        'val_loss': [],    # 验证损失列表
        'val_acc': []      # 验证准确率列表
    }

    best_val_acc = 0.0       # 最佳验证准确率
    patience_counter = 0     # 早停计数器
    early_stop_patience = 7  # 早停耐心值（连续 7 轮没有改善就停止）

    start_time = time.time()  # 记录开始时间

    # 开始训练循环
    for epoch in range(epochs):
        # 训练一个 epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 验证
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # 更新学习率
        scheduler.step(val_loss)

        # 打印本轮结果
        current_lr = optimizer.param_groups[0]['lr']
        print(f'  Epoch [{epoch + 1:3d}/{epochs}] '
              f'Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  '
              f'Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  '
              f'LR: {current_lr:.6f}')

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)
            print(f'    -> 最优模型已保存 (val_acc={val_acc:.4f})')
            patience_counter = 0  # 重置早停计数器
        else:
            patience_counter += 1

        # 早停判断：如果连续多轮没有改善，就停止训练
        if patience_counter >= early_stop_patience:
            print(f'\n  验证准确率连续 {early_stop_patience} 轮未提升，触发早停')
            break

    # 计算训练耗时
    elapsed = time.time() - start_time
    print(f'\n{stage_name}耗时: {elapsed:.1f} 秒 ({elapsed / 60:.1f} 分钟)')

    # ---- 第四步：绘制训练曲线 ----
    plot_training_curves(history, suffix=f'_{stage_name}')

    # ---- 第五步：打印最终结果 ----
    print(f'\n[{stage_name}结果]')
    print(f'  最佳验证准确率: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)')
    print(f'  最终验证准确率: {history["val_acc"][-1]:.4f} '
          f'({history["val_acc"][-1] * 100:.2f}%)')

    return model, history


# ============================================================
# 两阶段训练策略
# ============================================================
def two_stage_train():
    """
    两阶段训练策略（推荐使用）

    阶段1：冻结骨干网络，仅训练分类器
      - 目的：快速学会大致分类
      - 训练轮数：10 轮
      - 特点：训练快，不会过拟合

    阶段2：解冻所有层，微调整个网络
      - 目的：精细调整，提升准确率
      - 训练轮数：20 轮
      - 学习率：阶段1的 1/10（更小的步子，更精细的调整）
      - 特点：准确率更高，但需要更多时间

    返回：
      model: 训练好的模型
      full_history: 完整的训练历史
    """
    print('\n' + '=' * 60)
    print('       两阶段训练 (Two-Stage Training)')
    print('=' * 60)

    # ---- 准备数据 ----
    print('\n[准备数据...]')
    train_loader, val_loader, class_names = create_dataloaders()
    print(f'  类别: {class_names}')
    print(f'  训练集批次数: {len(train_loader)}')
    print(f'  验证集批次数: {len(val_loader)}')

    # ---- 构建模型 ----
    print(f'\n[构建模型 (ResNet18 预训练)...]')
    model = FlowerCNN(num_classes=config.NUM_CLASSES, pretrained=True).to(config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  总参数量: {total_params:,}')
    print(f'  可训练参数量: {trainable_params:,}')

    # ========== 阶段1：冻结骨干，训练分类器 ==========
    print('\n' + '=' * 60)
    print('  阶段1：冻结骨干网络，训练分类器')
    print('=' * 60)

    # 冻结骨干网络
    model.freeze_backbone()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  可训练参数量 (阶段1): {trainable_params:,}')

    # 阶段1训练 10 轮
    model, history1 = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=class_names,
        epochs=10,                # 阶段1训练 10 轮
        stage_name="阶段1-特征提取"
    )

    # ========== 阶段2：解冻所有层，微调 ==========
    print('\n' + '=' * 60)
    print('  阶段2：解冻所有层，微调整个网络')
    print('=' * 60)

    # 解冻所有层
    model.unfreeze_all()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  可训练参数量 (阶段2): {trainable_params:,}')

    # 阶段2使用更小的学习率（精细调整）
    original_lr = config.LEARNING_RATE
    config.LEARNING_RATE = original_lr * 0.1  # 微调使用 1/10 学习率

    try:
        # 阶段2训练 20 轮
        model, history2 = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            class_names=class_names,
            epochs=20,                # 阶段2训练 20 轮
            stage_name="阶段2-微调"
        )
    finally:
        # 无论训练是否成功，都恢复原始学习率
        config.LEARNING_RATE = original_lr

    # 保存最终模型
    torch.save(model.state_dict(), config.FINAL_MODEL_PATH)
    print(f'\n最终模型已保存: {config.FINAL_MODEL_PATH}')

    # 合并两个阶段的训练历史
    full_history = {
        'train_loss': history1['train_loss'] + history2['train_loss'],
        'train_acc': history1['train_acc'] + history2['train_acc'],
        'val_loss': history1['val_loss'] + history2['val_loss'],
        'val_acc': history1['val_acc'] + history2['val_acc'],
    }

    # 绘制完整的训练曲线
    plot_training_curves(full_history, suffix='_full')

    # 打印最终结果
    print(f'\n{"=" * 60}')
    print(f'       两阶段训练完成！')
    print(f'{"=" * 60}')
    print(f'  最优模型: {config.BEST_MODEL_PATH}')
    print(f'  最终模型: {config.FINAL_MODEL_PATH}')
    print(f'  训练曲线: {config.OUTPUT_DIR}/training_curves_full.png')

    return model, full_history


# ============================================================
# 主程序入口
# ============================================================
if __name__ == '__main__':
    """
    如果直接运行这个文件（python train.py），会执行下面的代码

    使用方式：
      python train.py              # 标准单阶段训练
      python train.py --two-stage  # 两阶段训练（推荐）
    """
    import sys

    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == '--two-stage':
        # 两阶段训练模式（推荐）
        two_stage_train()
    else:
        # 标准单阶段训练
        train()
