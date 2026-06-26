# -*- coding: utf-8 -*-
"""
================================================================================
CNN 模型定义模块 - 定义神经网络的结构
================================================================================
这个文件定义了花朵识别用的神经网络模型。

什么是神经网络？
  想象你的大脑识别一朵花的过程：
  1. 眼睛看到花 → 感知边缘、颜色（低级特征）
  2. 大脑组合这些特征 → 识别出花瓣、花蕊（中级特征）
  3. 再组合 → 认出这是一朵玫瑰（高级特征）
  
  神经网络模仿了这个过程，用很多层"神经元"一层层提取特征。

什么是迁移学习？
  想象你已经会认猫和狗了，现在要学认花。
  你不需要从零开始学，因为你已经会识别边缘、颜色、形状等基本特征了。
  迁移学习就是借用别人已经训练好的模型（ResNet18），
  它在 ImageNet 数据集（1400万张图片）上学会了识别各种物体，
  我们只需要"微调"一下，让它学会认花就行了。

为什么用 ResNet18？
  - ResNet18 是一个经典的图像识别模型，在 ImageNet 比赛中表现优秀
  - 18 层深度，不会太深（太慢）也不会太浅（效果差）
  - 有"残差连接"，解决了深层网络训练困难的问题
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
import torch                            # PyTorch 深度学习框架
import torch.nn as nn                   # 神经网络模块（层、激活函数、损失函数等）
import torchvision.models as models     # 预训练模型库（ResNet、VGG 等）
from torchvision.models import ResNet18_Weights  # ResNet18 的预训练权重
import config                           # 导入配置文件


# ============================================================
# 定义花朵识别 CNN 模型类
# ============================================================
class FlowerCNN(nn.Module):
    """
    花朵识别卷积神经网络（基于预训练 ResNet18）

    模型结构：
      输入图片 (224x224x3)
          ↓
      ResNet18 骨干网络（提取特征）
          ↓
      全连接层（分类器）：512 → 256 → 5
          ↓
      输出：5 个类别的概率

    参数：
      num_classes: 类别数量（默认 5，对应 5 种花）
      pretrained: 是否使用预训练权重（推荐 True）
    """

    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=True):
        """
        初始化模型

        参数：
          num_classes: 要识别的花的种类数（默认 5）
          pretrained: 是否加载预训练权重（True = 使用 ImageNet 预训练）
        """
        # 调用父类 nn.Module 的初始化方法（必须调用）
        super(FlowerCNN, self).__init__()

        # ---- 加载预训练的 ResNet18 模型 ----
        if pretrained:
            # 使用 ImageNet 预训练权重
            # ResNet18_Weights.IMAGENET1K_V1 是在 ImageNet 数据集上训练好的权重
            weights = ResNet18_Weights.IMAGENET1K_V1
            self.backbone = models.resnet18(weights=weights)
            print('[模型] 加载 ResNet18 预训练权重')
        else:
            # 不使用预训练权重（从零开始训练，需要更多数据和时间）
            self.backbone = models.resnet18(weights=None)
            print('[模型] 使用随机初始化的 ResNet18')

        # ---- 替换最后的全连接层（分类器） ----
        # ResNet18 原本是用于 ImageNet 的 1000 类分类
        # 我们只需要分类 5 种花，所以要替换最后的分类层

        # 获取原模型最后一层的输入特征数（ResNet18 是 512）
        in_features = self.backbone.fc.in_features

        # 用新的分类器替换原来的全连接层
        # nn.Sequential 让多个层按顺序执行
        self.backbone.fc = nn.Sequential(
            # Dropout 层：训练时随机"关闭" 50% 的神经元
            # 作用：防止过拟合（死记硬背）
            # 想象考试时不能带课本，学生必须真正理解知识
            nn.Dropout(0.5),

            # 全连接层 1：512 个输入 → 256 个输出
            nn.Linear(in_features, 256),

            # ReLU 激活函数：把负数变成 0，正数不变
            # 作用：引入非线性，让模型能学习更复杂的规律
            nn.ReLU(inplace=True),

            # 又一个 Dropout：这次关闭 30% 的神经元
            nn.Dropout(0.3),

            # 全连接层 2：256 个输入 → 5 个输出（对应 5 种花）
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        """
        前向传播（模型的"思考"过程）

        参数：
          x: 输入的图片张量，形状为 (batch_size, 3, 224, 224)
             batch_size: 一批有多少张图片
             3: RGB 三个颜色通道
             224, 224: 图片的高度和宽度

        返回：
          logits: 模型的原始输出，形状为 (batch_size, 5)
                  每个数字代表对应类别的"得分"，越大表示越可能是该类别
        """
        # 直接调用 ResNet18 的前向传播
        # ResNet18 内部会经过很多卷积层、池化层，最后输出分类结果
        return self.backbone(x)

    def freeze_backbone(self):
        """
        冻结骨干网络的参数（阶段1训练用）

        什么是"冻结"？
          冻结 = 参数不会被更新 = 这些层不会学习
          就像你已经会认字了，不需要重新学认字，只需要学认花。

        为什么要冻结？
          1. 骨干网络已经在 ImageNet 上训练得很好了，不需要大改
          2. 只训练分类器，可以快速收敛（学得快）
          3. 防止在小数据集上过拟合
        """
        # 冻结骨干网络的所有参数
        for param in self.backbone.parameters():
            param.requires_grad = False  # 不计算梯度 = 不更新 = 不学习

        # 但是解冻最后的 layer4 和分类器
        # 因为我们需要微调高层特征来适应花朵识别
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True   # 解冻 = 可以学习

        for param in self.backbone.fc.parameters():
            param.requires_grad = True   # 分类器必须可以学习

    def unfreeze_all(self):
        """
        解冻所有参数（阶段2训练用）

        什么时候解冻？
          在阶段1训练完成后，解冻所有层进行微调
          这时候模型已经大致学会了认花，可以精细调整所有层
        """
        for param in self.backbone.parameters():
            param.requires_grad = True  # 解冻 = 可以学习


# ============================================================
# 独立测试（直接运行 model.py 时执行）
# ============================================================
if __name__ == '__main__':
    """
    如果直接运行这个文件（python model.py），会执行下面的代码
    用来测试模型是否正常工作
    """
    print('=' * 50)
    print('CNN 模型结构测试 - ResNet18 预训练')
    print('=' * 50)

    # 创建模型实例
    model = FlowerCNN(num_classes=config.NUM_CLASSES, pretrained=True)

    # 打印模型结构（会显示所有的层）
    print(f'\n模型结构:\n{model}')

    # 测试前向传播（用随机数据模拟一张图片）
    # torch.randn 生成随机张量，形状为 (2, 3, 150, 150)
    # 2 = 批次大小（2张图片），3 = RGB通道，150x150 = 图片尺寸
    dummy_input = torch.randn(2, 3, 150, 150)
    output = model(dummy_input)

    print(f'\n输入形状: {dummy_input.shape}')
    print(f'输出形状: {output.shape}')

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n总参数量: {total_params:,}')
    print(f'可训练参数量: {trainable_params:,}')
