# -*- coding: utf-8 -*-
"""
工具函数模块 (PyTorch 版)
提供数据集统计、可视化等辅助功能
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 配置中文字体（Windows 下使用微软雅黑）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import config


def dataset_summary():
    """统计数据集各类别图片数量"""
    print('=' * 50)
    print('       数据集统计')
    print('=' * 50)

    class_counts = {}
    total = 0

    for class_name in sorted(os.listdir(config.DATA_DIR)):
        class_dir = os.path.join(config.DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        count = len([
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))
        ])
        class_counts[class_name] = count
        total += count
        cn = config.CLASS_NAMES_CN.get(class_name, class_name)
        print(f'  {class_name:12s} ({cn:4s}): {count:>5d} 张')

    print(f'  {"":12s} {"":5s}  -----')
    print(f'  {"Total":14s}: {total:>5d} 张')
    print('=' * 50)
    return class_counts


def plot_class_distribution():
    """绘制类别分布柱状图"""
    class_counts = dataset_summary()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    names = list(class_counts.keys())
    counts = list(class_counts.values())
    cn_labels = [config.CLASS_NAMES_CN.get(n, n) for n in names]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

    plt.figure(figsize=(10, 6))
    bars = plt.bar(cn_labels, counts, color=colors, edgecolor='black', linewidth=0.5)
    plt.title('Flower Dataset Distribution', fontsize=16)
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.grid(axis='y', alpha=0.3)

    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                 str(count), ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(config.OUTPUT_DIR, 'class_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'类别分布图已保存至: {save_path}')


def show_sample_images(num_per_class=3):
    """从每个类别随机展示若干张图片"""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(
        config.NUM_CLASSES, num_per_class,
        figsize=(num_per_class * 3, config.NUM_CLASSES * 3)
    )

    import random
    for row, class_name in enumerate(config.CLASS_NAMES):
        class_dir = os.path.join(config.DATA_DIR, class_name)
        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        selected = random.sample(images, min(num_per_class, len(images)))

        for col, img_name in enumerate(selected):
            img_path = os.path.join(class_dir, img_name)
            img = plt.imread(img_path)
            cn = config.CLASS_NAMES_CN.get(class_name, class_name)

            ax = axes[row, col] if config.NUM_CLASSES > 1 else axes[col]
            ax.imshow(img)
            ax.set_title(cn if col == 0 else '', fontsize=11)
            ax.axis('off')

    plt.suptitle('Sample Images', fontsize=16, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(config.OUTPUT_DIR, 'sample_images.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'样例图片已保存至: {save_path}')


if __name__ == '__main__':
    dataset_summary()
    plot_class_distribution()
    show_sample_images()
    print('\nDone!')
