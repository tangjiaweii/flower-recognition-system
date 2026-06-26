# -*- coding: utf-8 -*-
"""
================================================================================
一键运行脚本 - 花朵识别系统的主入口
================================================================================
这个文件是整个项目的"总指挥"，负责：
  1. 检查 Python 依赖包是否安装
  2. 检查数据集是否存在
  3. 自动训练模型（如果模型不存在）
  4. 运行预测演示

使用方式：
  python run.py              # 一键运行（检查+训练+演示）
  python run.py --train      # 强制重新训练模型
  python run.py --predict <图片路径>  # 预测指定图片
  python run.py --no-train   # 跳过训练（需已有模型）
  python run.py --web        # 启动网页版
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
import os               # 处理文件路径
import sys              # 系统相关
import argparse         # 命令行参数解析
import subprocess       # 运行外部命令（如 pip install）

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config           # 导入配置文件


# ============================================================
# 检查依赖包
# ============================================================
def check_dependencies():
    """
    检查必要的 Python 包是否已安装

    返回：
      True: 所有依赖都满足
      False: 有缺失的依赖

    需要的包：
      - torch: PyTorch 深度学习框架
      - torchvision: 图像处理工具
      - numpy: 数值计算库
      - matplotlib: 绘图库
      - Pillow: 图片处理库
      - flask: 网页框架
    """
    print('=' * 60)
    print('  步骤1: 检查依赖包')
    print('=' * 60)

    # 定义需要检查的包（导入名, pip 安装名）
    required_packages = [
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('numpy', 'numpy'),
        ('matplotlib', 'matplotlib'),
        ('PIL', 'Pillow'),
        ('flask', 'flask'),
    ]

    # 检查每个包是否可以导入
    missing = []
    for import_name, pip_name in required_packages:
        try:
            __import__(import_name)
            print(f'  [OK] {import_name:15s} - 已安装')
        except ImportError:
            print(f'  [X]  {import_name:15s} - 未安装')
            missing.append(pip_name)

    # 如果有缺失的包，尝试自动安装
    if missing:
        print(f'\n缺少依赖包: {", ".join(missing)}')
        print(f'正在尝试安装...')
        try:
            # 使用 pip 安装缺失的包（使用 py -m pip 确保兼容性）
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install'] + missing,
                stdout=subprocess.DEVNULL  # 隐藏安装输出
            )
            print('依赖安装成功！')
        except Exception as e:
            print(f'自动安装失败，请手动运行: py -m pip install {" ".join(missing)}')
            return False
    else:
        print('所有依赖已满足！')

    return True


# ============================================================
# 检查数据集
# ============================================================
def check_dataset():
    """
    检查数据集是否存在且完整

    返回：
      True: 数据集存在且完整
      False: 数据集不存在或不完整

    数据集要求：
      flower_photos/ 文件夹下应该有 5 个子文件夹：
      - daisy/（雏菊）
      - dandelion/（蒲公英）
      - roses/（玫瑰）
      - sunflowers/（向日葵）
      - tulips/（郁金香）
    """
    print('\n' + '=' * 60)
    print('  步骤2: 检查数据集')
    print('=' * 60)

    # 检查数据集目录是否存在
    if not os.path.exists(config.DATA_DIR):
        print(f'错误: 数据集目录不存在: {config.DATA_DIR}')
        print('请确保 flower_photos 文件夹存在')
        return False

    # 检查每个类别文件夹是否存在
    expected_classes = config.CLASS_NAMES
    missing_classes = []
    for cls in expected_classes:
        cls_dir = os.path.join(config.DATA_DIR, cls)
        if not os.path.exists(cls_dir):
            missing_classes.append(cls)
        else:
            # 统计每个类别有多少张图片
            count = len([f for f in os.listdir(cls_dir)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f'  [OK] {cls:12s}: {count:>5d} 张图片')

    # 如果有缺失的类别
    if missing_classes:
        print(f'\n警告: 缺少类别文件夹: {missing_classes}')
        return False

    print('数据集检查通过！')
    return True


# ============================================================
# 检查模型文件
# ============================================================
def check_model():
    """
    检查训练好的模型文件是否存在

    返回：
      True: 找到模型文件
      False: 没有模型文件
    """
    if os.path.exists(config.BEST_MODEL_PATH):
        print(f'  [OK] 找到已有模型: {config.BEST_MODEL_PATH}')
        return True
    elif os.path.exists(config.FINAL_MODEL_PATH):
        print(f'  [OK] 找到已有模型: {config.FINAL_MODEL_PATH}')
        return True
    else:
        print(f'  [X]  未找到模型文件')
        return False


# ============================================================
# 训练模型
# ============================================================
def train_model():
    """
    训练模型

    返回：
      True: 训练成功
      False: 训练失败
    """
    print('\n' + '=' * 60)
    print('  步骤3: 训练模型')
    print('=' * 60)

    try:
        # 导入训练函数并执行两阶段训练
        from train import two_stage_train
        model, history = two_stage_train()
        print('\n训练完成！')
        return True
    except Exception as e:
        print(f'训练失败: {e}')
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# 运行预测演示
# ============================================================
def run_prediction(image_path=None):
    """
    运行预测演示

    参数：
      image_path: 图片路径（可选，不提供则使用数据集中的样例）

    返回：
      True: 预测成功
      False: 预测失败
    """
    print('\n' + '=' * 60)
    print('  步骤4: 预测演示')
    print('=' * 60)

    try:
        from predict import predict

        # 如果未指定图片，使用数据集中的样例
        if image_path is None:
            for cls in config.CLASS_NAMES:
                cls_dir = os.path.join(config.DATA_DIR, cls)
                if os.path.exists(cls_dir):
                    images = [f for f in os.listdir(cls_dir)
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if images:
                        image_path = os.path.join(cls_dir, images[0])
                        print(f'使用样例图片: {image_path}')
                        break

        # 检查图片是否存在
        if image_path is None or not os.path.exists(image_path):
            print('错误: 未找到可用的测试图片')
            return False

        # 运行预测
        predict(image_path)
        return True

    except Exception as e:
        print(f'预测失败: {e}')
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# 启动网页版
# ============================================================
def run_web():
    """
    启动网页版花朵识别系统

    返回：
      True: 启动成功
      False: 启动失败
    """
    print('\n' + '=' * 60)
    print('  启动网页版')
    print('=' * 60)

    try:
        # 导入并运行 Flask 应用
        import app
        print('网页服务器启动中...')
        print('请在浏览器中访问: http://127.0.0.1:5000')
        app.app.run(port=5000, debug=False)
        return True
    except Exception as e:
        print(f'启动失败: {e}')
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# 主函数
# ============================================================
def main():
    """
    主函数：程序的入口点

    处理流程：
      1. 解析命令行参数
      2. 检查依赖包
      3. 检查数据集
      4. 训练模型（如果需要）
      5. 运行预测演示
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='花朵识别系统 - 一键运行')
    parser.add_argument('--train', action='store_true', help='强制重新训练模型')
    parser.add_argument('--predict', type=str, metavar='IMAGE', help='预测指定图片')
    parser.add_argument('--no-train', action='store_true', help='跳过训练（需已有模型）')
    parser.add_argument('--web', action='store_true', help='启动网页版')
    args = parser.parse_args()

    # 打印欢迎信息
    print('\n' + '=' * 60)
    print('      花朵识别 CNN 系统 (一键运行)')
    print('=' * 60)

    # 步骤1: 检查依赖
    if not check_dependencies():
        sys.exit(1)

    # 步骤2: 检查数据集
    if not check_dataset():
        sys.exit(1)

    # 如果指定了 --web 参数，直接启动网页版
    if args.web:
        run_web()
        return

    # 步骤3: 训练模型
    if args.no_train:
        # 跳过训练
        print('\n跳过训练（--no-train 参数）')
        if not check_model():
            print('错误: 没有可用的模型文件，无法继续')
            sys.exit(1)
    elif args.train or not check_model():
        # 需要训练（强制训练 或 模型不存在）
        if not train_model():
            sys.exit(1)
    else:
        # 模型已存在，跳过训练
        print('\n模型已存在，跳过训练（使用 --train 强制重新训练）')

    # 步骤4: 预测演示
    if args.predict:
        # 预测指定图片
        if not os.path.exists(args.predict):
            print(f'错误: 图片不存在: {args.predict}')
            sys.exit(1)
        run_prediction(args.predict)
    else:
        # 使用样例图片预测
        run_prediction()

    # 打印完成信息
    print('\n' + '=' * 60)
    print('      运行完成！')
    print('=' * 60)
    print(f'  - 模型文件: {config.BEST_MODEL_PATH}')
    print(f'  - 输出目录: {config.OUTPUT_DIR}')
    print(f'  - 训练曲线: {config.OUTPUT_DIR}/training_curves_full.png')
    print(f'  - 预测结果: {config.OUTPUT_DIR}/prediction_result.png')
    print('\n使用以下命令预测新图片:')
    print(f'  python predict.py <图片路径>')
    print('\n启动网页版:')
    print(f'  python run.py --web')


# ============================================================
# 主程序入口
# ============================================================
if __name__ == '__main__':
    main()
