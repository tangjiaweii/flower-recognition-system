# -*- coding: utf-8 -*-
"""
================================================================================
Flask 网页应用 - 花朵识别网页版
================================================================================
这个文件创建一个网页界面，让用户可以通过浏览器上传花朵图片进行识别。

什么是 Flask？
  Flask 是一个轻量级的 Python 网页框架
  它可以把 Python 代码变成一个网站

网页版使用流程：
  1. 运行这个文件（python app.py）
  2. 浏览器自动打开 http://127.0.0.1:5000
  3. 上传花朵图片
  4. 点击"识别"按钮
  5. 查看识别结果

技术架构：
  前端（HTML/CSS/JavaScript）：显示网页、上传图片、显示结果
  后端（Python/Flask）：接收图片、调用模型预测、返回结果
================================================================================
"""

# ============================================================
# 导入需要的库
# ============================================================
from flask import Flask, render_template, request, jsonify  # Flask 相关
import os               # 处理文件路径
import sys              # 系统相关
import webbrowser       # 自动打开浏览器
import torch            # PyTorch
from torchvision import transforms  # 图像变换
from PIL import Image   # 图片处理
import config           # 配置文件
from model import FlowerCNN  # 模型定义
from predict import save_prediction_image  # 预测结果图片生成

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# 创建 Flask 应用
# ============================================================
app = Flask(__name__)

# 设置上传文件的保存目录
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 全局变量：缓存加载好的模型（避免每次都重新加载）
_model = None


# ============================================================
# 获取模型函数（懒加载）
# ============================================================
def get_model():
    """
    获取模型实例（懒加载模式）

    什么是"懒加载"？
      不是一开始就加载模型，而是第一次需要的时候才加载
      然后把加载好的模型缓存起来，下次直接用
      这样启动更快，而且只加载一次

    返回：
      model: 已加载权重的模型
    """
    global _model  # 使用全局变量

    # 如果模型还没有加载，就加载一次
    if _model is None:
        # 创建模型实例
        _model = FlowerCNN(num_classes=config.NUM_CLASSES)

        # 加载训练好的权重
        if os.path.exists(config.BEST_MODEL_PATH):
            _model.load_state_dict(
                torch.load(config.BEST_MODEL_PATH, map_location='cpu', weights_only=True)
            )
        elif os.path.exists(config.FINAL_MODEL_PATH):
            _model.load_state_dict(
                torch.load(config.FINAL_MODEL_PATH, map_location='cpu', weights_only=True)
            )
        else:
            # 如果没有模型文件，报错
            raise FileNotFoundError("未找到模型，请先运行 run.py 训练")

        # 设置为评估模式
        _model.eval()

    return _model


# ============================================================
# 图片预处理函数
# ============================================================
def preprocess_image(image_path):
    """
    对上传的图片进行预处理

    参数：
      image_path: 图片文件的路径

    返回：
      tensor: 预处理后的张量，形状为 (1, 3, 224, 224)
    """
    # 定义预处理流水线
    transform = transforms.Compose([
        transforms.Resize(config.IMG_SIZE),  # 缩放到 224x224
        transforms.ToTensor(),               # 转为张量
        transforms.Normalize(                 # 归一化
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # 读取并预处理图片
    img = Image.open(image_path).convert('RGB')

    # 应用预处理，并增加 batch 维度
    return transform(img).unsqueeze(0)


# ============================================================
# 网页路由定义
# ============================================================

@app.route('/')
def index():
    """
    首页路由：显示上传图片的网页

    当用户访问 http://127.0.0.1:5000/ 时，会显示 templates/index.html
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    预测路由：接收上传的图片并返回预测结果

    请求方式：POST
    请求参数：file（上传的图片文件）
    返回格式：JSON
    {
      "class": "玫瑰",           # 预测类别（中文）
      "class_en": "roses",       # 预测类别（英文）
      "confidence": 95.23,       # 置信度（百分比）
      "all_probs": {             # 各类别概率
        "玫瑰": 95.23,
        "雏菊": 2.15,
        ...
      }
    }
    """
    # 检查是否上传了文件
    if 'file' not in request.files:
        return jsonify({'error': '未上传文件'}), 400

    file = request.files['file']

    # 检查文件名是否为空
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400

    # 保存上传的文件到临时目录
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(temp_path)

    try:
        # 获取模型
        model = get_model()

        # 预处理图片
        img_tensor = preprocess_image(temp_path)

        # 进行预测
        with torch.no_grad():
            outputs = model(img_tensor)                           # 模型输出
            probs = torch.nn.functional.softmax(outputs, dim=1)   # 转为概率
            probs = probs[0]                                      # 取第一张图片
            conf, pred = torch.max(probs, 0)                      # 获取最大概率和对应类别

        # 获取预测结果
        idx = pred.item()
        class_en = config.CLASS_NAMES[idx]                        # 英文类别名
        class_cn = config.CLASS_NAMES_CN.get(class_en, class_en)  # 中文类别名

        # 获取所有类别的概率
        all_probs = {}
        probabilities = []  # 保存概率列表，用于生成图片
        for i, p in enumerate(probs):
            en = config.CLASS_NAMES[i]
            cn = config.CLASS_NAMES_CN.get(en, en)
            prob_val = p.item()
            probabilities.append(prob_val)
            all_probs[cn] = round(prob_val * 100, 2)

        # 生成预测结果图片并保存到 outputs/
        try:
            img_pil = Image.open(temp_path).convert('RGB')
            save_prediction_image(img_pil, class_en, class_cn, conf.item(), probabilities)
        except Exception as img_err:
            print(f'保存预测图片失败: {img_err}')

        # 返回 JSON 结果
        return jsonify({
            'class': class_cn,                          # 预测类别（中文）
            'class_en': class_en,                       # 预测类别（英文）
            'confidence': round(conf.item() * 100, 2),  # 置信度
            'all_probs': all_probs                      # 各类别概率
        })

    except Exception as e:
        # 如果出错，返回错误信息
        return jsonify({'error': str(e)}), 500

    finally:
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================================
# 主程序入口
# ============================================================
if __name__ == '__main__':
    """
    启动 Flask 网页服务器

    启动后会：
    1. 在 5000 端口启动服务器
    2. 自动打开浏览器访问 http://127.0.0.1:5000
    """
    import threading
    import time

    # 定义一个函数，在 2 秒后自动打开浏览器
    def open_browser():
        time.sleep(2)  # 等待服务器启动
        webbrowser.open('http://127.0.0.1:5000')

    # 在新线程中打开浏览器（不阻塞服务器启动）
    threading.Thread(target=open_browser).start()

    # 启动 Flask 服务器
    # port=5000：在 5000 端口监听
    # debug=False：关闭调试模式（生产环境）
    app.run(port=5000, debug=False)
