from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import torch
import cv2
import numpy as np
import os
import uuid
import webbrowser
import threading
import functools
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image
import traceback

app = Flask(__name__)

# ================= 配置部分 =================
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
ALLOWED_MODEL_EXTENSIONS = {'pt', 'pth'}
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model_cache = {}

# ================= HTML 模板 =================
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>YOLOv8 目标检测</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .drag-over { border-color: #3b82f6 !important; background-color: #eff6ff !important; }
        .loading-spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #3b82f6;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
    </style>
</head>
<body class="bg-gray-50 min-h-screen">
    <div class="container mx-auto px-4 py-8 max-w-6xl">
        <div class="text-center mb-8">
            <h1 class="text-4xl font-bold text-gray-800 mb-2">🎯 YOLOv8 目标检测</h1>
            <p class="text-gray-600">上传您的 best.pt 模型文件，对图片进行目标检测</p>
        </div>

        <!-- 服务器状态 -->
        <div id="serverStatus" class="mb-6 p-4 rounded-lg text-center">
            <div class="loading-spinner mx-auto mb-2"></div>
            <p class="text-gray-600">正在连接服务器...</p>
        </div>

        <!-- 模型上传 -->
        <div id="modelSection" class="bg-white rounded-xl shadow-lg p-6 mb-6 hidden">
            <h2 class="text-xl font-semibold text-gray-700 mb-4">📦 步骤 1: 上传模型文件</h2>
            <div id="modelDropZone" class="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center transition-all">
                <input type="file" id="modelInput" accept=".pt,.pth" class="hidden">
                <div id="modelUploadContent">
                    <svg class="w-16 h-16 mx-auto text-gray-400 mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path>
                    </svg>
                    <p class="text-gray-600">拖拽模型文件到此处，或 <span class="text-blue-500 cursor-pointer" onclick="document.getElementById('modelInput').click()">点击选择</span></p>
                    <p class="text-sm text-gray-400 mt-1">支持 .pt, .pth 格式</p>
                </div>
                <div id="modelInfo" class="hidden">
                    <div class="text-green-600 font-medium" id="modelFileName"></div>
                    <div class="mt-2 text-sm text-gray-500" id="modelClasses"></div>
                    <button onclick="clearModel()" class="mt-3 text-sm text-red-500">移除文件</button>
                </div>
            </div>
            <div id="modelLoading" class="hidden mt-4 text-center">
                <div class="loading-spinner mx-auto mb-2"></div>
                <span class="text-gray-600">正在加载模型...</span>
            </div>
        </div>

        <!-- 图片上传 -->
        <div id="imageSection" class="bg-white rounded-xl shadow-lg p-6 mb-6 hidden">
            <h2 class="text-xl font-semibold text-gray-700 mb-4">🖼️ 步骤 2: 上传待检测图片</h2>
            <div id="imageDropZone" class="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center transition-all">
                <input type="file" id="imageInput" accept="image/*" class="hidden">
                <div id="imageUploadContent">
                    <svg class="w-16 h-16 mx-auto text-gray-400 mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"></path>
                    </svg>
                    <p class="text-gray-600">拖拽图片到此处，或 <span class="text-green-500 cursor-pointer" onclick="document.getElementById('imageInput').click()">点击选择</span></p>
                </div>
                <div id="imagePreviewContainer" class="hidden">
                    <img id="imagePreview" class="max-h-64 mx-auto rounded-lg shadow-md">
                    <button onclick="clearImage()" class="mt-3 text-sm text-red-500">移除图片</button>
                </div>
            </div>
        </div>

        <!-- 检测控制 -->
        <div id="controlSection" class="bg-white rounded-xl shadow-lg p-6 mb-6 hidden">
            <h2 class="text-xl font-semibold text-gray-700 mb-4">⚙️ 步骤 3: 开始检测</h2>
            <div class="flex flex-wrap gap-4 items-end">
                <div class="flex-1 min-w-[150px]">
                    <label class="block text-sm font-medium text-gray-700 mb-1">置信度阈值</label>
                    <input type="range" id="confThreshold" min="0.1" max="1" step="0.05" value="0.25" class="w-full" oninput="document.getElementById('confValue').textContent=this.value">
                    <div class="text-center text-sm text-gray-500"><span id="confValue">0.25</span></div>
                </div>
                <div class="flex-1 min-w-[150px]">
                    <label class="block text-sm font-medium text-gray-700 mb-1">IoU 阈值</label>
                    <input type="range" id="iouThreshold" min="0.1" max="1" step="0.05" value="0.45" class="w-full" oninput="document.getElementById('iouValue').textContent=this.value">
                    <div class="text-center text-sm text-gray-500"><span id="iouValue">0.45</span></div>
                </div>
                <button id="detectBtn" onclick="startDetection()" class="px-8 py-3 bg-blue-500 text-white font-semibold rounded-lg hover:bg-blue-600 disabled:opacity-50">
                    开始检测
                </button>
            </div>
        </div>

        <!-- 检测结果 -->
        <div id="resultSection" class="hidden bg-white rounded-xl shadow-lg p-6">
            <h2 class="text-xl font-semibold text-gray-700 mb-4">📊 检测结果</h2>
            <div id="detectionLoading" class="hidden text-center py-12">
                <div class="loading-spinner mx-auto mb-2"></div>
                <span class="text-gray-600">正在检测...</span>
            </div>
            <div id="detectionResult" class="hidden">
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div>
                        <h3 class="text-lg font-medium text-gray-700 mb-3">检测可视化</h3>
                        <img id="resultImage" class="max-w-full rounded-lg shadow-md">
                    </div>
                    <div>
                        <h3 class="text-lg font-medium text-gray-700 mb-3">检测统计</h3>
                        <div class="bg-gray-50 rounded-lg p-4">
                            <div class="grid grid-cols-2 gap-4 mb-4">
                                <div class="bg-white rounded-lg p-3 shadow-sm text-center">
                                    <div class="text-sm text-gray-500">目标数</div>
                                    <div id="totalDetections" class="text-2xl font-bold text-blue-600">0</div>
                                </div>
                                <div class="bg-white rounded-lg p-3 shadow-sm text-center">
                                    <div class="text-sm text-gray-500">处理时间</div>
                                    <div id="processingTime" class="text-2xl font-bold text-green-600">0ms</div>
                                </div>
                            </div>
                            <div id="detectionList" class="space-y-2 max-h-64 overflow-y-auto"></div>
                        </div>
                        <button onclick="downloadResult()" class="mt-4 w-full px-4 py-2 bg-green-500 text-white rounded-lg hover:bg-green-600">
                            下载结果图片
                        </button>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let modelId = null;
        let currentImage = null;
        let resultImageData = null;

        // 检查服务器状态
        async function checkServer() {
            try {
                const res = await fetch('/api/health');
                const data = await res.json();
                if (data.status === 'running') {
                    document.getElementById('serverStatus').className = 'mb-6 p-4 rounded-lg text-center bg-green-100 text-green-800';
                    document.getElementById('serverStatus').innerHTML = `
                        <p class="font-medium">✅ 服务器连接成功</p>
                        <p class="text-sm mt-1">PyTorch: ${data.torch_version} | CUDA: ${data.cuda_available ? '可用' : '不可用'}</p>
                    `;
                    document.getElementById('modelSection').classList.remove('hidden');
                }
            } catch (e) {
                document.getElementById('serverStatus').className = 'mb-6 p-4 rounded-lg text-center bg-red-100 text-red-800';
                document.getElementById('serverStatus').innerHTML = '<p>❌ 服务器连接失败，请刷新页面重试</p>';
            }
        }
        checkServer();

        // 模型上传
        const modelDropZone = document.getElementById('modelDropZone');
        const modelInput = document.getElementById('modelInput');

        modelDropZone.addEventListener('dragover', (e) => { e.preventDefault(); modelDropZone.classList.add('drag-over'); });
        modelDropZone.addEventListener('dragleave', () => modelDropZone.classList.remove('drag-over'));
        modelDropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            modelDropZone.classList.remove('drag-over');
            if (e.dataTransfer.files.length) handleModelFile(e.dataTransfer.files[0]);
        });
        modelInput.addEventListener('change', (e) => { if (e.target.files.length) handleModelFile(e.target.files[0]); });

        async function handleModelFile(file) {
            if (!file.name.endsWith('.pt') && !file.name.endsWith('.pth')) {
                alert('请上传 .pt 或 .pth 格式的模型文件');
                return;
            }
            document.getElementById('modelLoading').classList.remove('hidden');
            
            const formData = new FormData();
            formData.append('model', file);
            
            try {
                const res = await fetch('/api/load_model', { method: 'POST', body: formData });
                const data = await res.json();
                if (data.success) {
                    modelId = data.model_id;
                    document.getElementById('modelUploadContent').classList.add('hidden');
                    document.getElementById('modelInfo').classList.remove('hidden');
                    document.getElementById('modelFileName').textContent = data.model_name;
                    document.getElementById('modelClasses').textContent = `类别数: ${Object.keys(data.classes).length}`;
                    document.getElementById('imageSection').classList.remove('hidden');
                    document.getElementById('controlSection').classList.remove('hidden');
                } else {
                    alert('模型加载失败: ' + data.error);
                }
            } catch (e) {
                alert('上传失败: ' + e.message);
            }
            document.getElementById('modelLoading').classList.add('hidden');
        }

        function clearModel() {
            if (modelId) fetch('/api/unload_model', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({model_id: modelId}) });
            modelId = null;
            document.getElementById('modelUploadContent').classList.remove('hidden');
            document.getElementById('modelInfo').classList.add('hidden');
            document.getElementById('imageSection').classList.add('hidden');
            document.getElementById('controlSection').classList.add('hidden');
            document.getElementById('resultSection').classList.add('hidden');
            document.getElementById('modelInput').value = '';
        }

        // 图片上传
        const imageDropZone = document.getElementById('imageDropZone');
        const imageInput = document.getElementById('imageInput');

        imageDropZone.addEventListener('dragover', (e) => { e.preventDefault(); imageDropZone.classList.add('drag-over'); });
        imageDropZone.addEventListener('dragleave', () => imageDropZone.classList.remove('drag-over'));
        imageDropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            imageDropZone.classList.remove('drag-over');
            if (e.dataTransfer.files.length) handleImageFile(e.dataTransfer.files[0]);
        });
        imageInput.addEventListener('change', (e) => { if (e.target.files.length) handleImageFile(e.target.files[0]); });

        function handleImageFile(file) {
            if (!file.type.startsWith('image/')) { alert('请选择图片文件'); return; }
            currentImage = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                document.getElementById('imageUploadContent').classList.add('hidden');
                document.getElementById('imagePreviewContainer').classList.remove('hidden');
                document.getElementById('imagePreview').src = e.target.result;
            };
            reader.readAsDataURL(file);
        }

        function clearImage() {
            currentImage = null;
            document.getElementById('imageUploadContent').classList.remove('hidden');
            document.getElementById('imagePreviewContainer').classList.add('hidden');
            document.getElementById('imageInput').value = '';
        }

        // 开始检测
        async function startDetection() {
            if (!modelId || !currentImage) return;
            
            document.getElementById('resultSection').classList.remove('hidden');
            document.getElementById('detectionLoading').classList.remove('hidden');
            document.getElementById('detectionResult').classList.add('hidden');
            
            const startTime = performance.now();
            
            const formData = new FormData();
            formData.append('model_id', modelId);
            formData.append('image', currentImage);
            formData.append('conf_threshold', document.getElementById('confThreshold').value);
            formData.append('iou_threshold', document.getElementById('iouThreshold').value);
            
            try {
                const res = await fetch('/api/detect', { method: 'POST', body: formData });
                const data = await res.json();
                const endTime = performance.now();
                
                if (data.success) {
                    document.getElementById('totalDetections').textContent = data.total_detections;
                    document.getElementById('processingTime').textContent = Math.round(endTime - startTime) + 'ms';
                    document.getElementById('resultImage').src = data.image;
                    resultImageData = data.image;
                    
                    const list = document.getElementById('detectionList');
                    list.innerHTML = '';
                    Object.entries(data.class_counts).forEach(([cls, count]) => {
                        list.innerHTML += `<div class="flex justify-between bg-white rounded p-2 shadow-sm"><span>${cls}</span><span class="font-medium">× ${count}</span></div>`;
                    });
                    
                    document.getElementById('detectionResult').classList.remove('hidden');
                } else {
                    alert('检测失败: ' + data.error);
                }
            } catch (e) {
                alert('检测出错: ' + e.message);
            }
            document.getElementById('detectionLoading').classList.add('hidden');
        }

        function downloadResult() {
            if (resultImageData) {
                const link = document.createElement('a');
                link.download = 'detection_result.jpg';
                link.href = resultImageData;
                link.click();
            }
        }
    </script>
</body>
</html>
'''

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

# ================= 路由 =================

@app.route('/')
def index():
    """首页 - 返回前端页面"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/load_model', methods=['POST'])
def load_model():
    try:
        if 'model' not in request.files:
            return jsonify({'success': False, 'error': '请求中未包含模型文件'}), 400

        file = request.files['model']
        if file.filename == '':
            return jsonify({'success': False, 'error': '未选择文件'}), 400

        if not allowed_file(file.filename, ALLOWED_MODEL_EXTENSIONS):
            return jsonify({'success': False, 'error': '文件格式不支持，请上传 .pt 或 .pth 文件'}), 400

        model_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        save_name = f"{model_id}_{filename}"
        model_path = os.path.join(app.config['UPLOAD_FOLDER'], save_name)
        file.save(model_path)

        try:
            # 使用 patches 来修改 torch.load 行为，支持旧版 PyTorch 模型
            import functools
            
            original_torch_load = torch.load
            
            @functools.wraps(original_torch_load)
            def safe_torch_load(*args, **kwargs):
                # 强制设置 weights_only=False
                kwargs['weights_only'] = False
                return original_torch_load(*args, **kwargs)
            
            # 替换 torch.load
            torch.load = safe_torch_load
            
            try:
                model = YOLO(model_path)
            finally:
                # 恢复原始 torch.load
                torch.load = original_torch_load
            
            model_cache[model_id] = {
                'model': model,
                'path': model_path,
                'name': filename
            }
            return jsonify({
                'success': True,
                'message': '模型加载成功',
                'model_id': model_id,
                'model_name': filename,
                'classes': model.names
            })
        except Exception as e:
            if os.path.exists(model_path):
                os.remove(model_path)
            return jsonify({'success': False, 'error': f'模型加载失败: {str(e)}'}), 500

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/detect', methods=['POST'])
def detect():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': '未上传图片文件'}), 400

        model_id = request.form.get('model_id')
        if not model_id or model_id not in model_cache:
            return jsonify({'success': False, 'error': '模型未加载或已失效'}), 400

        image_file = request.files['image']
        if not allowed_file(image_file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'success': False, 'error': '不支持的图片格式'}), 400

        conf = float(request.form.get('conf_threshold', 0.25))
        iou = float(request.form.get('iou_threshold', 0.45))

        image_id = str(uuid.uuid4())
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{image_id}_{secure_filename(image_file.filename)}")
        image_file.save(image_path)

        try:
            img = cv2.imread(image_path)
            if img is None:
                return jsonify({'success': False, 'error': '无法读取图片文件'}), 400

            model = model_cache[model_id]['model']
            results = model(img, conf=conf, iou=iou)
            result_obj = results[0]

            plotted_img = result_obj.plot()
            plotted_img_rgb = cv2.cvtColor(plotted_img, cv2.COLOR_BGR2RGB)

            pil_img = Image.fromarray(plotted_img_rgb)
            buffered = BytesIO()
            pil_img.save(buffered, format="JPEG", quality=85)
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

            detections = []
            class_counts = {}

            if result_obj.boxes is not None:
                for box in result_obj.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    conf_val = float(box.conf[0])
                    class_counts[cls_name] = (class_counts.get(cls_name, 0) + 1)
                    detections.append({
                        'class_id': cls_id,
                        'class_name': cls_name,
                        'confidence': round(conf_val, 2),
                        'bbox': [float(x) for x in box.xyxy[0].tolist()]
                    })

            return jsonify({
                'success': True,
                'total_detections': len(detections),
                'class_counts': class_counts,
                'image': f'data:image/jpeg;base64,{img_base64}',
                'detections': detections
            })
        finally:
            if os.path.exists(image_path):
                os.remove(image_path)

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/unload_model', methods=['POST'])
def unload_model():
    try:
        data = request.get_json()
        if not data or 'model_id' not in data:
            return jsonify({'success': False, 'error': '缺少 model_id'}), 400

        model_id = data['model_id']
        if model_id in model_cache:
            model_path = model_cache[model_id]['path']
            if os.path.exists(model_path):
                os.remove(model_path)
            del model_cache[model_id]
            return jsonify({'success': True, 'message': '模型已卸载'})
        return jsonify({'success': False, 'error': '模型ID不存在'}), 404

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'running',
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'loaded_models': len(model_cache)
    })

# ================= 启动入口 =================

def open_browser():
    """延迟打开浏览器，确保服务已启动"""
    import time
    time.sleep(1.5)
    webbrowser.open('http://127.0.0.1:5000')

if __name__ == '__main__':
    print("=" * 60)
    print("           YOLOv8 目标检测服务")
    print("=" * 60)
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
    else:
        print("注意: 当前使用 CPU 运行，检测速度可能较慢")
    print("=" * 60)
    print("服务即将启动...")
    print("启动后会自动打开浏览器")
    print("=" * 60)
    
    # 在新线程中打开浏览器
    threading.Thread(target=open_browser, daemon=True).start()
    
    # 启动 Flask 服务
    app.run(host='0.0.0.0', port=5000, debug=False)
