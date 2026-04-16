from flask import Flask, request, jsonify, render_template_string, session, redirect, url_for
from flask_cors import CORS
import torch
import cv2
import numpy as np
import os
import uuid
import webbrowser
import threading
import functools
import hashlib
import pymysql
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image
import traceback

app = Flask(__name__)
app.secret_key = 'yolo_detection_secret_2024_xkq9z'

CORS(app, supports_credentials=True)

# ================= 文件配置 =================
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

# ================= 数据库配置 =================
DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'test2',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def get_db():
    """获取数据库连接"""
    return pymysql.connect(**DB_CONFIG)

def init_db():
    """初始化数据库，创建用户表"""
    conn = get_db()
    try:
        with conn.cursor() as cursor:
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    password VARCHAR(64) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            ''')
        conn.commit()
        print("✅ 数据库初始化成功")
    except Exception as e:
        print(f"❌ 数据库初始化失败: {e}")
        raise
    finally:
        conn.close()

def hash_password(password):
    """SHA256 密码哈希"""
    return hashlib.sha256(password.encode('utf-8')).hexdigest()

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

# ================= HTML 模板：登录/注册页 =================
LOGIN_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>YOLOv8 目标检测 - 登录</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .tab-active { border-bottom: 2px solid #3b82f6; color: #3b82f6; }
        .input-field {
            width: 100%; padding: 0.6rem 1rem;
            border: 1px solid #d1d5db; border-radius: 0.5rem;
            outline: none; font-size: 0.95rem;
            transition: border-color 0.2s;
        }
        .input-field:focus { border-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59,130,246,0.15); }
        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
    </style>
</head>
<body class="flex items-center justify-center min-h-screen">
    <div class="bg-white rounded-2xl shadow-2xl p-8 w-full max-w-md">
        <!-- Logo -->
        <div class="text-center mb-6">
            <div class="text-5xl mb-2">🎯</div>
            <h1 class="text-2xl font-bold text-gray-800">YOLOv8 目标检测</h1>
            <p class="text-gray-500 text-sm mt-1">请登录后使用检测功能</p>
        </div>

        <!-- 标签切换 -->
        <div class="flex border-b border-gray-200 mb-6">
            <button id="loginTab" onclick="switchTab('login')"
                class="flex-1 py-2 text-sm font-medium text-center tab-active">
                登录
            </button>
            <button id="registerTab" onclick="switchTab('register')"
                class="flex-1 py-2 text-sm font-medium text-center text-gray-500 hover:text-gray-700">
                注册
            </button>
        </div>

        <!-- 提示信息 -->
        <div id="alertBox" class="hidden mb-4 p-3 rounded-lg text-sm"></div>

        <!-- 登录表单 -->
        <div id="loginForm">
            <div class="mb-4">
                <label class="block text-sm font-medium text-gray-700 mb-1">用户名</label>
                <input type="text" id="loginUsername" class="input-field" placeholder="请输入用户名" autocomplete="username">
            </div>
            <div class="mb-6">
                <label class="block text-sm font-medium text-gray-700 mb-1">密码</label>
                <input type="password" id="loginPassword" class="input-field" placeholder="请输入密码" autocomplete="current-password"
                    onkeydown="if(event.key==='Enter') doLogin()">
            </div>
            <button onclick="doLogin()"
                class="w-full py-2.5 bg-blue-500 hover:bg-blue-600 text-white font-semibold rounded-lg transition-colors">
                登录
            </button>
        </div>

        <!-- 注册表单 -->
        <div id="registerForm" class="hidden">
            <div class="mb-4">
                <label class="block text-sm font-medium text-gray-700 mb-1">用户名</label>
                <input type="text" id="regUsername" class="input-field" placeholder="4-20个字符，字母/数字/下划线">
            </div>
            <div class="mb-4">
                <label class="block text-sm font-medium text-gray-700 mb-1">密码</label>
                <input type="password" id="regPassword" class="input-field" placeholder="至少6位密码">
            </div>
            <div class="mb-6">
                <label class="block text-sm font-medium text-gray-700 mb-1">确认密码</label>
                <input type="password" id="regPasswordConfirm" class="input-field" placeholder="再次输入密码"
                    onkeydown="if(event.key==='Enter') doRegister()">
            </div>
            <button onclick="doRegister()"
                class="w-full py-2.5 bg-purple-500 hover:bg-purple-600 text-white font-semibold rounded-lg transition-colors">
                注册
            </button>
        </div>
    </div>

    <script>
        function switchTab(tab) {
            const isLogin = tab === 'login';
            document.getElementById('loginForm').classList.toggle('hidden', !isLogin);
            document.getElementById('registerForm').classList.toggle('hidden', isLogin);
            document.getElementById('loginTab').className = 'flex-1 py-2 text-sm font-medium text-center ' + (isLogin ? 'tab-active' : 'text-gray-500 hover:text-gray-700');
            document.getElementById('registerTab').className = 'flex-1 py-2 text-sm font-medium text-center ' + (!isLogin ? 'tab-active' : 'text-gray-500 hover:text-gray-700');
            hideAlert();
        }

        function showAlert(msg, type) {
            const el = document.getElementById('alertBox');
            el.textContent = msg;
            el.className = 'mb-4 p-3 rounded-lg text-sm ' + (type === 'error' ? 'bg-red-50 text-red-700 border border-red-200' : 'bg-green-50 text-green-700 border border-green-200');
            el.classList.remove('hidden');
        }
        function hideAlert() { document.getElementById('alertBox').classList.add('hidden'); }

        async function doLogin() {
            const username = document.getElementById('loginUsername').value.trim();
            const password = document.getElementById('loginPassword').value;
            if (!username || !password) { showAlert('请输入用户名和密码', 'error'); return; }
            try {
                const res = await fetch('/api/login', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({username, password})
                });
                const data = await res.json();
                if (data.success) {
                    showAlert('登录成功，正在跳转...', 'success');
                    setTimeout(() => window.location.href = '/', 800);
                } else {
                    showAlert(data.error || '登录失败', 'error');
                }
            } catch(e) { showAlert('网络错误，请重试', 'error'); }
        }

        async function doRegister() {
            const username = document.getElementById('regUsername').value.trim();
            const password = document.getElementById('regPassword').value;
            const confirm = document.getElementById('regPasswordConfirm').value;
            if (!username || !password) { showAlert('请填写完整信息', 'error'); return; }
            if (!/^[a-zA-Z0-9_]{4,20}$/.test(username)) { showAlert('用户名需4-20位，只能含字母/数字/下划线', 'error'); return; }
            if (password.length < 6) { showAlert('密码至少6位', 'error'); return; }
            if (password !== confirm) { showAlert('两次密码不一致', 'error'); return; }
            try {
                const res = await fetch('/api/register', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({username, password})
                });
                const data = await res.json();
                if (data.success) {
                    showAlert('注册成功！请登录', 'success');
                    setTimeout(() => switchTab('login'), 1200);
                } else {
                    showAlert(data.error || '注册失败', 'error');
                }
            } catch(e) { showAlert('网络错误，请重试', 'error'); }
        }
    </script>
</body>
</html>
'''

# ================= HTML 模板：主检测页 =================
MAIN_TEMPLATE = '''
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
            width: 36px; height: 36px;
            animation: spin 1s linear infinite;
        }
        @keyframes spin { 0%{transform:rotate(0deg)} 100%{transform:rotate(360deg)} }
    </style>
</head>
<body class="bg-gray-50 min-h-screen">

    <!-- 顶部导航栏 -->
    <nav class="bg-white shadow-sm sticky top-0 z-50">
        <div class="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
            <div class="flex items-center space-x-2">
                <span class="text-xl">🎯</span>
                <span class="font-bold text-gray-800 text-lg">YOLOv8 目标检测</span>
            </div>
            <div class="flex items-center space-x-3">
                <div class="flex items-center space-x-2 text-sm text-gray-600">
                    <span class="w-7 h-7 rounded-full bg-blue-100 text-blue-600 flex items-center justify-center font-bold text-xs">
                        {{ username[0].upper() }}
                    </span>
                    <span>{{ username }}</span>
                </div>
                <button onclick="doLogout()"
                    class="text-sm px-3 py-1.5 text-gray-500 hover:text-red-500 hover:bg-red-50 rounded-lg transition-colors">
                    退出登录
                </button>
            </div>
        </div>
    </nav>

    <div class="container mx-auto px-4 py-8 max-w-6xl">

        <!-- 服务器状态 -->
        <div id="serverStatus" class="mb-6 p-3 rounded-lg text-center bg-gray-100">
            <div class="flex items-center justify-center space-x-2">
                <div class="loading-spinner" style="width:20px;height:20px;border-width:2px"></div>
                <span class="text-gray-500 text-sm">正在连接服务器...</span>
            </div>
        </div>

        <!-- 步骤 1：上传模型 -->
        <div id="modelSection" class="bg-white rounded-xl shadow p-6 mb-6 hidden">
            <h2 class="text-lg font-semibold text-gray-700 mb-4">📦 步骤 1：上传模型文件</h2>
            <div id="modelDropZone" class="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center transition-all cursor-pointer hover:border-blue-400"
                onclick="document.getElementById('modelInput').click()">
                <input type="file" id="modelInput" accept=".pt,.pth" class="hidden">
                <div id="modelUploadContent">
                    <svg class="w-14 h-14 mx-auto text-gray-300 mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2"
                            d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"/>
                    </svg>
                    <p class="text-gray-500">点击或拖拽 <span class="text-blue-500 font-medium">.pt / .pth</span> 模型文件到此处</p>
                </div>
                <div id="modelInfo" class="hidden">
                    <svg class="w-10 h-10 mx-auto text-green-500 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/>
                    </svg>
                    <p class="text-green-600 font-medium" id="modelFileName"></p>
                    <p class="text-gray-400 text-sm mt-1" id="modelClasses"></p>
                    <button onclick="clearModel(event)" class="mt-2 text-xs text-red-400 hover:text-red-600">移除</button>
                </div>
            </div>
            <div id="modelLoading" class="hidden mt-4 flex items-center justify-center space-x-2">
                <div class="loading-spinner"></div>
                <span class="text-gray-500">正在加载模型...</span>
            </div>
        </div>

        <!-- 步骤 2：上传图片 -->
        <div id="imageSection" class="bg-white rounded-xl shadow p-6 mb-6 hidden">
            <h2 class="text-lg font-semibold text-gray-700 mb-4">🖼️ 步骤 2：上传待检测图片</h2>
            <div id="imageDropZone" class="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center transition-all cursor-pointer hover:border-green-400"
                onclick="document.getElementById('imageInput').click()">
                <input type="file" id="imageInput" accept="image/*" class="hidden">
                <div id="imageUploadContent">
                    <svg class="w-14 h-14 mx-auto text-gray-300 mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2"
                            d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"/>
                    </svg>
                    <p class="text-gray-500">点击或拖拽图片到此处（JPG / PNG / WebP）</p>
                </div>
                <div id="imagePreviewContainer" class="hidden">
                    <img id="imagePreview" class="max-h-56 mx-auto rounded-lg shadow mb-2">
                    <button onclick="clearImage(event)" class="text-xs text-red-400 hover:text-red-600">移除</button>
                </div>
            </div>
        </div>

        <!-- 步骤 3：参数 + 检测按钮 -->
        <div id="controlSection" class="bg-white rounded-xl shadow p-6 mb-6 hidden">
            <h2 class="text-lg font-semibold text-gray-700 mb-4">⚙️ 步骤 3：开始检测</h2>
            <div class="flex flex-wrap gap-6 items-end">
                <div class="flex-1 min-w-[160px]">
                    <label class="block text-sm font-medium text-gray-600 mb-1">置信度阈值</label>
                    <input type="range" id="confThreshold" min="0.05" max="0.95" step="0.05" value="0.25" class="w-full"
                        oninput="document.getElementById('confValue').textContent=this.value">
                    <p class="text-center text-sm text-blue-500 mt-1 font-medium"><span id="confValue">0.25</span></p>
                </div>
                <div class="flex-1 min-w-[160px]">
                    <label class="block text-sm font-medium text-gray-600 mb-1">IoU 阈值</label>
                    <input type="range" id="iouThreshold" min="0.05" max="0.95" step="0.05" value="0.45" class="w-full"
                        oninput="document.getElementById('iouValue').textContent=this.value">
                    <p class="text-center text-sm text-blue-500 mt-1 font-medium"><span id="iouValue">0.45</span></p>
                </div>
                <button id="detectBtn" onclick="startDetection()"
                    class="px-10 py-2.5 bg-gradient-to-r from-blue-500 to-purple-600 text-white font-semibold rounded-lg shadow hover:from-blue-600 hover:to-purple-700 disabled:opacity-50 disabled:cursor-not-allowed transition-all">
                    🚀 开始检测
                </button>
            </div>
        </div>

        <!-- 检测结果 -->
        <div id="resultSection" class="hidden bg-white rounded-xl shadow p-6">
            <h2 class="text-lg font-semibold text-gray-700 mb-4">📊 检测结果</h2>
            <div id="detectionLoading" class="hidden text-center py-16">
                <div class="loading-spinner mx-auto mb-3"></div>
                <span class="text-gray-400">正在检测，请稍候...</span>
            </div>
            <div id="detectionResult" class="hidden">
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div>
                        <h3 class="text-sm font-medium text-gray-500 mb-2">检测可视化</h3>
                        <img id="resultImage" class="w-full rounded-lg shadow">
                    </div>
                    <div>
                        <h3 class="text-sm font-medium text-gray-500 mb-2">检测统计</h3>
                        <div class="grid grid-cols-2 gap-3 mb-3">
                            <div class="bg-blue-50 rounded-lg p-3 text-center">
                                <div class="text-xs text-blue-400">检测目标数</div>
                                <div id="totalDetections" class="text-3xl font-bold text-blue-600">0</div>
                            </div>
                            <div class="bg-green-50 rounded-lg p-3 text-center">
                                <div class="text-xs text-green-400">处理时间</div>
                                <div id="processingTime" class="text-3xl font-bold text-green-600">0ms</div>
                            </div>
                        </div>
                        <div id="detectionList" class="space-y-1.5 max-h-56 overflow-y-auto"></div>
                        <button onclick="downloadResult()"
                            class="mt-4 w-full py-2 bg-green-500 hover:bg-green-600 text-white rounded-lg text-sm font-medium transition-colors">
                            ⬇️ 下载结果图片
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

        // ---- 退出登录 ----
        async function doLogout() {
            await fetch('/api/logout', {method: 'POST'});
            window.location.href = '/login';
        }

        // ---- 服务器状态检查 ----
        async function checkServer() {
            try {
                const res = await fetch('/api/health');
                const d = await res.json();
                if (d.status === 'running') {
                    document.getElementById('serverStatus').className = 'mb-6 p-3 rounded-lg text-center bg-green-50 border border-green-200';
                    document.getElementById('serverStatus').innerHTML =
                        `<p class="text-green-700 text-sm font-medium">✅ 服务就绪 &nbsp;|&nbsp; PyTorch ${d.torch_version} &nbsp;|&nbsp; CUDA: ${d.cuda_available ? '<span class=\\'text-green-600\\'>可用</span>' : '不可用'}</p>`;
                    document.getElementById('modelSection').classList.remove('hidden');
                }
            } catch(e) {
                document.getElementById('serverStatus').className = 'mb-6 p-3 rounded-lg text-center bg-red-50 border border-red-200';
                document.getElementById('serverStatus').innerHTML = '<p class="text-red-600 text-sm">❌ 服务器连接失败，请刷新重试</p>';
            }
        }
        checkServer();

        // ---- 模型上传 ----
        const modelDZ = document.getElementById('modelDropZone');
        modelDZ.addEventListener('dragover', e => { e.preventDefault(); modelDZ.classList.add('drag-over'); });
        modelDZ.addEventListener('dragleave', () => modelDZ.classList.remove('drag-over'));
        modelDZ.addEventListener('drop', e => {
            e.preventDefault(); e.stopPropagation();
            modelDZ.classList.remove('drag-over');
            if (e.dataTransfer.files.length) handleModelFile(e.dataTransfer.files[0]);
        });
        document.getElementById('modelInput').addEventListener('change', e => {
            if (e.target.files.length) handleModelFile(e.target.files[0]);
        });

        async function handleModelFile(file) {
            if (!file.name.endsWith('.pt') && !file.name.endsWith('.pth')) {
                alert('请上传 .pt 或 .pth 格式的模型文件');
                return;
            }
            document.getElementById('modelLoading').classList.remove('hidden');
            document.getElementById('modelUploadContent').classList.add('hidden');
            const fd = new FormData();
            fd.append('model', file);
            try {
                const res = await fetch('/api/load_model', {method: 'POST', body: fd});
                const d = await res.json();
                if (d.success) {
                    modelId = d.model_id;
                    document.getElementById('modelInfo').classList.remove('hidden');
                    document.getElementById('modelFileName').textContent = '✅ ' + d.model_name;
                    document.getElementById('modelClasses').textContent = `已识别 ${Object.keys(d.classes).length} 个类别`;
                    document.getElementById('imageSection').classList.remove('hidden');
                    document.getElementById('controlSection').classList.remove('hidden');
                } else {
                    alert('模型加载失败：' + d.error);
                    document.getElementById('modelUploadContent').classList.remove('hidden');
                }
            } catch(e) {
                alert('上传失败：' + e.message);
                document.getElementById('modelUploadContent').classList.remove('hidden');
            }
            document.getElementById('modelLoading').classList.add('hidden');
        }

        function clearModel(e) {
            e && e.stopPropagation();
            if (modelId) fetch('/api/unload_model', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({model_id: modelId})});
            modelId = null;
            document.getElementById('modelUploadContent').classList.remove('hidden');
            document.getElementById('modelInfo').classList.add('hidden');
            ['imageSection','controlSection','resultSection'].forEach(id => document.getElementById(id).classList.add('hidden'));
            document.getElementById('modelInput').value = '';
        }

        // ---- 图片上传 ----
        const imageDZ = document.getElementById('imageDropZone');
        imageDZ.addEventListener('dragover', e => { e.preventDefault(); imageDZ.classList.add('drag-over'); });
        imageDZ.addEventListener('dragleave', () => imageDZ.classList.remove('drag-over'));
        imageDZ.addEventListener('drop', e => {
            e.preventDefault(); e.stopPropagation();
            imageDZ.classList.remove('drag-over');
            if (e.dataTransfer.files.length) handleImageFile(e.dataTransfer.files[0]);
        });
        document.getElementById('imageInput').addEventListener('change', e => {
            if (e.target.files.length) handleImageFile(e.target.files[0]);
        });

        function handleImageFile(file) {
            if (!file.type.startsWith('image/')) { alert('请选择图片文件'); return; }
            currentImage = file;
            const reader = new FileReader();
            reader.onload = ev => {
                document.getElementById('imageUploadContent').classList.add('hidden');
                document.getElementById('imagePreviewContainer').classList.remove('hidden');
                document.getElementById('imagePreview').src = ev.target.result;
            };
            reader.readAsDataURL(file);
        }

        function clearImage(e) {
            e && e.stopPropagation();
            currentImage = null;
            document.getElementById('imageUploadContent').classList.remove('hidden');
            document.getElementById('imagePreviewContainer').classList.add('hidden');
            document.getElementById('imageInput').value = '';
        }

        // ---- 开始检测 ----
        async function startDetection() {
            if (!modelId || !currentImage) { alert('请先上传模型和图片'); return; }
            document.getElementById('resultSection').classList.remove('hidden');
            document.getElementById('detectionLoading').classList.remove('hidden');
            document.getElementById('detectionResult').classList.add('hidden');
            const t0 = performance.now();
            const fd = new FormData();
            fd.append('model_id', modelId);
            fd.append('image', currentImage);
            fd.append('conf_threshold', document.getElementById('confThreshold').value);
            fd.append('iou_threshold', document.getElementById('iouThreshold').value);
            try {
                const res = await fetch('/api/detect', {method:'POST', body: fd});
                const d = await res.json();
                const elapsed = Math.round(performance.now() - t0);
                if (d.success) {
                    document.getElementById('totalDetections').textContent = d.total_detections;
                    document.getElementById('processingTime').textContent = elapsed + 'ms';
                    document.getElementById('resultImage').src = d.image;
                    resultImageData = d.image;
                    const list = document.getElementById('detectionList');
                    list.innerHTML = '';
                    Object.entries(d.class_counts).forEach(([cls, cnt]) => {
                        list.innerHTML += `<div class="flex justify-between items-center bg-gray-50 rounded px-3 py-1.5 text-sm">
                            <span class="text-gray-700">${cls}</span>
                            <span class="font-semibold text-blue-600">× ${cnt}</span></div>`;
                    });
                    if (Object.keys(d.class_counts).length === 0) {
                        list.innerHTML = '<p class="text-center text-gray-400 text-sm py-4">未检测到任何目标，请尝试降低置信度阈值</p>';
                    }
                    document.getElementById('detectionResult').classList.remove('hidden');
                } else {
                    alert('检测失败：' + d.error);
                }
            } catch(e) { alert('检测出错：' + e.message); }
            document.getElementById('detectionLoading').classList.add('hidden');
        }

        function downloadResult() {
            if (resultImageData) {
                const a = document.createElement('a');
                a.download = 'yolo_result.jpg';
                a.href = resultImageData;
                a.click();
            }
        }
    </script>
</body>
</html>
'''


# ================= 路由 =================

def login_required(f):
    """登录校验装饰器"""
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'success': False, 'error': '未登录', 'redirect': '/login'}), 401
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated


@app.route('/')
@login_required
def index():
    return render_template_string(MAIN_TEMPLATE, username=session.get('username', '用户'))


@app.route('/login')
def login_page():
    if 'user_id' in session:
        return redirect('/')
    return render_template_string(LOGIN_TEMPLATE)


# ---- 注册接口 ----
@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json()
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({'success': False, 'error': '用户名和密码不能为空'})
    if not __import__('re').match(r'^[a-zA-Z0-9_]{4,20}$', username):
        return jsonify({'success': False, 'error': '用户名格式不正确'})
    if len(password) < 6:
        return jsonify({'success': False, 'error': '密码至少6位'})
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT id FROM users WHERE username=%s', (username,))
            if cur.fetchone():
                return jsonify({'success': False, 'error': '用户名已存在'})
            cur.execute('INSERT INTO users (username, password) VALUES (%s, %s)',
                        (username, hash_password(password)))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        conn.close()


# ---- 登录接口 ----
@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({'success': False, 'error': '请输入用户名和密码'})
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT id, username, password FROM users WHERE username=%s', (username,))
            user = cur.fetchone()
        if not user or user['password'] != hash_password(password):
            return jsonify({'success': False, 'error': '用户名或密码错误'})
        session['user_id'] = user['id']
        session['username'] = user['username']
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        conn.close()


# ---- 退出登录 ----
@app.route('/api/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'success': True})


# ---- 加载模型 ----
@app.route('/api/load_model', methods=['POST'])
@login_required
def load_model():
    try:
        if 'model' not in request.files:
            return jsonify({'success': False, 'error': '请求中未包含模型文件'}), 400
        file = request.files['model']
        if file.filename == '':
            return jsonify({'success': False, 'error': '未选择文件'}), 400
        if not allowed_file(file.filename, ALLOWED_MODEL_EXTENSIONS):
            return jsonify({'success': False, 'error': '请上传 .pt 或 .pth 文件'}), 400

        model_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        model_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{model_id}_{filename}")
        file.save(model_path)

        try:
            original_torch_load = torch.load

            @functools.wraps(original_torch_load)
            def safe_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return original_torch_load(*args, **kwargs)

            torch.load = safe_load
            try:
                model = YOLO(model_path)
            finally:
                torch.load = original_torch_load

            model_cache[model_id] = {'model': model, 'path': model_path, 'name': filename}
            return jsonify({'success': True, 'model_id': model_id, 'model_name': filename, 'classes': model.names})
        except Exception as e:
            if os.path.exists(model_path):
                os.remove(model_path)
            return jsonify({'success': False, 'error': f'模型加载失败: {str(e)}'}), 500
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ---- 目标检测 ----
@app.route('/api/detect', methods=['POST'])
@login_required
def detect():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': '未上传图片'}), 400
        model_id = request.form.get('model_id')
        if not model_id or model_id not in model_cache:
            return jsonify({'success': False, 'error': '模型未加载或已失效'}), 400

        image_file = request.files['image']
        if not allowed_file(image_file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'success': False, 'error': '不支持的图片格式'}), 400

        conf = float(request.form.get('conf_threshold', 0.25))
        iou = float(request.form.get('iou_threshold', 0.45))

        img_id = str(uuid.uuid4())
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{img_id}_{secure_filename(image_file.filename)}")
        image_file.save(img_path)

        try:
            img = cv2.imread(img_path)
            if img is None:
                return jsonify({'success': False, 'error': '无法读取图片'}), 400

            model = model_cache[model_id]['model']
            results = model(img, conf=conf, iou=iou)
            result_obj = results[0]

            plotted = cv2.cvtColor(result_obj.plot(), cv2.COLOR_BGR2RGB)
            buf = BytesIO()
            Image.fromarray(plotted).save(buf, format='JPEG', quality=85)
            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

            detections, class_counts = [], {}
            if result_obj.boxes is not None:
                for box in result_obj.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    conf_val = float(box.conf[0])
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                    detections.append({'class_id': cls_id, 'class_name': cls_name,
                                       'confidence': round(conf_val, 2),
                                       'bbox': [float(x) for x in box.xyxy[0].tolist()]})

            return jsonify({'success': True, 'total_detections': len(detections),
                            'class_counts': class_counts,
                            'image': f'data:image/jpeg;base64,{img_b64}',
                            'detections': detections})
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500


# ---- 卸载模型 ----
@app.route('/api/unload_model', methods=['POST'])
@login_required
def unload_model():
    try:
        data = request.get_json()
        model_id = data.get('model_id') if data else None
        if model_id and model_id in model_cache:
            p = model_cache[model_id]['path']
            if os.path.exists(p):
                os.remove(p)
            del model_cache[model_id]
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ---- 健康检查 ----
@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'running', 'torch_version': torch.__version__,
                    'cuda_available': torch.cuda.is_available(),
                    'loaded_models': len(model_cache)})


# ================= 启动入口 =================

def open_browser():
    import time
    time.sleep(1.5)
    webbrowser.open('http://127.0.0.1:5000')


if __name__ == '__main__':
    print("=" * 60)
    print("        YOLOv8 目标检测系统  (含登录鉴权)")
    print("=" * 60)
    print(f"PyTorch 版本 : {torch.__version__}")
    print(f"CUDA 可用    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 设备    : {torch.cuda.get_device_name(0)}")
    print("正在连接数据库...")
    init_db()
    print("=" * 60)
    print("▶  访问地址: http://127.0.0.1:5000")
    print("按 Ctrl+C 停止服务")
    print("=" * 60)
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, debug=False)
