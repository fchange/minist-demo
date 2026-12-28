// MNIST handwritten digit recognition, two versions, all in-browser:
//   tiny154 - 154-byte classifier (tiny154.js, weights in code, no model file)
//   onnx    - CNN via ONNX Runtime Web (mnist.onnx, downloaded lazily)
// UI language: English by default, toggle to Chinese (choice is remembered).

const STRINGS = {
    en: {
        pageTitle: 'MNIST Handwritten Digit Recognition - AI Demo',
        title: 'MNIST Handwritten Digit Recognition',
        subtitle: 'Two versions: a 154-byte pure-JS classifier (no model file) and an ONNX CNN — all inference runs in your browser',
        modelTinyTitle: '154-byte version',
        modelTinyMeta: 'Weights live in the code · 95.11% on the test set · zero download',
        modelOnnxTitle: 'ONNX CNN version',
        modelOnnxMeta: 'Convolutional neural network · ~98% · 1.7 MB model',
        drawHere: 'Draw a digit here',
        clear: 'Clear',
        predict: 'Recognize',
        resultTitle: 'Result',
        previewTitle: 'Model input preview (28×28)',
        tinyTitle: 'Inside the 154-byte version',
        tinyIntro: 'Miles Cranmer found this program with Astra + PySR. The weights hide in a 57-byte string: each byte <code>b</code> generates a 10×57 weight matrix via <code>b**11 … b**20</code> under signed int64 overflow wraparound. Original post: <a href="https://x.com/MilesCranmer/status/2137236204248764563" target="_blank" rel="noopener">x.com/MilesCranmer</a>. This page is a dependency-free JavaScript port, verified against the NumPy original on the full MNIST test set: 9511/10000 = 95.11% (<code>node verify_tiny154.mjs</code>). Port source: <a href="https://github.com/fchange/minist-demo/blob/claude/mnist-onnx-website-015orcPF57tTJE7sWokVfrWQ/tiny154.js" target="_blank" rel="noopener">tiny154.js</a>.',
        gatedTitle: 'Six gated-derivative maps X·d(d(X))',
        gatedNote: 'Gradients of the image (down, right) are differentiated again into six maps, then multiplied back by the image itself — ink keeps only the derivatives near its own strokes. Orange is positive, blue is negative. Draw a digit and recognize it to see its six maps here.',
        featureTitle: '57 Fourier features',
        featureNote: 'An inverse Fourier transform (irfftn) of the six maps yields 57 low-frequency features; multiplied by the weight matrix they give 10 scores, and the lowest wins. Bars go up for positive values and down for negative ones; hover to see the numbers.',
        githubCta: 'Star on GitHub',
        footerRepo: 'Source code on GitHub: fchange/minist-demo — a star is appreciated ★',
        gatedLabels: [
            'stack diff · dy map', 'stack diff · dx map',
            '∂y · dy map', '∂y · dx map',
            '∂x · dy map', '∂x · dx map'
        ],
        alertDrawFirst: 'Please draw a digit first',
        alertEmpty: 'The canvas is empty — please draw a digit',
        alertOnnxNotReady: 'The ONNX model is not ready yet, please wait',
        predictFailed: 'Recognition failed: ',
        modelLoadFailed: 'Model failed to load: ',
        loadingOnnx: 'Loading ONNX model...',
        ortLoadFailed: 'ONNX Runtime Web failed to load (CDN unreachable)',
        keyByte: "key byte '{c}'",
        models: {
            tiny154: {
                info: '154-byte version: no model download at all — a 57-byte key generates every weight under int64 overflow. 95.11% on the MNIST test set (9511/10000). It is sensitive to digit position, so the input is center-of-mass aligned the MNIST way.',
                confidenceLabel: 'Margin over runner-up: ',
                distributionTitle: 'Score per digit (lower is better)',
                distributionNote: 'Bar length shows relative closeness; the numbers are raw scores, not probabilities. The lowest score wins.',
                previewNote: 'Scaled to fit 20×20, then center-of-mass aligned to (14, 14), matching MNIST normalization. This step is critical for the 154-byte version (geometric centering drops it to ~80%).',
                techInfo: 'Stack: pure JavaScript (BigInt overflow weights) | in-browser inference | no server',
                readyText: '154-byte version ready (no model file)'
            },
            onnx: {
                info: 'ONNX CNN version: two convolutional + two fully-connected layers, ~98% accuracy. The 1.7 MB model downloads lazily the first time you switch to it.',
                confidenceLabel: 'Confidence: ',
                distributionTitle: 'Probability per digit',
                distributionNote: '',
                previewNote: 'Bounding-box crop scaled to 20×20 and geometrically centered, then normalized as (pixel/255 − 0.1307) / 0.3081.',
                techInfo: 'Stack: ONNX Runtime Web | in-browser inference | no server',
                readyText: 'ONNX model ready'
            }
        }
    },
    zh: {
        pageTitle: 'MNIST 手写数字识别 - AI Demo',
        title: 'MNIST 手写数字识别',
        subtitle: '两个版本：154 字节纯 JS 分类器（无模型文件）与 ONNX CNN，纯浏览器端推理',
        modelTinyTitle: '154 字节版',
        modelTinyMeta: '权重含在代码里 · 测试集 95.11% · 零下载',
        modelOnnxTitle: 'ONNX CNN 版',
        modelOnnxMeta: '卷积神经网络 · 约 98% · 模型 1.7MB',
        drawHere: '在此处绘制数字',
        clear: '清除',
        predict: '识别',
        resultTitle: '识别结果',
        previewTitle: '模型输入预览 (28x28)',
        tinyTitle: '154 字节版内部可视化',
        tinyIntro: 'Miles Cranmer 用 Astra + PySR 搜出的程序，权重就藏在那串 57 字节的字符里：每个字节 <code>b</code> 以 <code>b**11 … b**20</code> 在 int64 溢出回绕下生成 10×57 权重矩阵。原帖：<a href="https://x.com/MilesCranmer/status/2137236204248764563" target="_blank" rel="noopener">x.com/MilesCranmer</a>。本页是它的纯 JS 移植，已在完整 MNIST 测试集上验证与 NumPy 原版逐张一致：9511/10000 = 95.11%（<code>node verify_tiny154.mjs</code>）。移植源码：<a href="https://github.com/fchange/minist-demo/blob/claude/mnist-onnx-website-015orcPF57tTJE7sWokVfrWQ/tiny154.js" target="_blank" rel="noopener">tiny154.js</a>。',
        gatedTitle: '六张门控导数图 X·d(d(X))',
        gatedNote: '先对图像求梯度（向下、向右两张图），再对这两张图求梯度得到六张图，最后乘回原图——墨迹只保留自己笔画附近的导数。橙色为正、蓝色为负。识别一次后这里会显示你的数字的六张图。',
        featureTitle: '57 个傅里叶特征',
        featureNote: '对六张图做逆傅里叶变换（irfftn）后取前 57 个低频分量，与权重矩阵相乘得到 10 个分数，取最小者。柱子向上为正、向下为负，悬停可看数值。',
        githubCta: '去 GitHub 点 Star',
        footerRepo: '源码在 GitHub：fchange/minist-demo，欢迎点 Star ★',
        gatedLabels: [
            '栈差 · dy 图', '栈差 · dx 图',
            '∂y · dy 图', '∂y · dx 图',
            '∂x · dy 图', '∂x · dx 图'
        ],
        alertDrawFirst: '请先绘制一个数字',
        alertEmpty: '画布为空，请绘制一个数字',
        alertOnnxNotReady: 'ONNX 模型尚未加载完成，请稍候',
        predictFailed: '预测失败: ',
        modelLoadFailed: '模型加载失败: ',
        loadingOnnx: '正在加载 ONNX 模型...',
        ortLoadFailed: 'ONNX Runtime Web 加载失败（CDN 不可达）',
        keyByte: "密钥字节 '{c}'",
        models: {
            tiny154: {
                info: '154 字节版：不下载任何模型，57 字节密钥在 int64 溢出下生成全部权重。MNIST 测试集 95.11%（9511/10000），对数字位置敏感，输入按 MNIST 方式做质心居中。',
                confidenceLabel: '与第二名的分差: ',
                distributionTitle: '各数字分数（越低越像）',
                distributionNote: '条长表示相对接近程度，数字为原始分数（不是概率）；分数最低的数字胜出。',
                previewNote: '缩放至 20x20 后按质心居中到 (14, 14)，与 MNIST 的归一化一致；这一步对 154 字节版至关重要（几何居中会掉到约 80%）。',
                techInfo: '技术栈: 纯 JavaScript（BigInt 溢出权重）| 纯浏览器端推理 | 无需服务器',
                readyText: '154 字节版已就绪（无模型文件）'
            },
            onnx: {
                info: 'ONNX CNN 版：两层卷积 + 两层全连接，准确率约 98%，首次切换时下载 1.7MB 模型。',
                confidenceLabel: '置信度: ',
                distributionTitle: '各数字概率分布',
                distributionNote: '',
                previewNote: '边界框裁剪后缩放至 20x20 几何居中，再按 (pixel/255 - 0.1307) / 0.3081 归一化。',
                techInfo: '技术栈: ONNX Runtime Web | 纯浏览器端推理 | 无需服务器',
                readyText: 'ONNX 模型已就绪'
            }
        }
    }
};

class MNISTApp {
    constructor() {
        this.canvas = document.getElementById('drawCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.previewCanvas = document.getElementById('previewCanvas');
        this.previewCtx = this.previewCanvas.getContext('2d');

        this.isDrawing = false;
        this.hasDrawn = false;
        this.model = 'tiny154';
        this.lang = 'en'; // default English; applyLanguage() restores a saved choice
        this.session = null;
        this.sessionPromise = null;
        this.loadError = null;
        this.lastTinyResult = null;

        this.init();
    }

    t() {
        return STRINGS[this.lang];
    }

    init() {
        this.setupCanvas();
        this.setupEventListeners();
        this.initProbabilityBars();
        this.initTinyVisualization();
        let saved = null;
        try { saved = localStorage.getItem('minist-demo-lang'); } catch (e) { /* ignore */ }
        this.applyLanguage(saved === 'zh' || saved === 'en' ? saved : 'en');
        // 默认 154 字节版：无需加载任何模型，打开即可识别。
        // ONNX 模型等用户切换到 CNN 版时再懒加载。
    }

    setupCanvas() {
        this.ctx.fillStyle = '#000000';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.strokeStyle = '#ffffff';
        this.ctx.lineWidth = 20;
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
    }

    setupEventListeners() {
        this.canvas.addEventListener('mousedown', (e) => this.startDrawing(e));
        this.canvas.addEventListener('mousemove', (e) => this.draw(e));
        this.canvas.addEventListener('mouseup', () => this.stopDrawing());
        this.canvas.addEventListener('mouseout', () => this.stopDrawing());

        this.canvas.addEventListener('touchstart', (e) => this.startDrawing(e));
        this.canvas.addEventListener('touchmove', (e) => this.draw(e));
        this.canvas.addEventListener('touchend', () => this.stopDrawing());

        document.getElementById('clearBtn').addEventListener('click', () => this.clearCanvas());
        document.getElementById('predictBtn').addEventListener('click', () => this.predict());

        document.querySelectorAll('.model-btn').forEach((btn) => {
            btn.addEventListener('click', () => this.setModel(btn.dataset.model));
        });
        document.querySelectorAll('.lang-btn').forEach((btn) => {
            btn.addEventListener('click', () => this.applyLanguage(btn.dataset.lang));
        });
    }

    applyLanguage(lang) {
        this.lang = lang === 'zh' ? 'zh' : 'en';
        try { localStorage.setItem('minist-demo-lang', this.lang); } catch (e) { /* ignore */ }
        document.documentElement.lang = this.lang === 'zh' ? 'zh-CN' : 'en';
        document.title = this.t().pageTitle;
        document.querySelectorAll('[data-i18n]').forEach((el) => {
            const text = this.t()[el.dataset.i18n];
            if (text) el.textContent = text;
        });
        document.querySelectorAll('[data-i18n-html]').forEach((el) => {
            const html = this.t()[el.dataset.i18nHtml];
            if (html) el.innerHTML = html;
        });
        document.querySelectorAll('.lang-btn').forEach((btn) => {
            const active = btn.dataset.lang === this.lang;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
        if (this.gatedCaptions) {
            this.gatedCaptions.forEach((caption, i) => {
                caption.textContent = this.t().gatedLabels[i];
            });
        }
        // Refresh model-dependent labels without wiping an existing result.
        this.applyModelUI(false);
        if (this.lastTinyResult) this.renderTinyVisualization(this.lastTinyResult);
    }

    async setModel(model) {
        if (model === this.model) return;
        this.model = model;
        this.applyModelUI();
        if (model === 'onnx' && !this.session) {
            await this.loadModel();
        }
        // 已经画了数字就直接用新版本重识别，方便对比两个版本。
        if (this.hasDrawn) {
            await this.predict();
        }
    }

    applyModelUI(resetResult = true) {
        const meta = this.t().models[this.model];
        document.querySelectorAll('.model-btn').forEach((btn) => {
            const active = btn.dataset.model === this.model;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
        document.getElementById('modelInfo').textContent = meta.info;
        document.getElementById('confidenceLabel').textContent = meta.confidenceLabel;
        document.getElementById('distributionTitle').textContent = meta.distributionTitle;
        document.getElementById('distributionNote').textContent = meta.distributionNote;
        document.getElementById('previewNote').textContent = meta.previewNote;
        document.getElementById('techInfo').textContent = meta.techInfo;
        document.getElementById('tinyCard').style.display =
            this.model === 'tiny154' ? '' : 'none';

        const statusDot = document.getElementById('statusDot');
        const statusText = document.getElementById('statusText');
        const predictBtn = document.getElementById('predictBtn');
        if (this.model === 'tiny154' || this.session) {
            statusDot.className = 'status-dot ready';
            statusText.textContent = meta.readyText;
            predictBtn.disabled = false;
        } else if (this.loadError) {
            statusDot.className = 'status-dot error';
            statusText.textContent = this.t().modelLoadFailed + this.loadError.message;
            predictBtn.disabled = true;
        } else {
            statusDot.className = 'status-dot loading';
            statusText.textContent = this.t().loadingOnnx;
            predictBtn.disabled = true;
        }
        // Switching model invalidates the old result; switching language does not.
        if (resetResult) this.resetResultDisplay();
    }

    resetResultDisplay() {
        document.getElementById('predictionResult').textContent = '-';
        document.getElementById('confidenceResult').textContent = '-';
        this.updateBars(new Array(10).fill(0), new Array(10).fill(''), -1);
    }

    getCoordinates(e) {
        const rect = this.canvas.getBoundingClientRect();
        const scaleX = this.canvas.width / rect.width;
        const scaleY = this.canvas.height / rect.height;

        if (e.touches) {
            return {
                x: (e.touches[0].clientX - rect.left) * scaleX,
                y: (e.touches[0].clientY - rect.top) * scaleY
            };
        }
        return {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY
        };
    }

    startDrawing(e) {
        e.preventDefault();
        this.isDrawing = true;
        const coords = this.getCoordinates(e);
        this.ctx.beginPath();
        this.ctx.moveTo(coords.x, coords.y);

        if (!this.hasDrawn) {
            this.hasDrawn = true;
            document.getElementById('canvasOverlay').classList.add('hidden');
        }
    }

    draw(e) {
        if (!this.isDrawing) return;
        e.preventDefault();

        const coords = this.getCoordinates(e);
        this.ctx.lineTo(coords.x, coords.y);
        this.ctx.stroke();
    }

    stopDrawing() {
        if (this.isDrawing) {
            this.isDrawing = false;
            this.ctx.closePath();
        }
    }

    clearCanvas() {
        this.ctx.fillStyle = '#000000';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.hasDrawn = false;
        document.getElementById('canvasOverlay').classList.remove('hidden');

        this.previewCtx.fillStyle = '#000000';
        this.previewCtx.fillRect(0, 0, 28, 28);

        this.resetResultDisplay();
        this.lastTinyResult = null;
        this.clearTinyVisualization();
    }

    initProbabilityBars() {
        const container = document.getElementById('probabilityBars');
        container.innerHTML = '';

        for (let i = 0; i < 10; i++) {
            const row = document.createElement('div');
            row.className = 'probability-row';
            row.innerHTML = `
                <span class="probability-label">${i}</span>
                <div class="probability-bar-container">
                    <div class="probability-bar" id="bar-${i}" style="width: 0%"></div>
                </div>
                <span class="probability-value" id="value-${i}"></span>
            `;
            container.appendChild(row);
        }
    }

    // widths: 0..1 条长；texts: 每行右侧显示的文字（概率或原始分数）
    updateBars(widths, texts, predictedClass = -1) {
        for (let i = 0; i < 10; i++) {
            const bar = document.getElementById(`bar-${i}`);
            const value = document.getElementById(`value-${i}`);

            bar.style.width = `${Math.max(0, Math.min(1, widths[i])) * 100}%`;
            value.textContent = texts[i];

            if (i === predictedClass) {
                bar.classList.add('highlight');
            } else {
                bar.classList.remove('highlight');
            }
        }
    }

    // 画布 -> 28x28 原始墨迹强度（0..255，Float32Array(784)），并更新预览。
    // 两个版本的归一化不同：
    //   tiny154: 紧贴边界框缩放到 20x20，再按质心居中到 (14,14)（MNIST 方式）
    //   onnx:    带边距裁剪、几何居中（与原版行为一致，归一化在 predict 里做）
    preprocessRaw() {
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = 28;
        tempCanvas.height = 28;
        const tempCtx = tempCanvas.getContext('2d');

        const imageData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        const padding = this.model === 'tiny154' ? 4 : 20;
        const bounds = this.getBoundingBox(imageData, padding);
        if (!bounds) return null;

        const sourceWidth = bounds.maxX - bounds.minX;
        const sourceHeight = bounds.maxY - bounds.minY;
        const scale = 20 / Math.max(sourceWidth, sourceHeight);
        const scaledWidth = sourceWidth * scale;
        const scaledHeight = sourceHeight * scale;
        const offsetX = (28 - scaledWidth) / 2;
        const offsetY = (28 - scaledHeight) / 2;

        tempCtx.fillStyle = '#000000';
        tempCtx.fillRect(0, 0, 28, 28);
        tempCtx.drawImage(
            this.canvas,
            bounds.minX, bounds.minY, sourceWidth, sourceHeight,
            offsetX, offsetY, scaledWidth, scaledHeight
        );

        const scaled = tempCtx.getImageData(0, 0, 28, 28);
        let raw = new Float32Array(784);
        for (let i = 0; i < 784; i++) raw[i] = scaled.data[i * 4];

        if (this.model === 'tiny154') {
            raw = this.recenterByCenterOfMass(raw);
        }
        this.drawPreview(raw);
        return raw;
    }

    // 把墨迹质心平移到 (14, 14)。MNIST 测试集的质心都在 (14,14) 半个像素内，
    // 154 字节版对位置极敏感：模拟实验里几何居中只有约 80%，质心居中恢复到 95.11%。
    recenterByCenterOfMass(raw) {
        let sum = 0, cy = 0, cx = 0;
        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                const v = raw[y * 28 + x];
                sum += v;
                cy += v * y;
                cx += v * x;
            }
        }
        if (sum === 0) return raw;
        const dy = Math.round(14 - cy / sum);
        const dx = Math.round(14 - cx / sum);
        if (dy === 0 && dx === 0) return raw;

        const out = new Float32Array(784);
        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                const sy = y - dy, sx = x - dx;
                if (sy >= 0 && sy < 28 && sx >= 0 && sx < 28) {
                    out[y * 28 + x] = raw[sy * 28 + sx];
                }
            }
        }
        return out;
    }

    drawPreview(raw) {
        const img = this.previewCtx.createImageData(28, 28);
        for (let i = 0; i < 784; i++) {
            const v = Math.max(0, Math.min(255, raw[i]));
            img.data[i * 4] = v;
            img.data[i * 4 + 1] = v;
            img.data[i * 4 + 2] = v;
            img.data[i * 4 + 3] = 255;
        }
        this.previewCtx.putImageData(img, 0, 0);
    }

    getBoundingBox(imageData, padding) {
        const data = imageData.data;
        const width = imageData.width;
        const height = imageData.height;

        let minX = width, minY = height, maxX = 0, maxY = 0;
        let hasContent = false;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const idx = (y * width + x) * 4;
                if (data[idx] > 10 || data[idx + 1] > 10 || data[idx + 2] > 10) {
                    hasContent = true;
                    minX = Math.min(minX, x);
                    minY = Math.min(minY, y);
                    maxX = Math.max(maxX, x);
                    maxY = Math.max(maxY, y);
                }
            }
        }

        if (!hasContent) return null;

        return {
            minX: Math.max(0, minX - padding),
            minY: Math.max(0, minY - padding),
            maxX: Math.min(width, maxX + padding),
            maxY: Math.min(height, maxY + padding)
        };
    }

    // ONNX Runtime Web 也懒加载：默认的 154 字节版不下载任何东西，
    // 切到 CNN 版时才拉 CDN 脚本和 1.7MB 模型。
    loadOrtRuntime() {
        if (typeof ort !== 'undefined') return Promise.resolve();
        if (!this.ortPromise) {
            this.ortPromise = new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.16.3/dist/ort.min.js';
                script.onload = resolve;
                script.onerror = () => {
                    this.ortPromise = null;
                    reject(new Error(this.t().ortLoadFailed));
                };
                document.head.appendChild(script);
            });
        }
        return this.ortPromise;
    }

    loadModel() {
        if (this.sessionPromise) return this.sessionPromise;
        this.sessionPromise = (async () => {
            try {
                await this.loadOrtRuntime();
                this.session = await ort.InferenceSession.create('./mnist.onnx');
                this.loadError = null;
                console.log('MNIST ONNX model loaded');
            } catch (error) {
                console.error('Model failed to load:', error);
                this.sessionPromise = null; // allow retry
                this.loadError = error;
            }
            if (this.model === 'onnx') this.applyModelUI(false);
        })();
        return this.sessionPromise;
    }

    softmax(arr) {
        const max = Math.max(...arr);
        const exp = arr.map(x => Math.exp(x - max));
        const sum = exp.reduce((a, b) => a + b, 0);
        return exp.map(x => x / sum);
    }

    async predict() {
        if (!this.hasDrawn) {
            alert(this.t().alertDrawFirst);
            return;
        }
        const raw = this.preprocessRaw();
        if (!raw) {
            alert(this.t().alertEmpty);
            return;
        }
        try {
            if (this.model === 'tiny154') {
                this.predictTiny(raw);
            } else {
                await this.predictOnnx(raw);
            }
        } catch (error) {
            console.error('预测失败:', error);
            alert(this.t().predictFailed + error.message);
        }
    }

    predictTiny(raw) {
        const result = Tiny154.predict(raw);
        this.lastTinyResult = result;
        document.getElementById('predictionResult').textContent = result.prediction;
        document.getElementById('confidenceResult').textContent =
            Math.round(result.margin).toString();

        const min = Math.min(...result.scores);
        const max = Math.max(...result.scores);
        const span = max - min || 1;
        // 分数越低条越长：最像的数字满格，最不像的为 0。
        const widths = result.scores.map(s => (max - s) / span);
        const texts = result.scores.map(s => Math.round(s).toString());
        this.updateBars(widths, texts, result.prediction);

        this.renderTinyVisualization(result);
        console.log('154字节版预测:', result.prediction, '分差:', result.margin);
    }

    async predictOnnx(raw) {
        if (!this.session) {
            await this.loadModel();
        }
        if (!this.session) {
            alert(this.t().alertOnnxNotReady);
            return;
        }

        const mean = 0.1307;
        const std = 0.3081;
        const input = new Float32Array(784);
        for (let i = 0; i < 784; i++) {
            input[i] = (raw[i] / 255.0 - mean) / std;
        }

        const inputTensor = new ort.Tensor('float32', input, [1, 1, 28, 28]);
        const feeds = { [this.session.inputNames[0]]: inputTensor };
        const results = await this.session.run(feeds);
        const logits = Array.from(results[this.session.outputNames[0]].data);
        const probabilities = this.softmax(logits);

        let predictedClass = 0;
        for (let i = 1; i < 10; i++) {
            if (probabilities[i] > probabilities[predictedClass]) predictedClass = i;
        }

        document.getElementById('predictionResult').textContent = predictedClass;
        document.getElementById('confidenceResult').textContent =
            `${(probabilities[predictedClass] * 100).toFixed(1)}%`;
        this.updateBars(
            probabilities,
            probabilities.map(p => `${(p * 100).toFixed(1)}%`),
            predictedClass
        );
        console.log('ONNX 版预测:', predictedClass, '置信度:', probabilities[predictedClass]);
    }

    // ---- 154 字节版内部可视化 ----

    initTinyVisualization() {
        document.getElementById('tinyProgram').textContent = Tiny154.PROGRAM;

        const mapsContainer = document.getElementById('gatedMaps');
        mapsContainer.innerHTML = '';
        this.gatedCaptions = [];
        this.gatedCanvases = this.t().gatedLabels.map((label) => {
            const wrap = document.createElement('figure');
            wrap.className = 'gated-map';
            const canvas = document.createElement('canvas');
            canvas.width = 28;
            canvas.height = 28;
            const caption = document.createElement('figcaption');
            caption.textContent = label;
            this.gatedCaptions.push(caption);
            wrap.appendChild(canvas);
            wrap.appendChild(caption);
            mapsContainer.appendChild(wrap);
            return canvas;
        });

        const barsContainer = document.getElementById('featureBars');
        barsContainer.innerHTML = '';
        this.featureBarEls = [];
        for (let i = 0; i < 57; i++) {
            const col = document.createElement('div');
            col.className = 'feature-col';
            const bar = document.createElement('div');
            bar.className = 'feature-bar';
            col.appendChild(bar);
            barsContainer.appendChild(col);
            this.featureBarEls.push(bar);
        }
        this.clearTinyVisualization();
    }

    clearTinyVisualization() {
        if (!this.gatedCanvases) return;
        this.gatedCanvases.forEach((canvas) => {
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#111827';
            ctx.fillRect(0, 0, 28, 28);
        });
        this.featureBarEls.forEach((bar, i) => {
            bar.style.height = '0%';
            bar.style.bottom = '50%';
            bar.className = 'feature-bar';
            bar.title = `f[${i}]`;
        });
    }

    renderTinyVisualization(result) {
        // 六张门控导数图：全局统一归一化，正=橙、负=蓝。
        let maxAbs = 0;
        result.maps.forEach((map) => {
            for (let i = 0; i < map.length; i++) {
                maxAbs = Math.max(maxAbs, Math.abs(map[i]));
            }
        });
        maxAbs = maxAbs || 1;
        result.maps.forEach((map, idx) => {
            const ctx = this.gatedCanvases[idx].getContext('2d');
            const img = ctx.createImageData(28, 28);
            for (let i = 0; i < 784; i++) {
                const t = map[i] / maxAbs; // -1..1
                const a = Math.abs(t);
                // 背景 #111827，正值混向橙色，负值混向蓝色
                const target = t >= 0 ? [245, 158, 11] : [56, 189, 248];
                img.data[i * 4] = 17 + (target[0] - 17) * a;
                img.data[i * 4 + 1] = 24 + (target[1] - 24) * a;
                img.data[i * 4 + 2] = 39 + (target[2] - 39) * a;
                img.data[i * 4 + 3] = 255;
            }
            ctx.putImageData(img, 0, 0);
        });

        // 57 个特征：以中线为零点，正向上、负向下。
        const fMax = Math.max(...result.features.map(Math.abs)) || 1;
        result.features.forEach((v, i) => {
            const bar = this.featureBarEls[i];
            const h = Math.abs(v) / fMax * 50; // 占容器高度百分比（半边）
            bar.style.height = `${h}%`;
            bar.style.bottom = v >= 0 ? '50%' : `${50 - h}%`;
            bar.className = 'feature-bar' + (v >= 0 ? ' pos' : ' neg');
            bar.title = `f[${i}] = ${v.toFixed(2)} (${this.t().keyByte.replace('{c}', Tiny154.KEY[i])})`;
        });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new MNISTApp();
});
