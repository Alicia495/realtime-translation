/**
 * Real-time Transcription & Translation App
 * Handles mic capture, WebSocket communication, and UI updates.
 */

class TranslationApp {
    constructor() {
        // State
        this.isRecording = false;
        this.ws = null;
        this.audioContext = null;
        this.workletNode = null;
        this.stream = null;
        this.analyser = null;
        this.animationId = null;

        // DOM elements
        this.micBtn = document.getElementById('micBtn');
        this.micIcon = document.getElementById('micIcon');
        this.stopIcon = document.getElementById('stopIcon');
        this.micPulse = document.getElementById('micPulse');
        this.micLabel = document.getElementById('micLabel');
        this.statusDot = document.getElementById('statusDot');
        this.statusText = document.getElementById('statusText');
        this.sourceLang = document.getElementById('sourceLang');
        this.targetLang = document.getElementById('targetLang');
        this.swapLangs = document.getElementById('swapLangs');
        this.transcriptionOutput = document.getElementById('transcriptionOutput');
        this.translationOutput = document.getElementById('translationOutput');
        this.clearTranscription = document.getElementById('clearTranscription');
        this.clearTranslation = document.getElementById('clearTranslation');
        this.visualizer = document.getElementById('visualizer');
        this.audioCanvas = document.getElementById('audioCanvas');

        this.canvasCtx = this.audioCanvas.getContext('2d');

        this.init();
    }

    init() {
        // Event listeners
        this.micBtn.addEventListener('click', () => this.toggleRecording());
        this.swapLangs.addEventListener('click', () => this.swapLanguages());
        this.sourceLang.addEventListener('change', () => this.sendConfig());
        this.targetLang.addEventListener('change', () => this.sendConfig());
        this.clearTranscription.addEventListener('click', () => this.clearPanel('transcription'));
        this.clearTranslation.addEventListener('click', () => this.clearPanel('translation'));

        // Resize canvas
        this.resizeCanvas();
        window.addEventListener('resize', () => this.resizeCanvas());
    }

    resizeCanvas() {
        const rect = this.audioCanvas.parentElement.getBoundingClientRect();
        this.audioCanvas.width = rect.width - 32;
        this.audioCanvas.height = 50;
    }

    async toggleRecording() {
        if (this.isRecording) {
            this.stopRecording();
        } else {
            await this.startRecording();
        }
    }

    async startRecording() {
        try {
            this.setStatus('connecting', 'マイクに接続中...');

            // Get microphone stream
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    sampleRate: 16000,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true,
                },
            });

            // Create audio context
            this.audioContext = new AudioContext({ sampleRate: 16000 });

            // Load AudioWorklet
            await this.audioContext.audioWorklet.addModule('/static/audio-processor.js');

            // Create nodes
            const source = this.audioContext.createMediaStreamSource(this.stream);
            this.workletNode = new AudioWorkletNode(this.audioContext, 'audio-processor');

            // Analyser for visualization
            this.analyser = this.audioContext.createAnalyser();
            this.analyser.fftSize = 256;
            source.connect(this.analyser);

            // Connect WebSocket
            this.connectWebSocket();

            // Handle audio data from worklet
            this.workletNode.port.onmessage = (event) => {
                if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                    const float32Data = event.data;
                    this.ws.send(float32Data.buffer);
                }
            };

            // Connect audio pipeline
            source.connect(this.workletNode);
            this.workletNode.connect(this.audioContext.destination);

            // Update UI
            this.isRecording = true;
            this.updateMicUI(true);
            this.visualizer.classList.remove('hidden');
            this.startVisualization();
            this.setStatus('recording', '録音中...');

        } catch (err) {
            console.error('Failed to start recording:', err);
            if (err.name === 'NotAllowedError') {
                this.setStatus('error', 'マイクの使用が許可されていません');
            } else {
                this.setStatus('error', `エラー: ${err.message}`);
            }
        }
    }

    stopRecording() {
        // Stop audio worklet
        if (this.workletNode) {
            this.workletNode.disconnect();
            this.workletNode = null;
        }

        // Stop media stream
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }

        // Close audio context
        if (this.audioContext) {
            this.audioContext.close();
            this.audioContext = null;
        }

        // Close WebSocket
        if (this.ws) {
            this.ws.close();
            this.ws = null;
        }

        // Stop visualization
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = null;
        }

        // Update UI
        this.isRecording = false;
        this.updateMicUI(false);
        this.visualizer.classList.add('hidden');
        this.setStatus('ready', '準備完了');
    }

    connectWebSocket() {
        const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${location.host}/ws`;

        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            console.log('WebSocket connected');
            this.sendConfig();
        };

        this.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleMessage(data);
            } catch (err) {
                console.error('Failed to parse message:', err);
            }
        };

        this.ws.onclose = () => {
            console.log('WebSocket closed');
            if (this.isRecording) {
                this.setStatus('error', '接続が切れました');
                // Try to reconnect after a delay
                setTimeout(() => {
                    if (this.isRecording) {
                        this.connectWebSocket();
                    }
                }, 2000);
            }
        };

        this.ws.onerror = (err) => {
            console.error('WebSocket error:', err);
            this.setStatus('error', 'WebSocket エラー');
        };
    }

    sendConfig() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'config',
                source_lang: this.sourceLang.value,
                target_lang: this.targetLang.value,
            }));
        }
    }

    handleMessage(data) {
        switch (data.type) {
            case 'transcription':
                this.addTextEntry(this.transcriptionOutput, data.text);
                break;

            case 'translation':
                this.addTextEntry(this.translationOutput, data.text);
                break;

            case 'config_ack':
                console.log('Config acknowledged:', data);
                break;

            default:
                console.log('Unknown message type:', data.type);
        }
    }

    addTextEntry(container, text) {
        // Remove placeholder if present
        const placeholder = container.querySelector('.placeholder-text');
        if (placeholder) {
            placeholder.remove();
        }

        const entry = document.createElement('div');
        entry.className = 'text-entry';
        entry.textContent = text;
        container.appendChild(entry);

        // Auto-scroll to bottom
        container.scrollTop = container.scrollHeight;
    }

    clearPanel(type) {
        if (type === 'transcription') {
            this.transcriptionOutput.innerHTML = '<div class="placeholder-text">マイクボタンを押して録音を開始してください</div>';
        } else {
            this.translationOutput.innerHTML = '<div class="placeholder-text">翻訳結果がここに表示されます</div>';
        }
    }

    swapLanguages() {
        const srcVal = this.sourceLang.value;
        const tgtVal = this.targetLang.value;
        this.sourceLang.value = tgtVal;
        this.targetLang.value = srcVal;
        this.sendConfig();

        // Animate swap button
        this.swapLangs.style.transform = 'rotate(180deg)';
        setTimeout(() => {
            this.swapLangs.style.transform = '';
        }, 300);
    }

    updateMicUI(recording) {
        if (recording) {
            this.micBtn.classList.add('recording');
            this.micIcon.classList.add('hidden');
            this.stopIcon.classList.remove('hidden');
            this.micLabel.textContent = 'タップして停止';
            this.statusDot.classList.add('recording');
        } else {
            this.micBtn.classList.remove('recording');
            this.micIcon.classList.remove('hidden');
            this.stopIcon.classList.add('hidden');
            this.micLabel.textContent = 'タップして録音';
            this.statusDot.classList.remove('recording');
        }
    }

    setStatus(type, text) {
        this.statusText.textContent = text;
        this.statusDot.classList.remove('recording', 'error');

        if (type === 'recording') {
            this.statusDot.classList.add('recording');
        } else if (type === 'error') {
            this.statusDot.classList.add('error');
        }
    }

    startVisualization() {
        if (!this.analyser) return;

        const bufferLength = this.analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);
        const canvas = this.audioCanvas;
        const ctx = this.canvasCtx;
        const width = canvas.width;
        const height = canvas.height;

        const draw = () => {
            this.animationId = requestAnimationFrame(draw);
            this.analyser.getByteFrequencyData(dataArray);

            ctx.clearRect(0, 0, width, height);

            const barWidth = (width / bufferLength) * 2;
            let x = 0;

            for (let i = 0; i < bufferLength; i++) {
                const barHeight = (dataArray[i] / 255) * height;

                // Gradient colors matching the theme
                const hue = 220 + (i / bufferLength) * 80; // Blue to purple
                const alpha = 0.4 + (dataArray[i] / 255) * 0.6;
                ctx.fillStyle = `hsla(${hue}, 80%, 65%, ${alpha})`;

                const y = (height - barHeight) / 2;
                ctx.beginPath();
                ctx.roundRect(x, y, barWidth - 1, barHeight, 2);
                ctx.fill();

                x += barWidth;
            }
        };

        draw();
    }
}

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.app = new TranslationApp();
});
