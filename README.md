# リアルタイム文字起こし＆翻訳 Web アプリ

マイクからの音声をリアルタイムで文字起こし（Whisper）し、選択した言語に翻訳（translategemma:12b）するWebアプリケーション。

## 特徴

- 🎤 **リアルタイム文字起こし** — faster-whisper (large-v3-turbo) による高速GPU推論
- 🌐 **AI翻訳** — Ollama translategemma:12b による高品質翻訳
- 🎨 **GlassUI デザイン** — Apple風すりガラス効果のモダンUI
- 🐳 **Docker Compose** — GPU パススルー対応の簡単デプロイ
- 🔇 **ハルシネーション対策** — 5層フィルタで誤認識を抑制
- ⚡ **無音検出分割** — 自然な文の区切りで処理

## 対応言語

日本語 / English / 中文 / 한국어 / Français / Deutsch / Español / Português / Русский / Italiano

## セットアップ

```bash
# 1. コンテナのビルド＆起動
docker compose up -d

# 2. 翻訳モデルの取得（初回のみ、約8GB）
docker compose exec ollama ollama pull translategemma:12b

# 3. ブラウザでアクセス
open http://localhost:8000
```

## 構成

```
├── backend/
│   ├── main.py              # FastAPI + WebSocket サーバー
│   ├── transcriber.py       # faster-whisper ラッパー
│   ├── translator.py        # Ollama translategemma:12b
│   └── requirements.txt
├── frontend/
│   ├── index.html           # メインページ
│   ├── style.css            # GlassUI テーマ
│   ├── app.js               # WebSocket + AudioWorklet
│   └── audio-processor.js   # マイク→PCM変換
├── Dockerfile               # NVIDIA CUDA ベース
└── docker-compose.yml       # GPU パススルー構成
```

## 環境変数

| 変数 | デフォルト | 説明 |
|------|-----------|------|
| `WHISPER_MODEL` | `large-v3` | Whisperモデル |
| `WHISPER_DEVICE` | `cuda` | 推論デバイス |
| `WHISPER_COMPUTE_TYPE` | `float16` | 計算精度 |
| `OLLAMA_MODEL` | `translategemma:12b` | 翻訳モデル |

## 必要環境

- Docker + Docker Compose
- NVIDIA GPU + NVIDIA Container Toolkit
- 16GB+ VRAM 推奨
