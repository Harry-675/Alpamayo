# Alpamayo Web Demo

内部演示台：时间轴选帧 → 预测轨迹 / VQA。

## 前置

1. 已配置 `a1_5_venv`，本地模型在  
   `/mnt/vepfs/share/gw00367839/Documents/models/Alpamayo-1.5-10B`
2. Qwen3-VL-8B Instruct 侧车文件（替代 gated Cosmos-Reason2）已在 HF cache
3. Clip 数据在 `/mnt/vepfs/share/gw00367839/Data/clips`

## 1. 预处理缓存

```bash
source a1_5_venv/bin/activate
cd /mnt/vepfs/share/gw00367839/Documents/alpamayo1.5

# 全部 clip
python scripts/prepare_clip_cache.py

# 或单个
python scripts/prepare_clip_cache.py --clip-id YR-C01-11732_20251125_133946
```

缓存输出：`/mnt/vepfs/share/gw00367839/Data/alpamayo_web_cache/<clip_id>/`

## 2. 启动服务

```bash
source a1_5_venv/bin/activate
cd /mnt/vepfs/share/gw00367839/Documents/alpamayo1.5
uvicorn webapp.server:app --host 0.0.0.0 --port 7860
```

浏览器打开：`http://<host>:7860/`

首次启动会加载模型到 GPU（约 20GB+），请耐心等待日志出现 `Model ready.`。

## 相机映射

| Alpamayo | Clip 目录 |
|----------|-----------|
| 0 Front left | camera_5 |
| 1 Front | camera_1 |
| 2 Front right | camera_3 |
| 6 Front tele | traffic_2 |

## API 摘要

- `GET /api/clips`
- `GET /api/clips/{id}/meta`
- `GET /api/clips/{id}/preview?t0_us=&cam=`
- `POST /api/infer/trajectory` `{clip_id,t0_us,nav_text?}`
- `POST /api/infer/vqa` `{clip_id,t0_us,question}`

`nav_text` 可选：填入导航指令后，轨迹会条件化生成；留空则无指令自由预测。

单并发：推理进行中再次请求返回 HTTP 409。

## 3. OpenAI 兼容 VQA 服务（供 VLM_Infer 调用）

独立进程，默认端口 **7861**（与演示台 7860 分离）：

```bash
source a1_5_venv/bin/activate
cd /mnt/vepfs/share/gw00367839/Documents/alpamayo1.5
CUDA_VISIBLE_DEVICES=0 uvicorn webapp.openai_server:app --host 0.0.0.0 --port 7861
```

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`（仅单图 VQA：最后一条 user 文本 + base64 `data:image`）
- 单图会 repeat×4 帧，`camera_indices=[1]`；`stream=true` 时为假 SSE
- 忙时返回 HTTP 409

`VLM_Infer` 侧在 `config/web_llm_presets.yaml` 增加 preset，`base_url: http://127.0.0.1:7861/v1`，`image_transport: base64`。
