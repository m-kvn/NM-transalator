
# NM transalator

## Arabic-to-English API

The async `POST /translate` endpoint accepts an Arabic word or sentence and
returns an English translation. The API loads the pretrained
[Helsinki-NLP Arabic-to-English model](https://huggingface.co/Helsinki-NLP/opus-mt-ar-en)
at startup, downloading the model files on the first run. It uses an NVIDIA GPU
when CUDA is available to PyTorch and falls back to CPU. The training scripts
below are independent of the API.

### Run in Docker on an NVIDIA GPU

On the GPU server, install a compatible NVIDIA driver and configure the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The image includes CUDA 12.6 and runs one API worker with one model copy. The
worker translates one request at a time. Budget at least 2 GB of free VRAM per
container. This is an estimate, and Docker does not reserve or cap GPU memory.

```sh
docker build -t nm-translator:cuda .
docker run --rm --gpus device=0 -p 8000:8000 \
  -v nm-translator-model:/model-cache nm-translator:cuda
```

Use `device=0` for the first NVIDIA GPU. The named volume caches the model after
the first download. The API listens on port 8000 when the model is loaded.

### Run directly with Python

Use a fresh Python environment for the API. On a GPU server, install the
[CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) for your
system before installing the remaining API dependencies.

```sh
python -m pip install -r requirements-api.txt
python -m uvicorn translation_api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` on the server to try the endpoint, or replace
`localhost` with the server's address when calling it from another machine.
The API has no built-in authentication.

```http
POST /translate HTTP/1.1
Host: localhost:8000
Content-Type: application/json

{"text":"مرحبا"}
```

Example response:

```json
{"translation":"Hey."}
```

The endpoint returns HTTP 422 for empty text, text over 2,000 characters, or
input that exceeds the model's token limit.

## Original training project

**This is a PyTorch implementation of an Arabic to English Neural Machine Translation built using Transformers architecture ([Attention Is All You Need](https://arxiv.org/pdf/1706.03762.pdf))**

## Why Arabic→English is Hard
Arabic is morphologically rich — one word can express 
what takes a full sentence in English. It's also right-to-left
with complex root-based derivation. Standard seq2seq models 
struggle with this — Transformers handle it better due to 
attention mechanisms capturing long-range dependencies.

## Model Architecture
- Custom Transformer (Attention Is All You Need)
- 3 encoder + 3 decoder layers
- 8 attention heads
- Embedding size: 256
- Trained from scratch — no pretrained weights

# Setup and Requirements
**1. CUDA:**
<br/>
install [CUDA](https://developer.nvidia.com/cuda-downloads) before installing the required packages or check if it is already installed 
<br/>
<br/>
**2. Install requirements:**
```
pip install -r requirements.txt
```
`if you have problem with CUDA package try this:`
```
conda install -q pytorch torchvision cudatoolkit=11 -c pytorch-nightly
```

# Data

**Arabic to English Translation Sentences :**

[Arabic to English Translation Sentences](https://www.kaggle.com/samirmoustafa/arabic-to-english-translation-sentences) is a dataset for machine translation between English  and Arabic.

# Training

**1. Training**
```
$ python translate.py
```
**2. Regularization**
### Hyperparameters :
```python
BATCH_SIZE = 16
learning_rate = 0.0001
num_epochs = 30

num_heads = 8
num_encoder_layers = 3
num_decoder_layers = 3

max_len= 230
dropout = 0.4
embedding_size= 256
```
### Before regularization :
![image](img/output1.png)
<br/>

### After regularization :
![image](img/output.png)
<br/>

# Results
```
"I'm ready" -> 'أنا مستعد'
"i'm lucky"  -> 'انا محظوظ'
"I'm sad" -> 'أنا حزين'

```

