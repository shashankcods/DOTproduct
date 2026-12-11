# D.O.T Product

A locally trained **decoder-only Transformer language model** built using PyTorch. The model is designed to generate conversational responses by learning from tokenized dialogue data. This project implements the core components of modern language models from scratch, including tokenization, attention mechanisms, transformer blocks, training pipelines, and probabilistic text generation.

The goal of the project is to gain a practical understanding of how transformer-based language models work internally while building a lightweight conversational model that can be trained and run locally.

---

## Features

### Byte-Level BPE Tokenization
- Uses **ByteLevelBPETokenizer** for subword tokenization.
- Loads vocabulary and merge rules from `vocab.json` and `merges.txt`.
- Converts conversational text into token IDs for training and inference.

### Efficient Dataset Handling
- Training tokens are stored using **NumPy memmap (`tokens.bin`)**.
- Allows training on large token datasets without loading everything into memory.
- Random sequence sampling is used to generate training batches.

### Context Window Training
- Fixed context window of **256 tokens**.
- Model learns using **autoregressive next-token prediction**.

---

## Transformer Architecture

The model implements a **decoder-only GPT-style transformer**.

### Embeddings
- Token embeddings
- Sinusoidal positional encoding based on the formulation from *Attention Is All You Need*, but with a frequency base of **100,000** instead of the paper's 10,000. The saved weights were trained with this value, so changing it requires retraining.

### Multi-Head Self Attention
Custom implementation including:
- Query, Key, Value projections
- Scaled dot-product attention
- Causal masking for autoregressive generation
- Multi-head attention aggregation

### Feed Forward Network
Each transformer block includes a feed-forward network with:
- Linear expansion layer
- GELU activation
- Dropout regularization
- Linear projection back to model dimension

### Transformer Blocks
Each block consists of:
- Layer normalization
- Multi-head self-attention
- Residual connections
- Feed-forward network

### Model Configuration
- Transformer layers: **10**
- Hidden dimension (`d_model`): **384**
- Attention heads: **8**
- Context length: **256 tokens**
- Vocabulary size: **16,000** tokens
- Parameters: **~30M** (30,037,120; the input embedding and output layer are not weight-tied)

---

## Training Pipeline

The model is trained using **autoregressive next-token prediction**.

### Training Setup
- Optimizer: **AdamW**
- Learning rate: **2e-4**
- Weight decay: **0.01**
- Loss function: **CrossEntropyLoss**
- Training steps: **70,000**

### Training Process
1. Random token batches are sampled from the dataset.
2. Sequences are passed through the transformer.
3. The model predicts the probability distribution of the next token.
4. Cross entropy loss is computed between predicted tokens and ground truth.
5. Gradients are backpropagated and model weights are updated.

Model weights are saved to:


model_weights.pth


---

## Text Generation

The model generates responses using **autoregressive decoding**.

### Sampling Techniques
- **Temperature scaling** to control randomness.
- **Repetition penalty** to discourage repeating tokens from the last 40 generated (positive logits are divided by the penalty, negative ones multiplied).
- **Top-K sampling** to restrict predictions to the most probable tokens.
- **Top-P (nucleus) sampling** to dynamically filter the probability distribution.

### Token Filtering
Certain undesirable tokens and sequences are suppressed during generation to improve output quality.

### Conversation Formatting
Prompts are formatted as:


```
<start_convo>
user:
model:
```


Generation stops when:
- a new `user:` token is generated
- an `<end_convo>` token appears

---

## GPU Support

The model **requires an NVIDIA GPU with CUDA**. If PyTorch can't find one, `start.py` and `server.py` exit at startup with an error instead of falling back to the CPU, which is about 5x slower to train (measured on an RTX 4050 laptop GPU: ~1.4 s vs ~6.6 s per training step).

Make sure the installed PyTorch build has CUDA support:

```text
python -c "import torch; print(torch.cuda.is_available())"
```

Example startup output:

```text
CUDA available: True
NVIDIA GeForce RTX 4050 Laptop GPU
Using device: CUDA
```

## Project Structure

```
project-root/
│
├── backend/
│   ├── tokenizer/
│   │   ├── vocab.json
│   │   └── merges.txt
│   ├── data/
│   │   └── tokens.bin
│   ├── model_weights.pth
│   ├── start.py          # model, training loop and terminal chatbot
│   ├── server.py         # FastAPI server for the web frontend
│   ├── tokenizer.py
│   └── tokenized_dataset.py
│
└── frontend/             # React + Vite chat UI
```

The tokenizer files, `tokens.bin` and `model_weights.pth` are git-ignored, so they must be generated or copied in locally.


## Running the Project

Run the backend commands from inside `backend/`: `start.py` loads the tokenizer, dataset and weights with relative paths.

### 1. Train the Model
```text
cd backend
python start.py
```
If `model_weights.pth` already exists, the model will load the saved weights instead of retraining.

### 2. Run the Interactive Chatbot

After the model loads, `start.py` starts a chat in the terminal:

```text
You: hello
Model: ...
```

To exit the program:

```text
exit
```

### 3. Run the Web App

Start the API server (it needs an existing `model_weights.pth`):

```text
cd backend
python server.py
```

It serves `POST /generate` on `http://127.0.0.1:8001`, taking `{"prompt": "..."}` and returning `{"response": "..."}`.

In a second terminal, start the frontend:

```text
cd frontend
npm install
npm run dev
```

Open the URL Vite prints (normally `http://localhost:5173`). The server only accepts browser requests from ports 5173 and 5174.

## Purpose

This project was created to understand the internal mechanics of **transformer-based language models** by implementing the major components manually, including tokenization, positional encoding, multi-head attention, transformer blocks, autoregressive training, and probabilistic text generation.
