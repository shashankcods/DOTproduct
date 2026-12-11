import torch 
import torch.nn as nn 
import torch.nn.functional as F # for softmax() and argmax()
from torch.optim import AdamW 
import re

from tokenizers import ByteLevelBPETokenizer

print("CUDA available:", torch.cuda.is_available())

# GPU only: on CPU, training is ~5x slower (days instead of about a day) and replies take seconds
if not torch.cuda.is_available():
    raise SystemExit(
        "No CUDA GPU found. This model needs an NVIDIA GPU with a CUDA-enabled PyTorch build "
        "(check with: python -c \"import torch; print(torch.cuda.is_available())\")."
    )

print(torch.cuda.get_device_name(0))

device = torch.device("cuda")
print("Using device:", str(device).upper())

# chars = sorted(list(set(text)))
# vocab_size = len(chars)

# token_to_id = {ch:i for i,ch in enumerate(chars)}
# id_to_token = {i:ch for i,ch in enumerate(chars)}

# data = torch.tensor([token_to_id[c] for c in text], dtype=torch.long) 

import numpy as np

tokenizer = ByteLevelBPETokenizer(
    "tokenizer/vocab.json",
    "tokenizer/merges.txt"
)

vocab_size = tokenizer.get_vocab_size()

data = np.memmap(
    "data/tokens.bin",
    dtype=np.uint16,
    mode="r"
)

block_size = 256                                                       
batch_size = 32

def get_batch():

    ix = torch.randint(len(data) - block_size - 1, (batch_size,))

    x = torch.stack([
        torch.from_numpy(data[i:i+block_size].astype(np.int64))
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(data[i+1:i+block_size+1].astype(np.int64))
        for i in ix
    ])

    return x, y

class PositionEncoding(nn.Module):

    def __init__(self, d_model, max_len):
        # d_model = dimension of transformer, number of embeddings per token
        # max_len = max length of phrases

        super().__init__()

        pe = torch.zeros(max_len, d_model) # creates a matrix of zeroes
        position = torch.arange(start = 0, end = max_len, step = 1).float().unsqueeze(1) # unsqueeze list into matrix

        embedding_index = torch.arange(start = 0, end = d_model, step = 2).float() # embedding index used is 2i anyway
        div_term = 1/torch.tensor(100000.0)**(embedding_index/d_model)

        # position encoding equations (from "Attention is all you need")
        # PE(pos, 2i)   = sin(pos / base^(2i/d_model))
        # PE(pos, 2i+1) = cos(pos / base^(2i/d_model))
        # the paper uses base = 10000; this model was trained with base = 100000, so keep it
        # unchanged or the saved weights in model_weights.pth will no longer match
        
        pe[:, 0::2] = torch.sin(position * div_term) # every alt column has sin values, starting with the 1st
        pe[:, 1::2] = torch.cos(position * div_term) # the same but w cos and from 2nd

        self.register_buffer('pe', pe) # so that not treated as a parameter and moves with the model
    
    def forward(self, word_embeddings):
        seq_len = word_embeddings.size(1)
        return word_embeddings + self.pe[:seq_len, :].unsqueeze(0)

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads=8):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        assert self.head_dim * num_heads == d_model

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):

        B, T, C = x.shape

        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        # split heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # attention scores
        sims = torch.matmul(q, k.transpose(-2, -1))
        sims = sims / (self.head_dim ** 0.5)

        if mask is not None:
            sims = sims.masked_fill(mask, -1e9)

        weights = F.softmax(sims, dim=-1)

        out = torch.matmul(weights, v)

        # combine heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.W_o(out)

        return out

class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.dropout1 = nn.Dropout(0.1)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x, mask):

        norm_x = self.ln1(x)
        attn = self.attn(norm_x, mask=mask)
        x = x + self.dropout1(attn)

        norm_x = self.ln2(x)
        ff = self.ff(norm_x)
        x = x + self.dropout2(ff)

        return x

class DecoderOnlyTranformer(nn.Module):
    
    def __init__(self, num_tokens, d_model, max_len):
        super().__init__()

        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)

        self.we = nn.Embedding(num_embeddings = num_tokens, embedding_dim = d_model)
        self.pe = PositionEncoding(d_model = d_model, max_len = max_len)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len)
        )

        num_layers = 10

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads=8) for _ in range(num_layers)]
        )

        self.fc_layer = nn.Linear(in_features = d_model, out_features = num_tokens)
        self.loss = nn.CrossEntropyLoss()

    def forward(self, token_ids):

        word_embeddings = self.we(token_ids)
        position_encoded = self.pe(word_embeddings)
        
        T = token_ids.size(1)
        mask = self.mask[:, :, :T, :T] == 0

        x = position_encoded

        for block in self.blocks:
            x = block(x, mask)

        fc_layer_output = self.fc_layer(x)

        return fc_layer_output
    
def generate(model, prompt, max_new_tokens=80):

    min_tokens = 8

    model.eval()

    prompt = f"<start_convo>\nuser: {prompt}\nmodel: "

    model_input = torch.tensor(tokenizer.encode(prompt).ids).unsqueeze(0).to(device)

    generated = []

    import time

    with torch.no_grad():
        for step in range(max_new_tokens):

            model_input = model_input[:, -block_size:]

            # ==========================
            # Forward Pass Timing
            # ==========================
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            predictions = model(model_input)

            torch.cuda.synchronize()
            t1 = time.perf_counter()

            logits = predictions[0, -1]

            # ==========================
            # Sampling Timing
            # ==========================
            repetition_penalty = 1.25
            recent_tokens = generated[-40:]

            # dividing a negative logit would push it toward zero (more likely), so multiply those instead
            for token in set(recent_tokens):
                if logits[token] > 0:
                    logits[token] /= repetition_penalty
                else:
                    logits[token] *= repetition_penalty

            temperature = 1.05
            logits = logits / temperature

            bad_tokens = [
                "ell", "ella", "elling", "ello", "ells", "elly",
                "ellas", "ellite",
                "ounced", "onounced", "ounce",
                "!!!", "!!!!", "!!!!!", "!!!!!!!!", "!!!???", "!!",
                " john", "johnson", "johnny"
            ]

            for tok in bad_tokens:
                ids = tokenizer.encode(tok).ids
                for i in ids:
                    logits[i] = -1e9

            probs = F.softmax(logits, dim=-1)

            top_k = 40
            values, indices = torch.topk(probs, top_k)

            sorted_probs, sorted_indices = torch.sort(values, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            top_p = 0.9
            cutoff = cumulative_probs > top_p
            cutoff[..., 1:] = cutoff[..., :-1].clone()
            cutoff[..., 0] = False

            sorted_probs[cutoff] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()

            next_token = torch.multinomial(sorted_probs, 1)
            next_id = indices[sorted_indices[next_token]]

            model_input = torch.cat(
                (model_input, next_id.unsqueeze(0)),
                dim=1
            )

            generated.append(next_id.item())

            torch.cuda.synchronize()
            t2 = time.perf_counter()

            print(
                f"Token {step+1:02d} | "
                f"Seq Len: {model_input.shape[1]} | "
                f"Forward: {(t1-t0)*1000:.2f} ms | "
                f"Sampling: {(t2-t1)*1000:.2f} ms | "
                f"Total: {(t2-t0)*1000:.2f} ms"
            )

            decoded_so_far = tokenizer.decode(generated)

            if "\nuser:" in decoded_so_far and len(generated) > min_tokens:
                break

            if "<end_convo>" in decoded_so_far and len(generated) > min_tokens:
                break  

    decoded = tokenizer.decode(generated)

    decoded = decoded.split("\nuser:")[0]
    decoded = decoded.split("<end_convo>")[0]

    decoded = decoded.replace("\n", " ")

    # remove punctuation at the beginning like ".", "!", "?."
    decoded = re.sub(r'^[\.\!\?\s]+', '', decoded)

    # fix mixed punctuation like "!. "
    decoded = re.sub(r'[!]+\.', '.', decoded)
    decoded = re.sub(r'\.[!]+', '.', decoded)

    decoded = decoded.strip()

    return decoded

if __name__ == "__main__":

    model = DecoderOnlyTranformer(num_tokens=vocab_size, d_model=384, max_len=block_size).to(device) # now runs on GPU

    import os

    if os.path.exists("model_weights.pth"):
        model.load_state_dict(torch.load("model_weights.pth", map_location=device))
        model.eval()
        print("Loaded saved model.")

    optimizer = AdamW(
        model.parameters(),
        lr=2e-4,
        weight_decay=0.01
    )

    max_steps = 70000

    if not os.path.exists("model_weights.pth"):

        for step in range(max_steps):

            x, y = get_batch()

            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = model.loss(
                logits.view(-1, logits.size(-1)),
                y.view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 200 == 0:
                print("step:", step, "loss:", loss.item())

        torch.save(model.state_dict(), "model_weights.pth")
        print("Model saved.")

    while True:

        prompt = input("\nYou: ")

        if prompt.lower() in ["exit", "quit"]:
            break

        output = generate(model, prompt)

        print("Model:", output)