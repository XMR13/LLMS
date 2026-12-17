import tiktoken
import torch
from Attention import Multihead_Attention_V2
from torch import nn

"""
Merancang implementasi dari Arsitektur GPT (mengikuti konfigurasi dari GPT-2)
TO DO:
1. Membuat rancangan layer normalisasi ✅
2. Merancang fukti aktivasi GELU ✅
3. Membuat feedforward network ✅
4. Skip connection (residual conncetion)✅
5. Membuat transformer blocks✅
6. Menggabungkan bagian - bagian tersebut ke arsitektur GPT✅

"""

GPT2_124M_Config = {
    "vocab_size": 50_257,  # besar vocab size dari BEP
    "context_length": 1024,  # besar context length
    "emb_dim": 768,  # embedding dimension dari gpt
    "num_heads": 12,  # banyak attention heads
    "num_layers": 12,  # banyak layer transformer yang akan digunakan
    "drop_rate": 0.1,  # rate dropout
    "qkv_bias": False,  # apakah menggunakan kqv bias
}

GPT2_medium = {
    "vocab_size": 50_257,  # besar vocab size dari BEP
    "context_length": 1024,  # besar context length
    "emb_dim": 1024,  # embedding dimension dari gpt
    "num_heads": 16,  # banyak attention heads
    "num_layers": 24,  # banyak layer transformer yang akan digunakan
    "drop_rate": 0.1,  # rate dropout
    "qkv_bias": False,  # apakah menggunakan kqv bias
}

GPT2_Large = {
    "vocab_size": 50_257,  # besar vocab size dari BEP
    "context_length": 1024,  # besar context length
    "emb_dim": 1280,  # embedding dimension dari gpt
    "num_heads": 20,  # banyak attention heads
    "num_layers": 36,  # banyak layer transformer yang akan digunakan
    "drop_rate": 0.1,  # rate dropout
    "qkv_bias": False,  # apakah menggunakan kqv bias
}

# set the seed
torch.manual_seed(123)


class GPT_Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # menetapkan parameters dari model ini
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList(
            [Transformerblock(cfg) for _ in range(cfg["num_layers"])]
        )
        self.current_pos = 0

        # Layer Normalization
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # output untuk decode
        self.out = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=cfg["qkv_bias"])

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        # pos_embeds = self.pos_emb(
        #     torch.arange(seq_len, device=in_idx.device)
        # )

        """
        # Optional KV cache implementaiton when forwarding from the GPT
        We will track the position embedding to check how many tokens already have been cached
        """
        if use_cache:
            pos_ids = torch.arange(
                self.current_pos,
                self.current_pos + seq_len,
                device=in_idx.device,
                dtype=torch.long,
            )
            self.current_pos += seq_len

        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device, dtype=torch.long)

        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)

        # for all transfoermer blocks use cache
        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)

        # nornalization before the output layer
        x = self.final_norm(x)

        # the output shape of tensor is (batch, embedding_dim, vocab_size)
        logits = self.out(x)
        return logits

    # model wide reset kv cache
    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.attention.reset_cache()
        self.current_pos = 0


class Transformerblock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        """
        Adalah kelas yang akan digunakan sebagai placeholder untuk blok
        transformer yang ada pada bagian
        """
        self.attention = Multihead_Attention_V2(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["num_heads"],
            dropout=cfg["drop_rate"],
            kqv_bias=cfg["qkv_bias"],
        )
        self.ffn = FeedForwardModule(cfg=cfg)
        self.normalize1 = LayerNorm(cfg["emb_dim"])
        self.normalize2 = LayerNorm(cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        """proses step by step dari transformer ini sesuai dengan teori"""
        # pertama inisiasikan terlebih dahulu shortcut connectionya
        # dengan cara menetapkan x di awal sebagai shoritcut
        shortcut = x
        x = self.normalize1(x)
        x = self.attention(x, use_cache=use_cache)
        x = self.dropout(x)
        x = x + shortcut

        # ulangi bagian yang atas, namun disini attention digantikan dengan
        # feedforwadnetwork
        shortcut = x
        x = self.normalize2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        x = x + shortcut

        return x


class LayerNorm(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        """
        Adalah layer normalisasi yang akan diterpakan di akhir
        trasnformer setelah melalui outputnya
        """
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(embedding_dim))
        self.shift = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x):
        # do the forward method of the self
        # calcualte the mean and variance
        tensor_mean = x.mean(dim=-1, keepdim=True)
        tensor_variance = x.var(dim=-1, keepdim=True, unbiased=False)

        normalized = (x - tensor_mean) / torch.sqrt(tensor_variance + self.eps)
        return self.scale * normalized + self.shift


class GELU(nn.Module):
    """Modul neural network untuk fungsi aktivasi GELU"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        hasil = (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2.0 / torch.pi))
                    * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        )

        return hasil


class FeedForwardModule(nn.Module):
    """
    Merupakan modul feedforward sederhana yang ada
    pada transformer, gunanya adalah untuk meeplajari representasi
    dari data dengan cara membesarkan embedding space kemudian
    mengkompress nya kembali
    """

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=cfg["emb_dim"], out_features=4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(in_features=4 * cfg["emb_dim"], out_features=cfg["emb_dim"]),
        )

    def forward(self, X):
        return self.layers(X)


class ExampleDeepNeuralNets(nn.Module):
    def __init__(self, layer_sizes, use_shortcut: bool):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
                nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
                nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
                nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
                nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU()),
            ]
        )

    def forward(self, x):
        # do a bnackward passes
        for layer in self.layers:
            # first i need to check if it is good enouigh
            layer_output = layer(x)
            # check if we really can use the skip connection
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x


def _print_gradients(model, x):
    """
    fungsi sederhana yang akan digunakan untuk mengetes print gradien
    """
    output = model(x)
    target = torch.tensor([[0.0]])

    loss = nn.MSELoss()
    loss = loss(output, target)

    loss.backward()

    # kemudian baru mengambil gradiennya
    for name, param in model.named_parameters():
        if "weight" in name:
            print(
                f"{name} memiliki gradient mean sebesar {param.grad.abs().mean().item()}"
            )


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    Simple text generator
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        # take the last token of the models and find highest probability distirbution
        logits = logits[:, -1, :]
        probability = torch.softmax(logits, dim=-1)

        # this is the token output for inference (when generating a text)
        idx_next = torch.argmax(probability, dim=-1, keepdim=True)

        # append the token back into the idx
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def generate_text(
    model,
    idx,
    max_new_tokens,
    context_size,
    temperature,
    top_k=None,
    eos_id=None,
    use_cache=False,
):
    """
    Fungsi generate text dengan mengintegrasikan fungsi
    temperatur scaling dan top-k sampling
    """
    model.eval()

    if use_cache:
        # Start every generation request with an empty cache. The complete
        # prompt is processed once; subsequent steps process one new token.
        model.reset_kv_cache()
        model_input = idx[:, -context_size:]

    for _ in range(max_new_tokens):
        if use_cache:
            # A basic absolute-position cache cannot grow beyond the model's
            # context window. Rebuild it from the latest window when full.
            if model.current_pos + model_input.shape[1] > context_size:
                model.reset_kv_cache()
                model_input = idx[:, -context_size:]
        else:
            # Without a cache, process the complete visible context each step.
            model_input = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(model_input, use_cache=use_cache)

        # take the last tokens of the models and apply them method generation
        # shape (batch, vocab_size)
        logits = logits[:, -1, :]

        # if there is no top_k --> just use basic greedy decoding
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1, None]

            # kemudian ambil hanya token top-k yang lebih besar dari minv_val
            logits = torch.where(
                condition=logits < min_val,
                input=torch.full_like(logits, -torch.inf),
                other=logits,
            )

        # now we get the logits and after that, let's do a temperatur scaling
        if temperature > 0.0:
            logits = logits / temperature
            probas = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probas, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

        # With KV cache, only the newly generated token is processed next.
        if use_cache:
            model_input = idx_next

        # Stop after appending EOS so the returned sequence includes it.
        if eos_id is not None and torch.all(idx_next == eos_id):
            break

    return idx


def main():
    # menunjukkan hal ini terlebih dahulu
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = []

    txt1 = "Every effort moves you"
    # print hasil tokenizer
    token1 = tokenizer.encode(txt1)
    print(f" hasil tokenizer shape  dengan nilai adalah \n {token1}")

    # stack every element in that said list into a torch stack
    batch = torch.tensor(token1).unsqueeze(0)

    # testing_gpt_model

    model = GPT_Model(GPT2_124M_Config)
    output_batch = model(batch)

    print(f"\nhasil setelah dari model GPT adalah {output_batch}")
    print("dengan shape", output_batch.shape)

    # generating text
    model.eval()
    token_generate = generate_text(
        model,
        batch,
        max_new_tokens=10,
        context_size=GPT2_124M_Config["context_length"],
        temperature=1,
        top_k=5,
        eos_id=None,
        use_cache=True,
    )

    print(f"\n print output: {token_generate}")
    print(f"output_length : {len(token_generate[0])}")
    decoded_teks = tokenizer.decode(token_generate.squeeze(0).tolist())
    print(decoded_teks)


# def main_exp():
#     torch.manual_seed(123)
#     #berikan contoh saja
#     #siapkan data yang ada
#     contoh_data = torch.randn(2,10, 768)
#     tf_block = Transformerblock(GPT2_124M_Config)
#     output_transformers = tf_block(contoh_data)

#     print(f"sebelum transformer, shape data: {contoh_data.shape}")
#     print(f"setelah transformer, shape data: {output_transformers.shape}")

#     #check apakah sama (tidak sesuai)
#     print(torch.equal(contoh_data, output_transformers))


if __name__ == "__main__":
    main()
