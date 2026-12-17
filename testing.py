import tiktoken
import torch
import tensorflow as tf
import json

from program import GPT2_124M_Config, GPT_Model, generate_text
from program import (
    token_ids_to_text,
    text_to_token_ids,
    download_gpt_function,
    load_weights_into_gpt,
)
from program.gpt_download import load_gpt2_params_from_tf_ckpt
from program.gpt_download import download_and_load_gpt2

# forces tensorflow out of the GPU
tf.config.set_visible_devices([], "GPU")

# seed and device
torch.manual_seed(123)
device = "cuda" if torch.cuda.is_available() else "cpu"

# saatnya testing generation
model = GPT_Model(GPT2_124M_Config)


tokenizer = tiktoken.get_encoding("gpt2")
contoh_text = "halo nama saya adalah"
input_tokens = text_to_token_ids(contoh_text, tokenizer)

# mari kita buat contoh data yang ada untuk proses training
# beserta dengan targetnya
inputs = torch.tensor(
    [
        [16833, 3626, 6100],  # dengan token ["every effort moves"]
        [40, 1107, 588],
    ]
)  # dengan token ["I really like"]

targets = torch.tensor([[3626, 6100, 345], [1107, 588, 11311]])

# kemudian kita masukkan ke dalam model
with torch.no_grad():
    # masukkan ke dalam model
    outputs = model(inputs)

# mengambil maksimum nilainya serta shapenya
probas = torch.softmax(outputs, dim=-1)
print("probability distribution of outputs:")
print(probas)
print(probas.shape, "\n")

# mendapatkan nilai tokennya
token_probs = torch.argmax(probas, dim=-1)
print(token_probs)

# testing token generatenya
print(f"Inputnya : {token_ids_to_text(inputs[0], tokenizer)}")
print(f"berikut hasil outputnya : {token_ids_to_text(token_probs[0], tokenizer)}")
print(f"berikut hasil prediksinya: {token_ids_to_text(targets[0], tokenizer)}")


# mengambil initial probabilites of the next token
text_id1 = 0
target_probas1 = probas[text_id1, [0, 1, 2], targets[text_id1]]
print(f"inital probabily for target1:", target_probas1)

text_id2 = 1
target_probas2 = probas[text_id2, [0, 1, 2], targets[text_id2]]
print(f"inital probabily for target2:", target_probas2)

# next we concatenate the probability into one and take the log
probas_log = torch.log(torch.cat((target_probas1, target_probas2)))
print(f"probas log: {probas_log}")

# and then the mean plus the negative
mean_prob = torch.mean(probas_log)
negative_mean = mean_prob * -1
print(f"final loss values of this example {negative_mean:.3f}")

# menggunakan fungsi torch cross entropy
logits_flat = outputs.flatten(0, 1)  # karena torch cross entropy menerima raw logits
target_flat = targets.flatten()

loss = torch.nn.functional.cross_entropy(logits_flat, target_flat)
print(f"loss dengan cross entropy torch function: {loss:.3f}\n")

# -------------------------------
# Temperatur Scaling
# --------------------------------
vocab = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8,
}

inverse_vocab = {v: k for k, v in vocab.items()}
print(inverse_vocab)

test_tensor = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])

# usual_stuf
probas = torch.softmax(test_tensor, dim=0)
next_token = torch.argmax(probas, dim=0).item()
print(f"hasil prediksi dengan argmax adalah : {inverse_vocab[next_token]}")


# dengan menggunakan temperatur scaling
def print_sample_tokens(probas):
    torch.manual_seed(123)
    sample = [torch.multinomial(probas, num_samples=1) for _ in range(1000)]
    sampled_ids = torch.bincount(torch.tensor(sample))
    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x : {inverse_vocab[i]}")


next_token_scaling = torch.multinomial(probas, num_samples=1)
print(print_sample_tokens(probas))

# menggunakan topk sampling
top_k_tensors, top_k_indices = torch.topk(test_tensor, k=3)
print(f"top k={3} tensor: {top_k_tensors}")
print(f"top k={3} indeks: {top_k_indices}")

top_tensors = torch.where(
    condition=test_tensor < top_k_tensors[-1],
    input=torch.tensor(float("-inf")),
    other=test_tensor,
)

print(f"top tensors: {top_tensors}")

probas_top_tensor = torch.softmax(top_tensors, dim=0)
print(f"probability top tensors: {probas_top_tensor}")


def main():
    json_settings = r"Model\gpt2\124M\hparams.json"
    model_dir = r"Model\gpt2\124M"
    settings = json.load(open(json_settings, "r", encoding="utf-8"))
    ckpt_path = tf.train.latest_checkpoint(str(model_dir))

    params = load_gpt2_params_from_tf_ckpt(ckpt_path, settings=settings)

    print("seetings: ", settings)
    print("parameter keys: ", params.keys())

    # new config for this
    gpt_config = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    # bring the configs
    model_name = "gpt2-small (124M)"
    NEW_CONFIG = GPT2_124M_Config.copy()
    NEW_CONFIG.update(gpt_config[model_name])

    # change the new config to match gpt2 pretrainig settings
    NEW_CONFIG.update({"context_length": 1024})
    NEW_CONFIG.update({"qkv_bias": True})

    gpt_new = GPT_Model(NEW_CONFIG)
    gpt_new.eval()

    # load weight into model
    load_weights_into_gpt(gpt_new, params=params)
    gpt_new.to(device=device)
    token_ids = generate_text(
        gpt_new,
        idx=text_to_token_ids("Every effort moves you", tokenizer=tokenizer).to(device),
        max_new_tokens=25,
        context_size=NEW_CONFIG["context_length"],
        temperature=1.5,
        top_k=25,
        use_cache=True,
    )

    print(
        "output textnya adalah: \n", token_ids_to_text(token_ids, tokenizer=tokenizer)
    )


if __name__ == "__main__":
    main()
