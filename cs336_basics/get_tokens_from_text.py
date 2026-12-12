from cs336_basics.tokenizer import Tokenizer
import numpy as np

train_txt = "../data/TinyStoriesV2-GPT4-train.txt"
val_txt = "../data/TinyStoriesV2-GPT4-valid.txt"

train_bin = "../data/TinyStories_train.bin"
val_bin = "../data/TinyStories_val.bin"

special_tokens = ["<|endoftext|>"]
tokenizer = Tokenizer.from_files("train/vocab.json", "train/merges.json", special_tokens)


def tokenize_file(input_path, output_path):

    total_tokens = 0

    with open(input_path, "r", encoding="utf-8") as fin:
        with open(output_path, "wb") as fout:
            for line in fin:
                if not line.strip():
                    continue

                # Convert story into token IDs
                token_ids = tokenizer.encode(line)

                # Store token IDs as uint16
                token_ids = np.asarray(token_ids, dtype=np.uint16)

                token_ids.tofile(fout)

                total_tokens += len(token_ids)

    print(f"Saved {total_tokens:,} tokens to {output_path}")


# tokenize_file(train_txt, train_bin)
# tokenize_file(val_txt, val_bin)
