import os
from cs336_basics.tokenizer import train_bpe, Tokenizer

current_file = os.path.abspath(__file__)  # .../assignment1-basics/cs336_basics/train/train_bpe.py
train_dir = os.path.dirname(current_file)  # .../assignment1-basics/cs336_basics/train
pkg_dir = os.path.dirname(train_dir)  # .../assignment1-basics/cs336_basics
project_dir = os.path.dirname(pkg_dir)  # .../assignment1-basics
tinystories_train_path = os.path.join(project_dir, "data", "TinyStoriesV2-GPT4-train.txt")
special_tokens = ["<|endoftext|>"]

if __name__ == "__main__":
    # vocab, merges = train_bpe(tinystories_train_path, 10000, special_tokens, 4)
    # tkz = Tokenizer(vocab, merges, special_tokens)
    # tkz.save("vocab.json", "merges.json")
    tkz = Tokenizer.from_files("vocab.json", "merges.json")
    print(tkz.encode("my laptop is heating up 🥵"))
    print(tkz.decode([8200]))
