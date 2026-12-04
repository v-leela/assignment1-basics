from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
import os
from collections import Counter
from collections import defaultdict
from multiprocessing import Pool
import json


current_file = os.path.abspath(__file__)  # tokenizer.py
current_dir = os.path.dirname(current_file)  # ../cs336_basics
project_dir = os.path.dirname(current_dir)  # ../assignment1-basics
tinystories_train_path = os.path.join(project_dir, "data", "TinyStoriesV2-GPT4-train.txt")
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# special_tokens = ["<|endoftext|>"]


def process_chunk(input_path, num_processes, special_tokens):
    chunks = []
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode("utf-8"))
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            chunks.append(chunk)

    return chunks


# used for debugging
def read_the_first_chunk(input_path, length, special_tokens: list[str]):
    with open(input_path, "rb") as f:
        data = f.read(length)
        max_idx = -1
        for token in special_tokens:
            token_bytes = token.encode("utf-8")
            idx = data.rfind(token_bytes)

            if idx != -1 and idx > max_idx:
                max_idx = idx
                matched_token_len = len(token_bytes)

        if max_idx != -1:
            data = data[: max_idx + matched_token_len]

        return data.decode("utf-8")


def pre_tokenize_text(text: str, special_tokens: list[str]) -> Counter:
    word_counts = Counter()

    if special_tokens:
        # Create a regex pattern like "<\|endoftext\|>|<pad>" to split on
        special_pattern = "|".join(re.escape(tok) for tok in special_tokens)
        chunks = re.split(f"({special_pattern})", text)
    else:
        chunks = [text]

    for chunk in chunks:
        if not chunk:
            continue

        if chunk in special_tokens:
            continue

        words = re.findall(PAT, chunk)
        word_counts.update([tuple(word.encode("utf-8")) for word in words])

    return word_counts


def merge_dictionaries(dict_list):
    merged = defaultdict(int)
    for d in dict_list:
        for key, value in d.items():
            merged[key] += value
    return dict(merged)


def make_count_dict(chunks: list, special_tokens, num_processes):
    with Pool(processes=num_processes) as pool:
        dict_list = pool.starmap(pre_tokenize_text, [(chunk, special_tokens) for chunk in chunks])

    return merge_dictionaries(dict_list)


def train_bpe(
    input_path: str, vocab_size: int, special_tokens: list[str], num_processes: int
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # text_data = read_the_first_chunk(input_path, 5000, special_tokens) #these two are used while debugging
    # freq_table = pre_tokenize_text(text_data, special_tokens)
    chunks = process_chunk(input_path, num_processes, special_tokens)
    freq_table = make_count_dict(chunks, special_tokens, num_processes)
    merges = []
    vocab = {x: bytes([x]) for x in range(256)}
    for stk in special_tokens:
        vocab[len(vocab)] = stk.encode("utf-8")

    while len(vocab) < vocab_size:
        count = dict()
        for word, value in freq_table.items():
            for i in range(len(word) - 1):
                count[(word[i], word[i + 1])] = count.get((word[i], word[i + 1]), 0) + value

        max_pair = max(count.items(), key=lambda x: (x[1], vocab[x[0][0]], vocab[x[0][1]]))[0]
        # max_count = count[max_pair]
        new_index = len(vocab)
        merges.append((vocab[max_pair[0]], vocab[max_pair[1]]))
        vocab[new_index] = vocab[max_pair[0]] + vocab[max_pair[1]]

        new_freq_table = {}
        for word, value in freq_table.items():
            j = 0
            new_bytes = []
            while j < len(word):
                if j + 1 < len(word) and (word[j], word[j + 1]) == max_pair:
                    new_bytes.append(new_index)
                    j += 2
                else:
                    new_bytes.append(word[j])
                    j += 1

            new_freq_table[tuple(new_bytes)] = new_freq_table.get(tuple(new_bytes), 0) + value

        freq_table = new_freq_table

        # print(f"\n merges : {merges} \n new vocab : {vocab[new_index]} \n vocab size: {vocab_size}")
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.token_to_id = {tok: idx for idx, tok in vocab.items()}
        self.merges_rank = {pair: rank for rank, pair in enumerate(merges)}

    def save(self, vocab_path: str, merges_path: str) -> None:
        # vocab: {int: bytes}  ->  JSON {"id_str": [byte_ints]}
        vocab_json = {str(idx): list(tok) for idx, tok in self.vocab.items()}
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab_json, f)

        # merges: list[(bytes, bytes)]  ->  JSON [[[ints],[ints]], ...]
        merges_json = [[list(a), list(b)] for a, b in self.merges]
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump(merges_json, f)

    @classmethod
    def train(cls, input_path, vocab_size, special_tokens, num_processes):
        vocab, merges = train_bpe(input_path, vocab_size, special_tokens, num_processes)
        return cls(vocab, merges, special_tokens)

    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        with open(vocab_path, "r") as f:
            vocab_json = json.load(f)
            vocab = {int(k): bytes(v) for k, v in vocab_json.items()}
        with open(merges_path, "r") as f:
            merges_json = json.load(f)
            merges = [(bytes(b1), bytes(b2)) for b1, b2 in merges_json]

        return Tokenizer(vocab, merges, special_tokens)

    @staticmethod
    def get_compression_ratio(string: str, indices: list[int]) -> float:
        n_bytes = len(bytes(string, encoding="utf-8"))
        n_tokens = len(indices)
        return n_bytes / n_tokens

    def merge_pre_token(self, ontoken: list[bytes]):
        done = False
        while not done:
            best_merge = None
            best_i = -1
            best_rank = float("inf")
            for i in range(len(ontoken) - 1):
                rank = self.merges_rank.get((ontoken[i], ontoken[i + 1]))
                if rank is not None and rank < best_rank:
                    best_merge, best_i, best_rank = (ontoken[i], ontoken[i + 1]), i, rank

            if best_merge is None:
                break

            left, right = best_merge
            if best_i + 2 < len(ontoken):
                ontoken[best_i : best_i + 2] = [left + right]
            else:
                ontoken[best_i:] = [left + right]

    def encode(self, text: str) -> list[int]:
        if self.special_tokens:
            special_pattern = "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True))
            chunks = re.split(f"({special_pattern})", text)
        else:
            chunks = [text]

        pre_tokens = []
        for chunk in chunks:
            if not chunk:
                continue

            if self.special_tokens is not None and chunk in self.special_tokens:
                pre_tokens.append(chunk)
                continue

            words = re.findall(PAT, chunk)
            pre_tokens.extend(words)

        tokens_bytes = []
        for pre_token in pre_tokens:
            if self.special_tokens is not None and pre_token in self.special_tokens:
                tokens_bytes.append(pre_token.encode("utf-8"))
                continue
            pre_token_bytes = pre_token_bytes = [bytes([b]) for b in pre_token.encode("utf-8")]
            self.merge_pre_token(pre_token_bytes)
            tokens_bytes.extend(pre_token_bytes)

            # print(pre_tokens, "\n", tokens_bytes)

        tokens_id = [self.token_to_id[byt] for byt in tokens_bytes]

        # print(tokens_id, self.get_compression_ratio(text, tokens_id))

        return tokens_id

    def encode_iterable(self, iterable):
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        str_byte = b"".join([self.vocab[id] for id in ids])

        # print(str_byte.decode("utf-8"))
        return str_byte.decode("utf-8", errors="replace")


""" 
#test
if __name__ == "__main__":
    # vocab, merges = train_bpe(tinystories_train_path, 1000, special_tokens, 4)
    # tkz = Tokenizer(vocab, merges, special_tokens)
    # tkz.save("vocab.json", "merges.json")
    tkz = Tokenizer.from_files("vocab.json", "merges.json")
    tkz.encode(
        "hello and i'm leela, and bye",
    )
    tkz.decode(
        tkz.encode(
            "Hello world! é 😊 <|endoftext|>",
        )
    ) """
