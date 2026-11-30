from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
import os
from collections import Counter
from collections import defaultdict
from multiprocessing import Pool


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


""" def make_count_dict(chunks: list, special_tokens): #old one
    dict_list = []
    for chunk in chunks:
        dict_list.append(pre_tokenize_text(chunk, special_tokens))

    return merge_dictionaries(dict_list) """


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


""" if __name__ == "__main__":
    train_bpe(tinystories_train_path, 500, special_tokens, 4) """
