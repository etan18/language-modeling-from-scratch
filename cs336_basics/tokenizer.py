import regex as re
import os, pickle, itertools
from collections import Counter, defaultdict

def _pretokenize(text: str, special_tokens=None, skip_specials=False) -> list[str]:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""" # GPT-2 pre-tokenizer 
    if special_tokens:
        # carve out specials first (longest-first), then PAT on the gaps
        escaped = sorted((re.escape(s) for s in special_tokens), key=len, reverse=True)
        spec_re = re.compile("|".join(escaped))
        pretokens = []
        i = 0
        for m in spec_re.finditer(text):
            if m.start() > i:
                pretokens.extend(re.findall(PAT, text[i:m.start()]))
            if not skip_specials:
                pretokens.append(m.group(0))
            i = m.end()
        if i < len(text):
            pretokens.extend(re.findall(PAT, text[i:]))
    else:
        pretokens = re.findall(PAT, text) 

    return pretokens
    
def _tokenize(vocab, token_map, merges, text: str | bytes, special_tokens=None) -> list:
    """
    Rank-aware BPE tokenization using only the current VOCAB.
    Merge priority is determined by token id (lower id == earlier merge).
    """
    # Normalize to bytes
    if isinstance(text, str):
        x = text.encode("utf-8")
    else:
        x = text

    # Start as single-byte symbols
    if special_tokens:
        bytes_special_tokens = [t.encode('utf-8') for t in special_tokens]
        bytes_special_tokens.sort(key=len, reverse=True)
        
        escaped = b"|".join(re.escape(t) for t in bytes_special_tokens)
        PAT = b"(?s)(?:" + escaped + b"|.)"  
    else:
        PAT = b"(?s)." 
    symbols = re.findall(PAT, x)
    
    n = len(symbols)
    if n <= 1:
        return symbols

    # Helper to find the best (lowest-rank) mergeable adjacent pair
    def best_merge_index(sym_list, merges):
        best = None  # (rank, index)
        for i in range(len(sym_list) - 1):
            merged = sym_list[i] + sym_list[i + 1]
            tid = token_map.get(merged)
            if tid is not None:
                if best is None or tid < best[0] or (tid == best[0] and i < best[1]):
                    best = (tid, i)
        return best
    
    # def best_merge_index(sym_list, merges):
    #     best = None
    #     for i in range(len(sym_list) - 1):
    #         try:
    #             rank = merges.index((sym_list[i], sym_list[i+1]))
    #             if best is None or rank < best[0]:
    #                 best = (rank, i)
    #         except:
    #             pass
    #     return best
    
    # Repeatedly merge the lowest-rank available pair (leftmost on ties)
    while True:
        bm = best_merge_index(symbols, merges)
        if bm is None:
            break
        _, i = bm
        merged = symbols[i] + symbols[i + 1]
        symbols = symbols[:i] + [merged] + symbols[i + 2:]

    return symbols

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    vocab_idx = 0
    vocab = {}
    merges = []
    
    # Read the text file at INPUT_PATH as a sequence of bytes
    try:
        with open(input_path, 'r') as f: # open file in read mode
            text = f.read() 
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return (None, None)
    except Exception as e:
        print(f"Error: {e}")
        return (None, None)
    
    # Pretokenize
    pretokens = _pretokenize(text, special_tokens, skip_specials=True)
    
    # Generate frequency map from PRETOKENS
    freq_map = Counter(pretoken.encode('utf-8') for pretoken in pretokens)
    
    # Initialize vocabulary with SPECIAL_TOKENS and 256 byte combinations
    for i in range(256):
        vocab[vocab_idx] = bytes([i])
        vocab_idx += 1
    
    for special_token in special_tokens: # add special tokens to vocabulary
        vocab[vocab_idx] = special_token.encode('utf-8')
        vocab_idx += 1
        
    # Reverse map: token bytes -> token id (rank)
    # Assumes new merged tokens are appended to vocab with increasing ids.
    token_map = {tok: tid for tid, tok in vocab.items()}
    
    # Initialize PAIRS frequency map
    pairs = defaultdict(int)
    for k, v in freq_map.items():
        k_list = _tokenize(vocab, token_map, merges, k)
        sliding_window = [k_list[i:i+2] for i in range(len(k_list)-1)] 
        for pair in sliding_window: 
            pairs[tuple(pair)] += v
    
    # Perform merges until VOCAB_SIZE reached
    while vocab_idx < vocab_size:
        # take top-1
        top_key = max(pairs, key=lambda k: (pairs[k], k))
        new_token = top_key[0] + top_key[1]
        
        # backtrack freq values for tokens that are overridden by new token
        for k, v in freq_map.items():
            if new_token in k:
                # subtract original freqs
                k_list = _tokenize(vocab, token_map, merges, k)
                sliding_window = [k_list[i:i+2] for i in range(len(k_list)-1)] 
                for pair in sliding_window: 
                    pairs[tuple(pair)] -= v
        
        # add new token to vocab     
        vocab[vocab_idx] = new_token
        token_map[new_token] = vocab_idx
        vocab_idx += 1
        merges.append(top_key)
        
        # update PAIRS to reflect newly created token
        for k, v in freq_map.items():
            if new_token in k:        
                # merge top_key into one
                k_list = _tokenize(vocab, token_map, merges, k)
                
                # add back new freqs
                sliding_window = [k_list[i:i+2] for i in range(len(k_list)-1)] 
                for pair in sliding_window: 
                    pairs[tuple(pair)] += v
    
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        
        self.token_ids = {tok: tid for tid, tok in self.vocab.items()}
        self.vocab_size = len(vocab.keys())
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        try:
            with open(vocab_filepath, 'rb') as f: # open file in read mode
                vocab = pickle.load(f)
        except FileNotFoundError:
            print(f"Error: The vocab file '{filename}' was not found.")
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None
        
        try:
            with open(merges_filepath, 'rb') as f: # open file in read mode
                merges = pickle.load(f)
        except FileNotFoundError:
            print(f"Error: The merges file '{filename}' was not found.")
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None
        
        return Tokenizer(vocab, merges, special_tokens)
    
    def encode(self, text: str) -> list[int]:
        # Pre-tokenize: separate TEXT into pretokens strings, escaping special tokens
        pretokens = _pretokenize(text, self.special_tokens)
        
        # Identify and apply merges
        tokens = []
        for pretoken in pretokens:
            tokens.extend(_tokenize(self.vocab, self.token_ids, self.merges, pretoken.encode('utf-8'), self.special_tokens))
        
        # Convert to token ids
        ids = []
        for token in tokens:
            if token != b'':
                ids.append(self.token_ids[token])
            
        return ids
    
    def encode_iterable(self, iterable):
        for item in iterable:
            yield from self.encode(item)
    
    def decode(self, ids: list[int]) -> str:
        text = b''
        for id in ids:
            if id >= self.vocab_size:
                print(f"Token ID of {id} is greater than vocabulary of size {self.vocab_size}")
                return None
            text += self.vocab[id]
        
        return text.decode('utf-8', errors='replace')
