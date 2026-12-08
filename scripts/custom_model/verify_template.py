from pathlib import Path
from transformers import AutoTokenizer
import sentencepiece as spm

P = Path(__file__).resolve().parents[2].parent / "AhoLLM-350M-v1.0"
tok = AutoTokenizer.from_pretrained(P, local_files_only=True, trust_remote_code=True)
msgs = [{"role": "user", "content": "テストの質問です"}]
a = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
b = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("gen_prompt False == True:", a == b)
print(repr(b))
print("bos_token_id:", tok.bos_token_id, "eos_token_id:", tok.eos_token_id,
      "pad_token:", tok.pad_token, "pad_token_id:", tok.pad_token_id, "unk_token_id:", tok.unk_token_id)
sp = spm.SentencePieceProcessor(model_file=f"{P}/tokenizer.model")
print("sp: bos_id", sp.bos_id(), "eos_id", sp.eos_id(), "unk_id", sp.unk_id(), "pad_id", sp.pad_id())
print("piece0:", repr(sp.id_to_piece(0)), "piece1:", repr(sp.id_to_piece(1)), "piece2:", repr(sp.id_to_piece(2)))
enc = tok("テスト", add_special_tokens=True)["input_ids"]
print("tok encode with specials:", enc[:4])
