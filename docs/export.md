# checkpoint の書き出し

学習で保存した Megatron の checkpoint を、学習を始めたモデルの形式に変換する。

- speech LLM: `transformers` の `from_pretrained` で読める Hugging Face（HF）形式になる。LoRA を使わない学習の checkpoint は HF の checkpoint に、LoRA を使った学習の checkpoint は [PEFT](https://huggingface.co/docs/peft) の adapter になる。変換できるのは、Qwen3-ASR の checkpoint から始めて学習したモデルである。
- Moshi: Kyutai の [moshi](https://github.com/kyutai-labs/moshi) で読める形式になる（[Moshi の出力](#moshi-の出力)）。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 1 \
    -m megatron_speech.conversion.export <Megatron の checkpoint> <元のモデル> <出力先>
```

- `<Megatron の checkpoint>` には、`iter_0001000` のような 1 回の保存のディレクトリを渡す。モデルの構成は、その中の `run_config.yaml` から読む。checkpoint を保存する設定は[設定ファイル](config.md)の文書にある。
- `<元のモデル>` には、speech LLM では、学習を始めたときの HF Hub の model id か、checkpoint のディレクトリを渡す。Moshi では、Kyutai の checkpoint のディレクトリを渡す。
- `<出力先>` には、まだないディレクトリを渡す。
- process の数は、学習のときの tensor parallel の数と同じでなくてよい。モデルが 1 つの GPU のメモリに入らないときは、`--nproc-per-node` を増やす。

## LoRA を使わない学習の出力

- 重み: 学習後の値を safetensors で保存する。ファイルの分け方と重みの名前は、元の HF モデルと同じである。dtype は学習のときの dtype になる。
- config、tokenizer、processor: 元の HF モデルのファイルをコピーする。`config.json` の `dtype` も元のままなので、別の dtype で学習したときは、`from_pretrained` の `dtype` で指定する。

出力先のディレクトリは、[WER の測定](evaluation.md)にモデルとして渡せる。

## LoRA を使った学習の出力

設定ファイルに `model.lora` がある学習では、学習した重みだけを PEFT の adapter として保存する。

- LoRA を掛けた component: 各層の A と B を保存する。
- LoRA を掛けず、`model.frozen_components` にも入れなかった component: 学習後の重み全体を、PEFT の `modules_to_save` として保存する。ただし、LLM を LoRA なしで学習し、その embedding と出力層が重みを共有するときは、この形では保存できず、エラーになる。
- 凍結した重みは保存しない。`adapter_config.json` に `<元のモデル>` の model id か、ディレクトリの絶対 path が書かれるので、読み込むときにもそのモデルが要る。

```python
from peft import PeftModel
from transformers import Qwen3ASRForConditionalGeneration

base_model = Qwen3ASRForConditionalGeneration.from_pretrained("<元のモデル>", dtype="auto")
model = PeftModel.from_pretrained(base_model, "<出力先>")
```

tokenizer と processor は、`<元のモデル>` のものを使う。

出力先のディレクトリは、[WER の測定](evaluation.md)の `--adapter` に渡せる。

## Moshi の出力

`<元のモデル>` には、重みの形が学習したモデルと同じ Kyutai の checkpoint のディレクトリを渡す。乱数の重みから学習したモデルでも、同じ設定（`model.lm_config`）の checkpoint が要る。HF Hub の checkpoint は、`hf download kyutai/moshiko-pytorch-bf16 --local-dir <ディレクトリ>` のように、先にディレクトリに保存する。

- Moshi の重み: `<元のモデル>` の Moshi の重みを、学習後の値に置き換えて保存する。ファイルの分け方と重みの名前は `<元のモデル>` と同じで、dtype は学習のときの dtype になる。
- ほかのファイル: Mimi の重み、tokenizer など、`<元のモデル>` のほかのファイルはそのままコピーする。
- 層の数や大きさが `<元のモデル>` と違うモデルは書き出せない。重みの形が違うと、その重みの名前を書いたエラーになる。

出力先は、moshi の `moshi.server` に、ファイルごとに渡す。moshiko から始めた学習の出力は、次のように読む。

```bash
python -m moshi.server --moshi-weight <出力先>/model.safetensors \
    --mimi-weight <出力先>/tokenizer-e351c8d8-checkpoint125.safetensors \
    --tokenizer <出力先>/tokenizer_spm_32k_3.model
```
