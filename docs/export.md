# HF 形式への書き出し

学習で保存した Megatron の checkpoint を、`transformers` の `from_pretrained` で読める Hugging Face（HF）形式に変換する。LoRA を使わない学習の checkpoint は HF の checkpoint に、LoRA を使った学習の checkpoint は [PEFT](https://huggingface.co/docs/peft) の adapter になる。変換できるのは、Qwen3-ASR の checkpoint から始めて学習したモデルである。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 1 \
    -m megatron_speech.conversion.export <Megatron の checkpoint> <元の HF モデル> <出力先>
```

- `<Megatron の checkpoint>` には、`iter_0001000` のような 1 回の保存のディレクトリを渡す。モデルの構成は、その中の `run_config.yaml` から読む。checkpoint を保存する設定は[設定ファイル](config.md)の文書にある。
- `<元の HF モデル>` には、学習を始めたときの HF Hub の model id か、checkpoint のディレクトリを渡す。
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
- 凍結した重みは保存しない。`adapter_config.json` に `<元の HF モデル>` の model id か、ディレクトリの絶対 path が書かれるので、読み込むときにもそのモデルが要る。

```python
from peft import PeftModel
from transformers import Qwen3ASRForConditionalGeneration

base_model = Qwen3ASRForConditionalGeneration.from_pretrained("<元の HF モデル>", dtype="auto")
model = PeftModel.from_pretrained(base_model, "<出力先>")
```

tokenizer と processor は、`<元の HF モデル>` のものを使う。

出力先のディレクトリは、[WER の測定](evaluation.md)の `--adapter` に渡せる。
