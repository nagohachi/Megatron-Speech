# Qwen3-ASR の学習から評価までの例

Qwen3-ASR-1.7B を LibriSpeech の train-clean-100 で学習し、test-clean の WER（word error rate）を測るまでの command を、実行する順に書く。環境は、[README.md](../README.md#環境構築) の手順で作っておく。

例では、GPU を 2 つ使い、データを `data/` に、学習の結果を `outputs/` に置く。

## 1. データの準備

[LibriSpeech](https://www.openslr.org/12) の `train-clean-100`、`dev-clean`、`test-clean` を取得して展開し、lhotse Shar の形式に変換する。`<LibriSpeech>` は、展開した `train-clean-100` などが入っているディレクトリである。

```bash
apptainer/run.sh python -m megatron_speech.data.shar librispeech <LibriSpeech> data/librispeech/shar \
    --parts train-clean-100 dev-clean test-clean
```

出力先は、`configs/qwen3_asr/` の設定ファイルに書いてあるディレクトリである。別の場所に置くときは、設定ファイルの `data.train_shar_dirs` と `data.valid_shar_dirs` を変える。詳細は[データの準備](data.md)にある。

## 2. 学習

全パラメータの学習と LoRA の学習の、どちらかを選ぶ。元のモデル `Qwen/Qwen3-ASR-1.7B-hf` は、最初に使うときに Hugging Face（HF）Hub から取得される。

全パラメータを学習するとき:

```bash
CUDA_VISIBLE_DEVICES=0,1 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 2 \
    -m megatron_speech.training.train --config configs/qwen3_asr/finetune_librispeech.yaml \
    megatron.save=outputs/qwen3_asr_full
```

encoder と projector を凍結し、LLM の LoRA だけを学習するとき:

```bash
CUDA_VISIBLE_DEVICES=0,1 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 2 \
    -m megatron_speech.training.train --config configs/qwen3_asr/lora_librispeech.yaml \
    megatron.save=outputs/qwen3_asr_lora
```

どちらの設定も 500 step 学習し、最後の step の checkpoint を `iter_0000500` に保存する。学習率などの設定、途中の保存、学習の再開は[設定ファイル](config.md)の文書にある。

## 3. HF 形式への書き出し

全パラメータを学習した checkpoint は、`transformers` で読める HF 形式の checkpoint になる。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 1 \
    -m megatron_speech.conversion.export outputs/qwen3_asr_full/iter_0000500 \
    Qwen/Qwen3-ASR-1.7B-hf outputs/qwen3_asr_full_hf
```

LoRA を使って学習した checkpoint は、同じ command で PEFT の adapter になる。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 1 \
    -m megatron_speech.conversion.export outputs/qwen3_asr_lora/iter_0000500 \
    Qwen/Qwen3-ASR-1.7B-hf outputs/qwen3_asr_lora_adapter
```

出力の内容と、Python での読み込み方は [checkpoint の書き出し](export.md)にある。

## 4. WER の測定

学習前のモデルと学習後のモデルの WER を、test-clean で測る。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer librispeech \
    Qwen/Qwen3-ASR-1.7B-hf data/librispeech/shar/test-clean outputs/wer/base
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer librispeech \
    outputs/qwen3_asr_full_hf data/librispeech/shar/test-clean outputs/wer/full
```

LoRA の adapter の WER を測るときは、元のモデルを渡し、`--adapter` で adapter を付ける。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer librispeech \
    Qwen/Qwen3-ASR-1.7B-hf data/librispeech/shar/test-clean outputs/wer/lora \
    --adapter outputs/qwen3_asr_lora_adapter
```

WER は、出力先の `wer.json` に書かれる。計算の方法と出力の内容は [WER の測定](evaluation.md)にある。

## CSJ での学習

[日本語話し言葉コーパス（CSJ）](https://clrd.ninjal.ac.jp/csj/)でも、同じ手順で学習と評価ができる。次の command で Shar を作り、全パラメータの学習の設定ファイルを `configs/qwen3_asr/finetune_csj.yaml` に替える。`<CSJ>` は、DVD ごとのディレクトリ `dvd1`、`dvd2` などが入っているディレクトリである。

```bash
apptainer/run.sh python -m megatron_speech.data.shar csj <CSJ> data/csj/shar \
    --parts train_nodev train_dev eval1 eval2 eval3
```

評価では、WER の script の recipe に `csj`、Shar のディレクトリに `data/csj/shar/eval1` などを渡し、`wer.json` の CER（character error rate）を見る。日本語は単語を空白で区切らないので、WER は使わない。
