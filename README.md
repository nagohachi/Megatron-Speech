# Megatron-Speech

音声言語モデルを Megatron Core（Megatron-LM）で学習するためのフレームワーク。

## 環境構築

[Apptainer](https://apptainer.org/) と [uv](https://docs.astral.sh/uv/) が必要である。コンテナは NVIDIA の PyTorch コンテナ（torch 2.12、Transformer Engine 2.15）を使う。

```bash
mkdir -p ~/containers
apptainer pull ~/containers/pytorch_26.05.sif docker://nvcr.io/nvidia/pytorch:26.05-py3
git submodule update --init
apptainer/run.sh --no-venv bash apptainer/setup_venv.sh
```

## 使い方

コマンドはすべて `apptainer/run.sh` を付けて実行する。作業ディレクトリはリポジトリ直下になる。使う GPU は `CUDA_VISIBLE_DEVICES` で選ぶ。`<...>` には、使うファイルや名前を入れる。

Qwen3-ASR を LibriSpeech で学習し、WER を測るまでを順に実行する例は [docs/qwen3_asr.md](docs/qwen3_asr.md) にある。

### データの準備

コーパスを、学習と評価で読む lhotse Shar の形式に変換する。詳細は [docs/data.md](docs/data.md) にある。

```bash
apptainer/run.sh python -m megatron_speech.data.shar <recipe> <コーパスのディレクトリ> <出力先> --parts <part>...
```

音声を生成するモデルの学習では、この音声をさらに [codec の出力に変換する](docs/data.md#codec-の出力への変換)。

### 学習

設定ファイルの例は `configs/` にある。全パラメータの学習は `configs/qwen3_asr/finetune_librispeech.yaml`、LLM に LoRA を掛けた学習は `configs/qwen3_asr/lora_librispeech.yaml` である。書き方と、checkpoint の保存、学習の再開は [docs/config.md](docs/config.md) にある。

```bash
CUDA_VISIBLE_DEVICES=0,1 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 2 \
    -m megatron_speech.training.train --config <設定ファイル> megatron.save=<checkpoint の保存先>
```

### checkpoint の書き出し

学習で保存した checkpoint を、学習を始めたモデルの形式に変換する。speech LLM は Hugging Face（HF）の `transformers` で読める形式（LoRA を使った学習では HF の PEFT の adapter）に、Moshi は Kyutai の moshi で読める形式になる。詳細は [docs/export.md](docs/export.md) にある。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 1 \
    -m megatron_speech.conversion.export <Megatron の checkpoint> <元のモデル> <出力先>
```

### WER の測定

HF 形式のモデルで発話を書き起こし、WER（word error rate）と CER（character error rate）を測る。PEFT の adapter を付けたモデルも測れる。詳細は [docs/evaluation.md](docs/evaluation.md) にある。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer <recipe> <モデル> <Shar のディレクトリ> <出力先>
```

### HF との学習の比較

同じ設定の学習を Megatron と HF の両方で行い、step ごとの loss と grad norm を比べる。詳細は [docs/training_comparison.md](docs/training_comparison.md) にある。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.training.compare_with_hf \
    --config <設定ファイル> --output-dir <出力先>
```

## テスト

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m pytest tests
CUDA_VISIBLE_DEVICES=0,1 apptainer/run.sh python -m torch.distributed.run --nproc-per-node 2 -m pytest tests
```

2 つ目のコマンドでは、2 GPU の tensor parallel（TP=2）でテストを実行する。

## 構成

```
third_party/Megatron-LM/    上流の固定コミット（git submodule status で確認）
patches/                    Megatron-LM へのパッチ（現在は空）
apptainer/                  コンテナの起動スクリプトと venv の構築
megatron_speech/
  components/               speech LLM の component（encoder、projector、音声の head など）
  conversion/               HF と Megatron の間の重みと LoRA の変換と、HF 形式への書き出し
  data/                     学習の入力を作る処理（コーパスの recipe、Shar の書き出しなど）
  evaluation/               学習したモデルの評価（WER の測定）
  models/                   component と LLM を組み合わせたモデル
  peft/                     LoRA の層
  training/                 学習の entry point、設定ファイルの読み込み、recipe、HF との学習の比較
tests/                      テスト
configs/                    設定ファイルの例
docs/                       文書
```

## 上流の更新

Megatron-LM の固定コミットは月に 1 回程度まとめて進める。進めるときは `git -C third_party/Megatron-LM checkout <commit>` の前と後で、次の 2 つを実行して比べ、確かめてからコミットする。

- [テスト](#テスト): 新しく失敗するテストがないこと。
- [HF との学習の比較](docs/training_comparison.md): 最初の数 step の loss と grad norm の HF との差が、大きくなっていないこと。

Megatron-Bridge（HF と Megatron の重みの変換規則に使う）は、`apptainer/setup_venv.sh` の `MEGATRON_BRIDGE_COMMIT` で固定している。Megatron-LM を進めるときは、Megatron-Bridge も、その Megatron-LM に近いコミットを固定している版に進める。
