# 設定ファイル

`megatron_speech.training.train` の `--config` に渡す YAML は 3 つの節からなる。

```yaml
model:     # 何を作るか（model.type で recipe を選ぶ）
data:      # recipe ごとのデータ設定
megatron:  # Megatron-LM のコマンドライン引数（{micro-batch-size: 1, bf16: true} の形）
```

コマンドラインの `key.subkey=value` で値を上書きできる（例 `megatron.train-iters=100`）。`base:` に別のファイルを書くと、そのファイルを読んでから上書きする。

## speech LLM（`model.type: speech_llm`）

Hugging Face にある学習済みの Qwen3-ASR から学習を始める recipe である。例は `configs/qwen3_asr/finetune_librispeech.yaml` にある。

```yaml
model:
  type: speech_llm
  hf_checkpoint: Qwen/Qwen3-ASR-1.7B-hf
  encoder: {type: qwen3_asr}
  projector: {type: mlp}

data:
  train_shar_dirs: [<Shar のディレクトリ>]
  valid_shar_dirs: [<Shar のディレクトリ>]
  language: English
  token_bucketing_config:
    max_tokens_per_batch: 2048
    max_tokens_per_example: 1024

megatron:
  global-batch-size: 16
  train-iters: 500
```

### model

- `hf_checkpoint`（必須）は、Hugging Face のモデル名か、checkpoint のディレクトリである。モデルの形、重み、tokenizer、log-mel の設定をここから読む。
- `encoder` と `projector` には、`type` と、checkpoint の設定から変える値だけを書く。書かない値は checkpoint と同じになる。
- `type` は checkpoint の component と同じものに限る。重みの形が変わる値を書くと、重みを読むときに、形が合わない parameter の名前を含むエラーになる。
- `frozen_components` は、学習しない component の list である（例 `[encoder]`）。名前は `encoder`、`projector`、`language_model` から選ぶ。

### data

- `train_shar_dirs`（必須）と `valid_shar_dirs` は、[データの準備](data.md)で作った part のディレクトリの list である。`valid_shar_dirs` を書かないと、検証をしない。
- `language`（必須）は、書き起こしの言語の英語名（`English`、`Japanese` など）である。
- `force_language`（既定 `false`）を `true` にすると、言語の指定を prompt に入れ、モデルは書き起こしだけを学習する。`false` では、言語名も学習の対象になる。
- `token_bucketing_config`（必須）には、micro-batch の作り方を書く。発話は token 数の近いものどうしを集め、`max_tokens_per_batch` 個以下の token の 1 行に詰める。`max_tokens_per_example` より長い発話は使わない。`buffer_size`（既定 20000）は、行を作るために worker ごとに音声と一緒にメモリに置く発話の数で、最初の行はこの数の発話を読んでからできる。ほかの設定は `TokenBucketingConfig`（`megatron_speech/data/sampling.py`）にある。
- `num_workers`（既定 1）は、rank ごとの、データを読む process の数である。
- 学習データを読む順は、`token_bucketing_config.seed` と、それまでに学習した行の数で決まる。checkpoint から再開すると、止めずに学習した場合とは別の順で、全データを読み直す。

### megatron

- LLM の形（`num-layers`、`hidden-size` など）は checkpoint から決まるので、書かなくてよい。
- `seq-length` の既定は `max_tokens_per_batch`、dropout の既定は 0 である。
- `global-batch-size` は、1 step で使う行の数である。1 行には複数の発話が入る。
- GPU メモリの使用量は、`max_tokens_per_batch` で変わる。Qwen3-ASR-1.7B の全パラメータを GPU 1 枚で学習すると、2048 では最大 42.0 GB を使い、4096 では 48 GB の GPU でメモリが足りなくなった。複数の GPU で学習すると、1 枚あたりの使用量は減る（2048 のとき、`tensor-model-parallel-size: 2` で 22.2 GB、data parallel の 2 枚で 30.4 GB）。
- `micro-batch-size`（1）、`dataloader-type`（`external`）、`calculate-per-token-loss`（`true`）は変えられない。
