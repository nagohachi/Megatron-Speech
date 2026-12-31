# 設定ファイル

`megatron_speech.training.train` の `--config` に渡す YAML は 3 つの節からなる。

```yaml
model:     # 何を作るか（model.type で recipe を選ぶ）
data:      # recipe ごとのデータ設定
megatron:  # Megatron-LM のコマンドライン引数（{micro-batch-size: 1, bf16: true} の形）
```

`model.type` には、次のどちらかを書く。

- `speech_llm`: 学習済みの Qwen3-ASR から始める学習。設定は[下の節](#speech-llmmodeltype-speech_llm)にある。
- `gpt`: Megatron-LM の GPT の学習。環境が動くことを確かめるときに使う（例は `configs/gpt/tiny_mock.yaml`）。`data` は使わず、データも `megatron` で指定する。

コマンドラインの `key.subkey=value` で値を上書きできる（例 `megatron.train-iters=100`）。`base:` に別のファイルを書くと、そのファイルの値に、このファイルの値を上書きする。`base:` の相対パスは、このファイルのディレクトリから数える。

## Megatron-LM の引数（`megatron`）

- 引数の名前から先頭の `--` を除いて書く。
- 値のない引数には `true` を書く。`false` と `null` を書いた引数は、Megatron-LM に渡さない。既定で有効な機能を止めるには、`no-` で始まる引数に `true` を書く（例 `no-save-optim: true`）。

## checkpoint の保存と学習の再開

```yaml
megatron:
  save: <保存先>
  load: <保存先>
  save-interval: 500
```

- `save` のディレクトリに、`save-interval` step ごとと学習の終わりに、`iter_0000500` のようなディレクトリを作って保存する。`save-interval` を書かないと、学習の終わりにだけ保存する。
- `load` のディレクトリに checkpoint があると、最後に保存した step から学習を再開する。まだないときは、最初から学習する（speech LLM では、Megatron-LM の log に `will start from random` と出るが、`model.hf_checkpoint` の重みから始まる）。`save` と同じディレクトリを書いておけば、同じコマンドで再開できる。
- `no-save-optim: true` では、optimizer の状態を保存しない。Qwen3-ASR-1.7B の全パラメータの学習では、1 回の保存が 27 GB から 3.8 GB になる。[Hugging Face 形式への書き出し](export.md)にだけ使う checkpoint で指定し、学習の再開に使う checkpoint では指定しない。
- 再開するときに `train-iters` や学習率を変えるには、`override-opt-param-scheduler: true` も書く。書かないと、checkpoint の値と違うというエラーになる。

## speech LLM（`model.type: speech_llm`）

Hugging Face（HF）形式の Qwen3-ASR から学習を始める recipe である。例は、全パラメータを学習する `configs/qwen3_asr/finetune_librispeech.yaml` と、LLM の LoRA だけを学習する `configs/qwen3_asr/lora_librispeech.yaml` にある。データの準備から WER の測定までの手順は [Qwen3-ASR の学習から評価までの例](qwen3_asr.md)にある。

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

- `hf_checkpoint`（必須）は、HF Hub の model id か、checkpoint のディレクトリである。モデルの形、重み、tokenizer、log-mel の設定をここから読む。
- `encoder` と `projector` には、`type` と、checkpoint の設定から変える値だけを書く。書かない値は checkpoint と同じになる。
- `type` は checkpoint の component と同じものに限る。重みの形が変わる値を書くと、重みを読むときに、形が合わない parameter の名前を含むエラーになる。
- `frozen_components` は、学習しない component の list である（例 `[encoder]`）。名前は `encoder`、`projector`、`language_model` から選ぶ。
- `lora` を書くと、`components` に挙げた component（`encoder` か `language_model`）の linear 層に LoRA を掛け、その component では LoRA の A と B だけを学習する。`r`（rank）と `lora_alpha`（更新に掛ける係数は `lora_alpha / r`）は必須で、`target_modules` は LoRA を掛ける Megatron の linear 層の名前の list である（既定は `[linear_qkv, linear_proj, linear_fc1, linear_fc2]`）。名前と値は HF PEFT の `LoraConfig` と同じ意味で、`linear_qkv` は HF の q・k・v、`linear_fc1` は gate と up に対応する。`frozen_components` と同じ component は挙げられない。
- `lora_adapter` に HF PEFT の adapter のディレクトリを書くと、LoRA の A と B をその値から始める。書かないときは、A は乱数、B は 0 から始める。adapter は `lora` で LoRA を掛けた層と同じ層を、同じ `r` と `lora_alpha` で持つ必要がある。LoRA を掛けずに学習する component の重みが adapter の `modules_to_save` にあれば、それも読む。ないときは `hf_checkpoint` の重みから始める。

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
