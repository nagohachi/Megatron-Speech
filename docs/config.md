# 設定ファイル

`megatron_speech.training.train` の `--config` に渡す YAML は 3 つの節からなる。

```yaml
model:     # 何を作るか（model.type で recipe を選ぶ）
data:      # recipe ごとのデータ設定
megatron:  # Megatron-LM のコマンドライン引数（{micro-batch-size: 1, bf16: true} の形）
```

`model.type` には、次のどれかを書く。

- `speech_llm`: 学習済みの Qwen3-ASR から始める学習。設定は[下の節](#speech-llmmodeltype-speech_llm)にある。
- `moshi`: Kyutai の Moshi の、乱数の重みからの学習。設定は[下の節](#moshimodeltype-moshi)にある。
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
- `load` のディレクトリに checkpoint があると、最後に保存した step から学習を再開する。まだないときは、最初から学習する（Megatron-LM の log に `will start from random` と出るが、speech LLM は `model.hf_checkpoint` の重みから、Moshi は `model.kyutai_checkpoint` があればその重みから始まる）。`save` と同じディレクトリを書いておけば、同じコマンドで再開できる。
- `no-save-optim: true` では、optimizer の状態を保存しない。Qwen3-ASR-1.7B の全パラメータの学習では、1 回の保存が 27 GB から 3.8 GB になる。[checkpoint の書き出し](export.md)にだけ使う checkpoint で指定し、学習の再開に使う checkpoint では指定しない。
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

## Moshi（`model.type: moshi`）

Kyutai の [Moshi](https://github.com/kyutai-labs/moshi)（text と 2 人の話者の音声の codebook を、フレームごとに 1 step ずつ読んで予測するモデル）を学習する recipe である。重みは、Kyutai の checkpoint の値か乱数から始める。データは、[codec の出力への変換](data.md#codec-の出力への変換)で作った、2 channel の対話の Shar である。例は `configs/moshi/small_random.yaml`（乱数の重みから学習する設定）と `configs/moshi/small_from_kyutai.yaml`（Kyutai の checkpoint から、Kyutai の moshi-finetune と同じ optimizer と学習率で学習する設定）にある。

```yaml
model:
  type: moshi
  lm_config: {dim: 1024, text_card: 32000, n_q: 16, dep_q: 8, card: 2048, ...}

data:
  train_shar_dirs: [<Shar のディレクトリ>]
  text_tokenizer: hf://kyutai/moshiko-pytorch-bf16/tokenizer_spm_32k_3.model
  token_bucketing_config:
    max_tokens_per_batch: 2502
    max_tokens_per_example: 1251

megatron:
  tensor-model-parallel-size: 2
  global-batch-size: 16
```

### model

- `lm_config`（必須）は、Kyutai の `LMModel` の引数である。Kyutai の形式の checkpoint の `config.json` と同じ形で書く。temporal transformer（フレームごとに text と音声を読む transformer）の形、depth transformer（1 フレームの中で codebook を順に予測する transformer）の形、codebook の数と遅延をここから決める。`delays` と、`LMModel` の既定値が Moshi と違う `depformer_multi_linear: true`、`depformer_weights_per_step: true`、`depformer_pos_emb: none` は、省略できない。
- `kyutai_checkpoint` に Kyutai の形式の checkpoint のディレクトリ（moshiko などを `hf download kyutai/moshiko-pytorch-bf16 --local-dir <ディレクトリ>` で保存したもの）を書くと、重みをその値から始める。書かないときは乱数から始める。checkpoint の重みの形は `lm_config` と同じでなければならない。checkpoint に `config.json` があるときは、その `LMModel` の設定（ファイル名などの moshi が読む設定を除く）が `lm_config` と違うと、違う設定の名前を書いたエラーになる。moshiko には `config.json` がない。
- `first_codebook_weight_multiplier`（既定 100）は、音声の loss での、最初の codebook の重みである。ほかの codebook の重みは 1 である。
- `text_loss_weight` と `audio_loss_weight`（既定はどちらも 1）は、学習する loss（text の loss と音声の loss の重みつき和）での重みである。
- 既定値は、Kyutai の [moshi-finetune](https://github.com/kyutai-labs/moshi-finetune) の設定例と同じである。text の loss は、micro-batch ごとの、PAD と EPAD の重みをつけた cross entropy の平均である（Kyutai の moshi-finetune と同じ）。J-Moshi の学習コードの平均の取り方（PAD とほかの token に分けて平均して足す）は選べない。

### data

- `train_shar_dirs`（必須）、`valid_shar_dirs`、`token_bucketing_config`（必須）、`num_workers` は、[speech LLM の data](#data) と同じである。token の数は、窓の長さ（遅延のあとのフレーム数と最初のフレーム）で数える。
- `text_tokenizer`（必須）は、text の SentencePiece のモデルである。手元のファイルの path か `hf://<repository>/<ファイル>` で書く。
- `moshi_channel`（既定 0）は、Moshi の側の話者の channel である。もう一方の channel は user の音声になり、モデルはそれを読むだけで予測しない。
- `text_stream` には text の置き方を、`windows` には録音を窓に切る方法を書く。`padding_weight` と `end_of_padding_weight`（既定はどちらも 0.5）は、text の loss での PAD と EPAD の重みである。既定値は Kyutai の moshi-finetune の設定である。[J-Moshi の学習コード](https://github.com/nu-dialogue/moshi-finetune)と同じデータにする設定は、次のとおりである（[Moshi の loss の測定](evaluation.md#moshi-の-loss-の測定)の J-Moshi の引数と同じ）。単語を空白で区切る言語では、`text_stream` に `space_between_words: true` も加える。

```yaml
data:
  text_stream: {keep_and_shift: true, divide_by_frame_duration: true, fill_first_padding_frame: true, join_words: true, drop_words_without_duration: false}
  windows: {max_frames: 2048, min_frames: 128, split_evenly: true, delay_whole_recording: true}
  end_of_padding_weight: 1
```

- 各設定の意味は `MoshiTextStreamConfig` と `MoshiWindowConfig`（`megatron_speech/data/moshi.py`）にある。
- 1 つの窓の長さは、`lm_config.context` 以下でなければならない。

### megatron

- temporal transformer の形は `lm_config` から決まるので、書かなくてよい。
- `seq-length` の既定は `max_tokens_per_batch`、dropout の既定は 0 である。
- `make-vocab-size-divisible-by`（既定 128）は、text の表と codebook の表の行数を揃える倍数である。text の表は、さらに tensor parallel の大きさを掛けた倍数まで揃える。
- `micro-batch-size`（1）、`dataloader-type`（`external`）、`calculate-per-token-loss`（`false`）は変えられない。1 step の loss は、micro-batch ごとの loss の平均である（Kyutai の moshi-finetune と同じ）。
