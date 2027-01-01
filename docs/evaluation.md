# WER の測定

Hugging Face（HF）形式の Qwen3-ASR のモデル（HF Hub の model id か、checkpoint のディレクトリ）で発話を書き起こし、WER（word error rate）と CER（character error rate）を測る。評価のデータには、[データの準備](data.md)の手順で書き出した lhotse Shar の 1 つの part を使う。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer <recipe> <モデル> <Shar のディレクトリ> <出力先>
```

- 計算の dtype は checkpoint の dtype である。最大の token 数などの生成の設定は、checkpoint の `generation_config.json` で決める。
- [PEFT](https://huggingface.co/docs/peft) の adapter を付けて測るときは、`<モデル>` に adapter の学習を始めたときのモデルを渡し、`--adapter` に adapter のディレクトリを渡す。
- 言語は、既定ではモデルに判定させる。`--language English` のように指定すると、prompt で言語を固定する。
- 発話は長さの順に並べ、padding を含めた音声の合計が `--max-batch-duration` 秒（既定 400）以下になるように batch にまとめる。GPU のメモリが足りないときは、この値を小さくする。

## WER と CER の定義

WER は、置換、削除、挿入の誤りの単語数の合計を、参照の単語数の合計で割った値である。発話ごとの WER の平均ではない。CER は、同じ計算を文字の数で行った値である。単語の間の空白も 1 文字と数える。日本語のように単語を空白で区切らない言語では、CER を使う（WER は、発話全体を 1 単語と数えた値になる）。

参照と仮説は、recipe の `normalize_for_scoring` で正規化し、空白で区切った単語または文字を比べる。正規化は、表記だけの違い（句読点や数字の書き方など）を誤りに数えないために行う。その内容はコーパスごとに決め、`normalize_for_scoring` の docstring に書く。

## 出力

- `wer.json`: WER と CER、それぞれの誤りの種類ごとの数、参照の単語数と文字数、発話数、音声の長さ、書き起こしにかかった時間（秒、モデルの読み込みは含まない）
- `utterances.jsonl`: 発話ごとの id、参照、仮説と、正規化した参照と仮説

# Moshi の loss の測定

Kyutai の形式の checkpoint（moshiko、J-Moshi、LLM-jp-Moshi など）を [`moshi`](https://github.com/kyutai-labs/moshi) パッケージで読み、評価データの text と音声の loss を測る。評価のデータには、[codec の出力への変換](data.md#codec-の出力への変換)の手順で Mimi の出力に変換した、2 channel の対話の Shar を使う。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.moshi_loss \
    <checkpoint> <text の tokenizer> <Shar のディレクトリ> <出力先>
```

- `<checkpoint>`（`model.safetensors`）と `<text の tokenizer>`（SentencePiece のモデル）は、手元のファイルの path か `hf://<repository>/<ファイル>` で渡す。モデルの構成が moshiko と違うときは、`LMModel` の引数を書いた JSON ファイルを `--lm-config` に渡す。
- `--moshi-channel` は、Moshi の側の話者の channel（既定 0）である。もう一方の channel は user の音声になる。
- `--max-window-frames` は、録音を切る窓の長さの上限（既定 1250 フレーム、100 秒）である。モデルの context（moshiko では 3000 フレーム）より長くできない。

引数の既定値は、Kyutai の [moshi-finetune](https://github.com/kyutai-labs/moshi-finetune) の設定である。[J-Moshi の学習コード](https://github.com/nu-dialogue/moshi-finetune)の設定で測るときは、次の引数を加える。単語を空白で区切る言語では、`--space-between-words` も加える。

```bash
    --max-window-frames 2048 --min-window-frames 128 --split-evenly --delay-whole-recording \
    --join-words --keep-words-without-duration --keep-and-shift --divide-by-frame-duration \
    --fill-first-padding-frame --end-of-padding-weight 1 --average-padding-separately
```

`--join-words` から `--fill-first-padding-frame` までの text の stream の設定は、[データの準備](data.md#codec-の出力への変換)で説明した部品の設定に対応する。

## loss の定義

- text の loss は、text の token の cross entropy の重みつき平均である。重みは、PAD（単語のないフレームの token）が `--padding-weight`（既定 0.5）、EPAD（単語の直前のフレームの token）が `--end-of-padding-weight`（既定 0.5）、ほかの token が 1 である。
- `--average-padding-separately` を付けると、text の loss は、PAD 以外の token と PAD の token に分けて求めた 2 つの値の和になる。それぞれの値は、重みをかけた cross entropy の和を token の数で割ったものである。
- 音声の loss は、Moshi の側の codebook の cross entropy の重みつき平均である。重みは、最初の codebook が `--first-codebook-weight`（既定 100）、ほかの codebook が 1 である。
- 評価データ全体の loss は、すべての窓の和を足してから 1 回だけ割って求める。学習の log に出る loss は micro-batch ごとの loss の平均なので、同じデータでも値が異なる。

次の token は、学習コードでは loss に入るが、この測定では入れない。このリポジトリの学習でも loss に入れない。

- J-Moshi の学習コードは、遅延で録音の末尾に足した text の PAD（録音ごとに 1 フレーム）を loss に入れる。
- Kyutai の moshi-finetune は、録音の最後の窓がほかの窓より短いとき、遅延させた codebook の最後のフレームを loss に入れる。

## 出力

- `loss.json`: text の loss、音声の loss とその和、token の種類（PAD、EPAD、ほかの text、最初の codebook、ほかの codebook）ごとの重みなしの cross entropy の平均と token の数、窓の数、設定
- `windows.jsonl`: 窓ごとの録音の id、フレームの範囲と、token の種類ごとの cross entropy の和、重みをかけた和、重みの和、token の数。録音全体を遅延させる設定では、フレームの番号は遅延させて最初のフレームを足した録音のものである。
