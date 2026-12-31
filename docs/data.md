# データの準備

学習と評価のデータは lhotse Shar の形式で用意する。コーパスの発話は、コーパスごとの recipe で 1 発話ずつ cut（lhotse で音声と書き起こしをまとめて表すもの）にし、`megatron_speech.data.shar` で shard（決まった数の発話をまとめたファイルの組）に書き出す。

```bash
apptainer/run.sh python -m megatron_speech.data.shar <recipe> <コーパスのディレクトリ> <出力先> --parts <part>...
```

part は、コーパスを学習用や評価用などに分けた部分で、名前はコーパスの配布元が付けたもの（LibriSpeech の `train-clean-100`、`dev-clean` など）を使う。[日本語話し言葉コーパス（CSJ）](https://clrd.ninjal.ac.jp/csj/)では、[ESPnet の recipe](https://github.com/espnet/espnet/tree/master/egs2/csj/asr1) が付けた名前（`train_nodev`、`train_dev`、`eval1`、`eval2`、`eval3`）を使う。

## 出力の形

- 出力先には part ごとのディレクトリ `<出力先>/<part>/` を作り、その中に `cuts.NNNNNN.jsonl.gz`（cut の一覧と、正規化した書き起こし）と `recording.NNNNNN.tar`（FLAC の音声）を同じ番号の対で置く。lhotse の版によっては、tar の索引 `recording.NNNNNN.tar.idx` もできる。
- 1 つの shard には、`--shard-size` 個（既定 1000）の発話を入れる。発話は `--seed`（既定 0）で shuffle してから shard に分ける。
- コーパスの読み込みと書き出しは、`--num-jobs` 個（既定 4）の process で並列に行う。

## recipe

recipe は、抽象 base class `CorpusRecipe`（`megatron_speech/data/recipes/base.py`）を継承した class である。part ごとの `CutSet` は、recipe の `build_cuts` で作る。recipe は `megatron_speech/data/recipes/` に置く。`RECIPES`（`megatron_speech/data/recipes/__init__.py`）は、コマンドの `<recipe>` に渡す名前から recipe の class を引く dict である。コーパスのディレクトリの形と part の名前は、各 recipe の `build_cuts` の docstring に書く。

書き起こしは、Shar に書き出すときに recipe の `normalize_transcript` で正規化する。正規化は、書き起こしを、そのコーパスで学習したモデルに書かせる形（大文字と小文字、句読点、数字の書き方など）にそろえる処理である。正規化の内容はコーパスごとに決め、`normalize_transcript` の docstring に書く。

WER と CER を測るときの正規化は、recipe の `normalize_for_scoring` で行う。使い方は [WER の測定](evaluation.md)にある。

コーパスを加えるときは、`CorpusRecipe` を継承し、`build_cuts`、`normalize_transcript`、`normalize_for_scoring` を実装した class を module に書き、`RECIPES` に登録する。

## codec の出力への変換

音声を生成するモデルは、音声を codec の出力（token の id か latent）に変換してから学習する。codec は学習しないので、変換は学習の前に 1 回だけ行う。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.data.codec_shar \
    --config <設定ファイル> <Shar のディレクトリ> <出力先>
```

- 入力は、`recording` に音声を持つ Shar のディレクトリ（上の出力の `<出力先>/<part>/` など）である。codec の sampling rate と違う音声は、変換の前に resample する。
- 出力先には、入力と同じ番号の `cuts.NNNNNN.jsonl.gz` と `codec_frames.NNNNNN.tar` を置く。cut は入力と同じで、音声の代わりに codec の出力を持つ。lhotse の Shar と同じく、`cuts.NNNNNN.jsonl.gz` の cut は codec の出力の shape を持つので、学習の sampler は tar を読まずに録音のフレーム数を知ることができる。
- codec の出力は、cut ごとに `[channel の数, フレームの数, ...]` の配列である。2 人の対話を 2 channel で録音した音声では、channel ごと（話者ごと）に別々に変換する。
- 学習では、`read_codec_streams`（`megatron_speech/data/codec_shar.py`）で、channel ごとに 1 つの stream として読む。
- Moshi などの学習では、`RecordingStreamsReader`（`megatron_speech/data/recording_streams.py`）で、channel ごとの音声の stream（codebook ごとに分けることもできる）と、1 つの channel の話者の text の stream を読む。text は、その channel の supervision の単語の時刻（`supervision.alignment["word"]`、時刻は録音の始まりからの秒）から作る。
  - 終了時刻が開始時刻より後でない単語は、`drop_words_without_duration` が True のときは text に入れず（Kyutai の moshi-finetune と同じ）、False のときはほかの単語と同じように置く（J-Moshi の学習コードと同じ）。
  - 単語を token にする方法は `transcript_tokenizer`（`megatron_speech/data/transcript_tokenizers.py`）で選ぶ。`SeparateWordTokenizer` は、1 単語ずつ token にし、単語の開始時刻をその単語のすべての token に付ける（Kyutai の moshi-finetune と同じ）。`JoinedWordTokenizer` は、話者の単語をつないだ 1 つの文を token にし、単語の長さを文字数で等分して求めた先頭の文字の時刻を、token ごとに付ける（J-Moshi の学習コードと同じ）。日本語では、単語の間に空白を入れない `space_between_words=False` を使う。
  - 録音を窓に切って学習するとき、text を作る範囲は `RecordingWindowing`（`megatron_speech/data/aligned_streams.py`）の `delay_whole_recording` で決まる。False のときは窓ごとに、その窓で始まる単語だけから作る（Kyutai の moshi-finetune と同じ）。True のときは録音全体で作ってから窓に切る（J-Moshi の学習コードと同じ）。

codec は、設定ファイルの `data.codec` の `type` で選ぶ。Moshi の codec の Mimi を使う例は `configs/codec/mimi.yaml` にある。

```yaml
data:
  codec:
    type: mimi
    checkpoint_file: hf://kyutai/moshiko-pytorch-bf16/tokenizer-e351c8d8-checkpoint125.safetensors
    num_codebooks: 8
```

- `checkpoint_file`（必須）は、Kyutai の形式の重みである。HF Hub のファイルは `hf://<repository>/<ファイル>`、手元のファイルは path で書く。
- `num_codebooks`（必須）は、32 個の codebook のうち、先頭から使う個数である。Moshi は 8 個を使う。
- `max_chunk_seconds`（既定 1200）より長い音声は、この長さごとに区切り、別々に変換する。GPU メモリは、区切り 1 秒あたり約 25 MB を使う（1200 秒で約 30 GB）。メモリが足りないときは、この値を小さくする。区切りの直後のフレームの値は、区切らずに変換したときと変わる。

codec を加えるときは、`Codec`（`megatron_speech/data/codecs/base.py`）を継承した class と設定の class を書き、`CODECS`（`megatron_speech/data/codecs/__init__.py`）に登録する。
