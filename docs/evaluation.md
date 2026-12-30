# WER の測定

Hugging Face（HF）形式の Qwen3-ASR のモデル（HF Hub の model id か、checkpoint のディレクトリ）で発話を書き起こし、WER（word error rate）を測る。評価のデータには、[データの準備](data.md)の手順で書き出した lhotse Shar の 1 つの part を使う。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.evaluation.wer <recipe> <モデル> <Shar のディレクトリ> <出力先>
```

- 計算の dtype は checkpoint の dtype である。最大の token 数などの生成の設定は、checkpoint の `generation_config.json` で決める。
- [PEFT](https://huggingface.co/docs/peft) の adapter を付けて測るときは、`<モデル>` に adapter の学習を始めたときのモデルを渡し、`--adapter` に adapter のディレクトリを渡す。
- 言語は、既定ではモデルに判定させる。`--language English` のように指定すると、prompt で言語を固定する。
- 発話は長さの順に並べ、padding を含めた音声の合計が `--max-batch-duration` 秒（既定 400）以下になるように batch にまとめる。GPU のメモリが足りないときは、この値を小さくする。

## WER の定義

WER は、置換、削除、挿入の誤りの単語数の合計を、参照の単語数の合計で割った値である。発話ごとの WER の平均ではない。

参照と仮説は、recipe の `normalize_for_scoring` で正規化し、空白で区切った単語を比べる。正規化は、表記だけの違い（句読点や数字の書き方など）を誤りに数えないために行う。その内容はコーパスごとに決め、`normalize_for_scoring` の docstring に書く。

## 出力

- `wer.json`: WER、誤りの種類ごとの数、参照の単語数、発話数、音声の長さ、書き起こしにかかった時間（秒、モデルの読み込みは含まない）
- `utterances.jsonl`: 発話ごとの id、参照、仮説と、正規化した参照と仮説
