# HF との学習の比較

同じ設定ファイルの学習を、Megatron と Hugging Face（HF）の両方で行い、step ごとの loss と grad norm を比べる。学習のコード（component、loss、optimizer の設定、データの読み込みなど）を変えたときに、学習の結果が HF と同じかを確かめるために使う。

```bash
CUDA_VISIBLE_DEVICES=0 apptainer/run.sh python -m megatron_speech.training.compare_with_hf \
    --config configs/qwen3_asr/finetune_librispeech.yaml --output-dir <出力先> \
    megatron.train-iters=50 megatron.lr-warmup-iters=5
```

Megatron と HF の学習は、順に行う。Megatron の process の数は `megatron.tensor-model-parallel-size` の値になるので、`CUDA_VISIBLE_DEVICES` にはその数の GPU を渡す。HF の学習は 1 つ目の GPU だけで行う。HF の学習では、モデル全体の重みと optimizer の状態が 1 つの GPU に入る必要がある。

## そろえる条件

- 初期の重み: `model.hf_checkpoint`
- データ: 同じ行を同じ順で使う。HF では、行の中の発話を 1 つずつ計算する。
- loss の平均: 1 step のすべての行の、学習の対象の token で平均する。
- optimizer: AdamW の設定、学習率と weight decay の schedule、grad clip は、設定ファイルの値を使う。bias と 1 次元の重みには weight decay を掛けない。
- 精度: `megatron.bf16` が `true` のときは、モデルを bf16 で計算し、勾配の和と重みの更新を fp32 で行う。
- 学習する重み: `model.frozen_components` の component は学習しない。`model.lora` があるときは、HF の側では PEFT で同じ層に LoRA を掛け、LoRA を掛けた component では A と B だけを学習する。
- LoRA の初期値: `model.lora_adapter` の adapter から始める。書かないときは、PEFT が adapter を作るときの初期値（A は乱数、B は 0）の adapter を `initial_adapter` に書き、両方の学習をそこから始める。

HF の側では、HF のモデルと feature extractor、PEFT の LoRA、PyTorch の AdamW と grad clip を使う。学習率と weight decay の schedule だけは、Megatron の class を使う。

設定ファイルの値のうち、`save`、`load`、`valid_shar_dirs` は使わない。`megatron.sequence-parallel`、AdamW 以外の `megatron.optimizer` を指定するとエラーになる。data parallel には対応していない。

## 出力

- `steps.jsonl`: 1 行が 1 step で、Megatron と HF の `loss` と `grad_norm` を書く。`loss` はその step の更新の前の値、`grad_norm` は clip の前の値である。
- `run.yaml`: Megatron の学習に使った設定ファイル
- `initial_adapter`: `model.lora` があり `model.lora_adapter` がないときに書く、LoRA の初期値の PEFT の adapter
- `megatron.log`: Megatron の学習の log。`steps.jsonl` の Megatron の値はここから読むので、loss は 7 桁、grad norm は小数 3 桁に丸められている。

## 結果の読み方

最初の数 step の差を見る。学習を続けると、GPU の計算のわずかな差が step ごとに広がるので、後の step の loss は、同じ設定の HF どうしでも一致しない。Qwen3-ASR-1.7B を LibriSpeech で学習すると、fp32 の HF どうしの loss の差は、2 step 目まで 0 で、6 step 目に 4% になった。後の step の差は、同じ設定で 2 回学習したときの差と比べる。
