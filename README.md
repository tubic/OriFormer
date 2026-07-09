# OriFormer

Released data and model weights are available on Hugging Face:
[Tailway/OriFormer](https://huggingface.co/Tailway/OriFormer)

## Environment

Install the dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Important package versions:

- `torch==2.5.1`
- `torchaudio==2.5.1`
- `torchvision==0.20.1`
- `transformers==4.43.0`
- `peft==0.10.0`
- `numpy==2.3.4`
- `pandas==2.3.3`
- `scikit-learn==1.7.2`
- `huggingface-hub==0.36.0`
- `pyBigWig==0.3.25`

## Configure NT Backbone

OriFormer uses the Nucleotide Transformer backbone
`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` from Hugging Face:
[https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-50m-multi-species](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-50m-multi-species)

You can use it in either of the following ways.

### Option 1: Download The Backbone To A Local Directory

Install the Hugging Face CLI if needed:

```bash
pip install -U "huggingface_hub"
```

Download the model to a local folder:

```bash
hf download InstaDeepAI/nucleotide-transformer-v2-50m-multi-species \
  --local-dir ./nucleotide-transformer-v2-50m-multi-species
```

Then use the local path in training:

```bash
--nt_model ./nucleotide-transformer-v2-50m-multi-species
```

If you want to use the released `foundation/` or `finetune/` checkpoints directly, update
`foundation/foundation_meta.json` so that the `nt_model` field points to the same local path:

```json
{
  "nt_model": "./nucleotide-transformer-v2-50m-multi-species"
}
```

### Option 2: Use The Hugging Face Model ID Directly

The scripts also support loading the NT backbone directly from Hugging Face Hub through
`transformers`:

```bash
--nt_model InstaDeepAI/nucleotide-transformer-v2-50m-multi-species
```

For example, foundation training can directly use:

```bash
python train_foundation.py \
  --data_roots ./dataset/HS_dataset ./dataset/MM_dataset \
  --biosamples CCRF-CEM EJ30 GM06990 H9 HCT116 HMEC HeLa-S3 IMR-90 iPS K562 U2OS MEFs mESC \
  --nt_model InstaDeepAI/nucleotide-transformer-v2-50m-multi-species \
  --ifeature_stats ./ifeature_stats/global_ifeature_stats.npz \
  --output_dir ./foundation
```

If you want to use the released `foundation/` or `finetune/` checkpoints without downloading the
backbone locally, update `foundation/foundation_meta.json` and set:

```json
{
  "nt_model": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
}
```

## Download Data And Weights

Download the released files from Hugging Face:
[https://huggingface.co/Tailway/OriFormer](https://huggingface.co/Tailway/OriFormer)

Place the downloaded folders under the repository root with the following layout:

```text
.
|-- train_foundation.py
|-- finetune.py
|-- test.py
|-- npz2npy.py
|-- foundation/
|-- finetune/
|-- ifeature_stats/
`-- dataset/
    |-- HS_dataset/
    |-- MM_dataset/
    |-- AT_dataset/
    `-- GG_dataset/
```

Notes:

- `foundation/` and `finetune/<biosample>/` are released LoRA adapter checkpoints.
- `dataset/*/ag_track/` contains raw AlphaGenome `.npz` track files.
- The training and testing scripts read `ag_track_npy/`, so the raw `.npz` tracks must be converted before training or evaluation.

## Convert AlphaGenome Tracks

Run `npz2npy.py` for each dataset that contains `ag_track/`:

```bash
python npz2npy.py --ag_track_dir ./dataset/HS_dataset/ag_track --out_dir ./dataset/HS_dataset/ag_track_npy
python npz2npy.py --ag_track_dir ./dataset/MM_dataset/ag_track --out_dir ./dataset/MM_dataset/ag_track_npy
python npz2npy.py --ag_track_dir ./dataset/AT_dataset/ag_track --out_dir ./dataset/AT_dataset/ag_track_npy
python npz2npy.py --ag_track_dir ./dataset/GG_dataset/ag_track --out_dir ./dataset/GG_dataset/ag_track_npy
```

## Train Foundation Model

The foundation model is trained on the following 13 biosamples:

- `CCRF-CEM`
- `EJ30`
- `GM06990`
- `H9`
- `HCT116`
- `HMEC`
- `HeLa-S3`
- `IMR-90`
- `iPS`
- `K562`
- `U2OS`
- `MEFs`
- `mESC`

Example command:

```bash
python train_foundation.py \
  --data_roots ./dataset/HS_dataset ./dataset/MM_dataset \
  --biosamples CCRF-CEM EJ30 GM06990 H9 HCT116 HMEC HeLa-S3 IMR-90 iPS K562 U2OS MEFs mESC \
  --nt_model InstaDeepAI/nucleotide-transformer-v2-50m-multi-species \
  --ifeature_stats ./ifeature_stats/global_ifeature_stats.npz \
  --output_dir ./foundation
```

## Fine-Tune On One Biosample

Example:

```bash
BIOSAMPLE=HCT116

python finetune.py \
  --data_roots ./dataset/HS_dataset ./dataset/MM_dataset ./dataset/AT_dataset ./dataset/GG_dataset \
  --biosample ${BIOSAMPLE} \
  --foundation_dir ./foundation \
  --ifeature_stats_dir ./ifeature_stats \
  --output_root ./finetune
```

## Test A Model

Example for a fine-tuned checkpoint:

```bash
BIOSAMPLE=HCT116

python test.py \
  --data_roots ./dataset/HS_dataset ./dataset/MM_dataset ./dataset/AT_dataset ./dataset/GG_dataset \
  --biosample ${BIOSAMPLE} \
  --checkpoint ./finetune/${BIOSAMPLE} \
  --foundation_dir ./foundation \
  --ifeature_stats_dir ./ifeature_stats \
  --output_dir ./test_results/${BIOSAMPLE}
```

To evaluate the released or newly trained foundation checkpoint directly, set:

```bash
--checkpoint ./foundation --foundation_dir ./foundation
```

## Notes

- `train_foundation.py` and `finetune.py` use `bf16=True`. If your GPU does not support BF16, change this to `bf16=False` and use another precision setting if needed.
