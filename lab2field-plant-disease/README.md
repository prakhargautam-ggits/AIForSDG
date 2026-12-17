# lab2field-plant-disease

Code, image lists and results for the paper

> P. Gautam, A. Chaturvedi, S. Nema, "Few-Shot Domain Adaptation of Frozen Vision Transformer Foundation Models for Lab-to-Field Plant Disease Recognition," IEEE IATMSI 2027 (submitted).

The study trains linear classifiers on frozen image embeddings (MobileNetV3-L, EfficientNet-B0, ResNet-50, DINOv2 ViT-S/14 and ViT-B/14, CLIP ViT-B/16, BioCLIP ViT-B/16). It measures how well models trained on laboratory images (PlantVillage) transfer to in-the-wild images (PlantDoc), and how many labelled field images per class the laboratory set is worth. Everything runs on a CPU.

## Data

The images are not redistributed here. Download them from the original sources:

- PlantVillage: Hugging Face dataset `mohanty/PlantVillage` (`data.zip`, `splits/color_{train,test}.txt` leaf-grouped split, segmented images in the same zip)
- PlantDoc: Hugging Face dataset `agyaatcoder/PlantDoc` (object-detection release with leaf bounding boxes)
- PlantWild (external test set): Hugging Face dataset `uqtwei2/PlantWild` (`plantwild.zip`, v1; licence CC BY-NC-ND 4.0)

`data/meta.csv` lists every image used: file name, source, split, view (whole image or leaf crop), class label and original path or id. `data/meta_seg.csv` lists the background-removed PlantVillage images. `data/pd_dups.csv` lists PlantDoc test images that duplicate a training image. `data/meta_pw.csv` lists the PlantWild test images (PlantDoc duplicates removed). The PlantDoc-to-PlantVillage class mapping is the `MAP` dictionary in `code/prep.py`.

## Reproducing

```bash
pip install -r requirements.txt
export L2F_ROOT=$(pwd)            # repository root; downloads go to $L2F_ROOT/data
python code/prep.py               # builds data/img and data/meta.csv from the downloads
python code/dedup.py              # data/pd_dups.csv
for b in mobilenetv3 efficientnet_b0 resnet50 dinov2_s dinov2_b clip_b16 bioclip; do
  bash code/run_chunked.sh $b                    # frozen features, results/feat_<b>.npy
  bash code/run_chunked.sh $b meta_seg.csv _seg  # background-removed PlantVillage
done
python code/experiments.py        # all linear-probe experiments -> results/results.json
for s in 0 1 2; do python code/ft.py $s; done   # fine-tuned MobileNetV3 reference
python code/addft.py              # adds the fine-tuned runs and Holm correction
python code/extra.py              # prompt-ensemble zero-shot, per-class recall, SD ranges
python code/prep_pw.py            # PlantWild external test set -> data/meta_pw.csv
for b in mobilenetv3 efficientnet_b0 resnet50 dinov2_s dinov2_b clip_b16 bioclip; do bash code/run_chunked.sh $b meta_pw.csv _pw; done
python code/ext.py                # external PlantWild evaluation
python code/maketex.py && python code/figs.py   # every number, table and figure of the paper
```

Feature extraction takes a few hours on two CPU cores. Seeds are fixed in the scripts (PlantVillage draws: seeds 0-4; few-shot draws: 1000-1009; fine-tuning: 0-2).

## Results included

`results/results.json` holds every reported number (per-seed metrics, few-shot draws, paired tests with Holm-adjusted p-values, zero-shot and per-class results). `results/ft_mnv3_seed*.json` hold the fine-tuned model's predictions, `results/info_*.json` parameter counts and latency.

## Licence

Code: MIT. The datasets keep their own licences.
