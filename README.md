# CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval

(**July 28, 2021**) Add ViT-B/16 with an extra `--pretrained_clip_name`

(**Apr. 22, 2021**) First version 

The implementation of paper [**CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval**](https://arxiv.org/abs/2104.08860). 

CLIP4Clip is a video-text retrieval model based on [CLIP (ViT-B)](https://github.com/openai/CLIP). We investigate three similarity calculation approaches: parameter-free type, sequential type, and tight type, in this work. The model achieve SOTA results on MSR-VTT, MSVD, LSMDC, ActivityNet, and DiDeMo.

![CLIP4Clip](CLIP4Clip.png)

## Requirement
```sh
# From CLIP
conda install --yes -c pytorch pytorch=1.7.1 torchvision cudatoolkit=11.0
pip install ftfy regex tqdm
pip install opencv-python boto3 requests pandas
```

## Data Preparing

**For MSRVTT**

The official data and video links can be found in [link](http://ms-multimedia-challenge.com/2017/dataset). 

For the convenience, you can also download the splits and captions by,
```sh
wget https://github.com/ArrowLuo/CLIP4Clip/releases/download/v0.0/msrvtt_data.zip
```

Besides, the raw videos can be found in [sharing](https://github.com/m-bain/frozen-in-time#-finetuning-benchmarks-msr-vtt) from *Frozen️ in Time*, i.e.,
```sh
wget https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip
```

**For MSVD**

Raw videos can be download from [link](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/). 

The splits and `raw_captions` can be found in the wonderful job [collaborative-experts](https://github.com/albanie/collaborative-experts/blob/master/misc/datasets/msvd/README.md). For the convenience, you can also download them by,
```sh
wget https://github.com/ArrowLuo/CLIP4Clip/releases/download/v0.0/msvd_data.zip
```

**For LSMDC**

You must obtain permission from MPII to download and use the data. The download link is [here](https://sites.google.com/site/describingmovies/download).
The 1000 test clips data is [link](http://www.google.com/url?q=http%3A%2F%2Fdatasets.d2.mpi-inf.mpg.de%2FmovieDescription%2Fprotected%2Flsmdc2016%2FLSMDC16_challenge_1000_publictect.csv&sa=D&sntz=1&usg=AFQjCNGIaGVhCeb6zNfUs2UL1zNzoEtaSg). Read our paper and the [dataloader](./dataloaders/dataloader_lsmdc_retrieval.py) for more information.

**For ActivityNet**

The official websit has made the full dataset available on Google and Baidu drives, see more information at [here](http://activity-net.org/download.html) . The splits can be found in the job [collaborative-experts](https://github.com/albanie/collaborative-experts/tree/master/misc/datasets/activity-net).

**For DiDeMo**

Raw videos can be download from [LisaAnne/LocalizingMoments](https://github.com/LisaAnne/LocalizingMoments). The splits can be found in the job [collaborative-experts](https://github.com/albanie/collaborative-experts/tree/master/misc/datasets/didemo/README.md).


## Compress Video for Speed-up (optional)
```sh
python preprocess/compress_video.py --input_root [raw_video_path] --output_root [compressed_video_path]
```
This script will compress the video to *3fps* with width *224* (or height *224*). Modify the variables for your customization.

## How to Run 

>`--features_path` is the video root path
> 
>`--linear_patch` can be set with `2d` or `3d`
> 
> `--sim_header` can be set with `meanP`, `seqLSTM`, `seqTransf`, or `tightTransf`
> 
> `--pretrained_clip_name` can be set with `ViT-B/32` or `ViT-B/16`
> 
> `--resume_model` can be used to reload the saved optimizer state to continuely train the model, **Note**: need to set the corresponding chechpoint via `--init_model` simultaneously. 

read our paper for more details on `--linear_patch` and `--sim_header`. Test more hyperparameters for better performance. 

Download CLIP (ViT-B/32) weight,
```sh
wget -P ./modules https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
```
or, download CLIP (ViT-B/16) weight,
```sh
wget -P ./modules https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
```

Then, run


*The CLIP (ViT-B/32) is the default setting in the paper, replacing with the ViT-B/16 for better performance.*

### MSRVTT

```sh
DATA_PATH=[Your MSRVTT data and videos path]
python -m torch.distributed.launch --nproc_per_node=4 \
main_task_retrieval.py --do_train --num_thread_reader=0 \
--epochs=5 --batch_size=128 --n_display=50 \
--train_csv ${DATA_PATH}/MSRVTT_train.9k.csv \
--val_csv ${DATA_PATH}/MSRVTT_JSFUSION_test.csv \
--data_path ${DATA_PATH}/MSRVTT_data.json \
--features_path ${DATA_PATH}/MSRVTT_Videos \
--output_dir ckpts/ckpt_msrvtt_retrieval_looseType \
--lr 1e-4 --max_words 32 --max_frames 12 --batch_size_val 16 \
--datatype msrvtt --expand_msrvtt_sentences  \
--feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0  --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header meanP \
--pretrained_clip_name ViT-B/32
```

### MSRVTT evaluation with IGSA (original + augmented queries)

The MSRVTT eval loader now accepts the same three flags as `0_CLIPKG4Vid_MUSE`:
`--aug_json_path`, `--fqs_k`, and `--aggregation_strategy`. No retraining is
needed. Without `--aug_json_path`, evaluation stays original-query-only.
This port currently supports **MSRVTT only**, with either frames or raw videos.
Training inputs/loss are unchanged; if the flags are present during training,
they affect validation/test evaluation and therefore best-checkpoint selection.

For Linux/Colab, run this from the **CLIP4Clip_frames** repo directory:

```bash
export CUDA_VISIBLE_DEVICES=0
DATA_PATH=/content/CLIPKG4Vid_Mamba/datasets/MSRVTT/msrvtt_data
FRAMES_PATH=/content/MSRVTT_frames                  # change to your frames root
CHECKPOINT=/content/CLIP4Clip_frames/ckpts/your_run/best_result.bin  # change this

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
  main_task_retrieval.py \
  --do_eval --datatype msrvtt \
  --val_csv "${DATA_PATH}/MSRVTT_JSFUSION_test.csv" \
  --features_path "${FRAMES_PATH}" --video_data_type frames \
  --init_model "${CHECKPOINT}" \
  --output_dir ckpts/eval_msrvtt_igsa \
  --num_thread_reader 2 --batch_size_val 16 \
  --max_words 32 --max_frames 12 \
  --feature_framerate 1 --slice_framepos 2 \
  --loose_type --linear_patch 2d --sim_header meanP \
  --pretrained_clip_name ViT-B/32 \
  --aug_json_path "${DATA_PATH}/MSRVTT_query_augmentation_haveKG_k_6_captions.json" \
  --fqs_k 6 \
  --aggregation_strategy 1
```

- Set `--init_model` to a **CLIP4Clip checkpoint**, not MUSE/Mamba weights.
  Match `--sim_header`, `--linear_patch`, CLIP backbone, frame count and text
  length to the checkpoint's training settings. The command above assumes
  ViT-B/32, meanP, 2d, 12 frames and 32 tokens.
- `--features_path` is the frames root: `<root>/videoXXXX/*.jpg`, not a
  features pickle or video directory. For `.mp4`/`.webm`, use `--video_data_type video`.
- MSRVTT evaluation reads captions directly from `--val_csv`; `--train_csv`
  and `--data_path` are not required for `--do_eval`.
- `--fqs_k 6` means **1 original + 6 augmented queries**. Videos are not
  replicated for the augmented texts. Text scores are fused before metrics,
  yielding the usual `N queries x N videos` matrix.
- Strategy 1 matches MUSE's active harmonic Weighted RRF:
  weights `1, 0.5, 0.25, 0.5/3, ...`, smoothing constant `1`.
  Strategies 2/3/4 are mean, majority voting with original-score tie-break,
  and max. There is no narration branch or MUSE-specific score normalization.
- JSON format: `{"video123": {"cap_1": {"original": "...", "augment": ["...", "..."]}}}`.
  The original caption is matched exactly. Like MUSE, missing matches use the
  first caption; missing variants repeat the original, **with a warning**.
  A nonexistent JSON file is an error, not a silent baseline fallback.
- Baseline comparison: run the same command/checkpoint/split without the last
  three IGSA arguments and use a different `--output_dir`.
- Logs and both T2V/V2T metrics are in `<output_dir>/log.txt`. If GPU memory
  is insufficient, reduce `--batch_size_val` to 8 or 4.
- Use a CUDA Linux/Colab environment: the original entry point uses NCCL.
  `torch.distributed.run` is the `torchrun` launcher (requires modern PyTorch);
  on old PyTorch, use `python -m torch.distributed.launch --nproc_per_node=1`.

A configurable equivalent is provided:

```bash
FRAMES_PATH=/content/MSRVTT_frames \
INIT_MODEL=/content/CLIP4Clip_frames/ckpts/your_run/best_result.bin \
bash scripts/eval_msrvtt_igsa.sh
```

Override `DATA_PATH`, `AUG_JSON_PATH`, `OUTPUT_DIR`, `SIM_HEADER`, `CLIP_NAME`,
`MAX_WORDS`, `MAX_FRAMES`, `BATCH_SIZE_VAL`, `FQS_K` or `AGGREGATION_STRATEGY`
as needed. Set `AUG_JSON_PATH=""` for baseline evaluation.

Run the CPU regression tests (no checkpoint/dataset downloads needed):

```bash
python -B -m unittest discover -s tests -v
```

### MSVD
```sh
DATA_PATH=[Your MSVD data and videos path]
python -m torch.distributed.launch --nproc_per_node=4 \
main_task_retrieval.py --do_train --num_thread_reader=2 \
--epochs=5 --batch_size=128 --n_display=50 \
--data_path ${DATA_PATH} \
--features_path ${DATA_PATH}/MSVD_Videos \
--output_dir ckpts/ckpt_msvd_retrieval_looseType \
--lr 1e-4 --max_words 32 --max_frames 12 --batch_size_val 16 \
--datatype msvd \
--feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0 --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header meanP \
--pretrained_clip_name ViT-B/32
```

### LSMDC
```sh
DATA_PATH=[Your LSMDC data and videos path]
python -m torch.distributed.launch --nproc_per_node=4 \
main_task_retrieval.py --do_train --num_thread_reader=2 \
--epochs=5 --batch_size=128 --n_display=50 \
--data_path ${DATA_PATH} \
--features_path ${DATA_PATH}/LSMDC_Videos \
--output_dir ckpts/ckpt_lsmdc_retrieval_looseType \
--lr 1e-4 --max_words 32 --max_frames 12 --batch_size_val 16 \
--datatype lsmdc --feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0  --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header meanP \
--pretrained_clip_name ViT-B/32
```

### ActivityNet
ActivityNet is regarded as video-paragraph retrieval in our setting, thus, need more GPUs (or run with multi-node).
```sh
DATA_PATH=[Your ActivityNet data and videos path]
python -m torch.distributed.launch --nproc_per_node=8 \
main_task_retrieval.py --do_train --num_thread_reader=2 \
--epochs=5 --batch_size=128 --n_display=50 \
--data_path ${DATA_PATH} \
--features_path ${DATA_PATH}/Activity_Videos \
--output_dir ckpts/ckpt_activity_retrieval_looseType \
--lr 1e-4 --max_words 64 --max_frames 64 --batch_size_val 16 \
--datatype activity --feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0  --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header meanP \
--pretrained_clip_name ViT-B/32
```

### DiDeMo
DiDeMo is regarded as video-paragraph retrieval in our setting, thus, need more GPUs (or run with multi-node).
```sh
DATA_PATH=[Your DiDeMo data and videos path]
python -m torch.distributed.launch --nproc_per_node=8 \
main_task_retrieval.py --do_train --num_thread_reader=2 \
--epochs=5 --batch_size=128 --n_display=50 \
--data_path ${DATA_PATH} \
--features_path ${DATA_PATH}/DiDeMo_Videos \
--output_dir ckpts/ckpt_didemo_retrieval_looseType \
--lr 1e-4 --max_words 64 --max_frames 64 --batch_size_val 16 \
--datatype didemo --feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0  --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header meanP \
--pretrained_clip_name ViT-B/32
```

# Citation
If you find CLIP4Clip useful in your work, you can cite the following paper:
```bibtex
@Article{Luo2021CLIP4Clip,
  author  = {Huaishao Luo and Lei Ji and Ming Zhong and Yang Chen and Wen Lei and Nan Duan and Tianrui Li},
  title   = {{CLIP4Clip}: An Empirical Study of CLIP for End to End Video Clip Retrieval},
  journal = {arXiv preprint arXiv:2104.08860},
  year    = {2021},
}
```

# Acknowledgments
Our code is based on [CLIP](https://github.com/openai/CLIP) and [UniVL](https://github.com/microsoft/UniVL).
