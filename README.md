# Multimodal Detection of AI-Generated News (MiRAGeNews)

Detecting fake news where the **image and caption together** were generated or rewritten by AI. Compares an image-only baseline, a reproduced multimodal benchmark model, and a proposed cross-attention model (C3N) on the [MiRAGeNews](https://huggingface.co/datasets/anson-huang/mirage-news) benchmark.

Capstone project for *41004 AI/Analytics Capstone Project* at the University of Technology Sydney (Autumn 2026, grade: High Distinction). 4-person team.

## My role

Data Analyst, responsible for implementing the **proposed model (Model 3, notebook 03)**. Starting from the public C3N code, I adapted it to MiRAGeNews: added projection layers so BLIP-2 image and CLIP text features fit the model, changed the attention depth and dropout, added the few-shot adaptation experiments, and ran training, evaluation and model comparison.

## Problem

Fake news articles now pair a GPT-4-rewritten caption with an image from Midjourney, DALL-E 3 or Stable Diffusion XL. Each part can look believable on its own, so the deception often sits in the **mismatch between image and caption**. A useful detector also has to work on image generators and publishers it never saw during training (out-of-domain, OOD).

## Data

MiRAGeNews (Huang et al. 2024): about 15,000 balanced image-caption pairs.

| Split | Source | Size | Role |
|---|---|---|---|
| train / validation | NYT + Midjourney | 10,000 / 2,500 | Training |
| test1 | NYT + Midjourney | 500 | In-domain test |
| test2 / test3 | BBC / CNN + DALL-E 3 | 500 each | Out-of-domain test |
| test4 / test5 | BBC / CNN + SDXL | 500 each | Out-of-domain test |

![Label distribution](images/label_distribution.png)

## Models

| # | Model | Notebook |
|---|---|---|
| 1 | CLIP-based image-only detector (Cozzolino et al. 2024), pre-trained, no fine-tuning | `notebooks/02_clip_baseline.ipynb` |
| 2 | MiRAGe detector (Huang et al. 2024), reproduced from the [official repo](https://github.com/nosna/miragenews) | not included (run by a teammate) |
| 3 | **C3N with BLIP-2 image + CLIP text features (proposed)** | `notebooks/03_c3n_proposed_model.ipynb` |

Data exploration: `notebooks/01_data_exploration.ipynb`

**Proposed model (C3N)**
- Text: CLIP ViT-L/14@336px features (768-d). Images: BLIP-2 vision features (1408-d). Both projected to a shared 512-d space.
- Bidirectional Transformer cross-attention lets text and image attend to each other; a CNN over the text-image similarity matrix measures cross-modal consistency; a fusion layer combines all three signals.
- Changes from the original C3N: 4 attention layers instead of 8 (news captions are short), dropout 0.4 instead of 0.
- **Few-shot domain adaptation:** add a few labelled examples from each new domain to training (oversampled ×10) and remove them from the test sets before evaluation.
- Adam, learning rate 5e-6, batch size 32, 50 epochs, trained on a free Colab T4 GPU using the MiRAGe authors' pre-extracted features.

## Results

Accuracy on each test split.

| Model | test1 (in-domain) | test2 | test3 | test4 | test5 | OOD avg |
|---|---|---|---|---|---|---|
| CLIP image-only (validation split) | 0.562 | - | - | - | - | - |
| MiRAGe (our reproduction) | 0.964 | 0.750 | 0.776 | 0.772 | 0.838 | 0.784 |
| C3N, 0-shot | 0.994 | 0.666 | 0.692 | 0.808 | 0.882 | 0.762 |
| C3N, 6-shot | 0.988 | 0.773 | 0.775 | 0.877 | 0.899 | 0.831 |
| **C3N, 20-shot** | 0.983 | 0.825 | 0.804 | 0.904 | 0.898 | **0.858** |

The MiRAGe paper reports 83.7% OOD accuracy.

![C3N learning curves](images/c3n_learning_curves.png)

**Note on the 20-shot number.** The saved checkpoint was selected by the average OOD *test* accuracy, which makes 85.8% slightly optimistic. Selecting the epoch by validation accuracy instead gives **84.4%**, and the final epoch gives 85.5%. Both are still above the paper's 83.7%. The notebook contains the full per-epoch log.

## Key findings

1. **Image-only detection is not enough.** The CLIP detector reached 56.2% accuracy and caught only 14% of AI-generated samples, because the manipulation is mostly in the image-caption relationship.
2. **How the modalities interact matters.** Late fusion (MiRAGe) combines independent image and text judgements. Cross-attention (C3N) learns the relationship between them, and adapted much better once it saw a few examples from a new domain.
3. **A handful of labelled examples goes a long way.** Six examples per new domain raised C3N's OOD accuracy from 76.2% to 83.1%.
4. **DALL-E 3 content was the hardest** for every model, since its visual style differs most from Midjourney, the generator seen in training.
5. Bigger encoders and fine-tuning the CLIP backbone did not help with only 10,000 training samples; frozen pre-trained features were more robust.

## Limitations

- Few-shot adaptation assumes labelled examples from each new generator are available, which is not always true in practice.
- Each sample has a single image and caption feature vector; C3N's crop and sub-sentence slots were filled by repetition rather than real object crops.
- Test sets cover DALL-E 3 and SDXL only, which are already older generators.

## How to run

1. Open the notebooks in Google Colab with a GPU runtime.
2. The dataset loads from Hugging Face (`anson-huang/mirage-news`).
3. For notebook 03, download the pre-extracted encodings from the [MiRAGe repository](https://github.com/nosna/miragenews) and set `NOTEBOOK_DIR` so that `encodings/image/<split>/` and `encodings/text/<split>/` exist.

## Team

Sara Khan (Project Manager), Simai Liu (Business Analyst), Seongho Jung (Data Analyst), Tien An Vu (Research & Documentation Lead)

## References

- Huang et al. 2024, *MiRAGeNews: Multimodal Realistic AI-Generated News Detection*, Findings of EMNLP 2024
- Qiao et al. 2025, *Improving multimodal fake news detection by leveraging cross-modal content correlation*, Information Processing & Management
- Cozzolino et al. 2024, *Raising the bar of AI-generated image detection with CLIP*, CVPR Workshops

## Tech stack

Python, PyTorch, Hugging Face Datasets, scikit-learn, pandas, Matplotlib, Google Colab
