# Baseline experiments (zero-shot CLIP)

Data version `v1` (720 images, 72 synthetic menus), OCR engine `paddleocr`, parser `rules`.

| model | template | candidates | top-1 | top-3 | MRR | missing | global R@1 | global R@5 | s/img |
|---|---|---|---|---|---|---|---|---|---|
| clip-vit-base-patch32 | plain | oracle | 0.693 | 0.872 | 0.798 | 0 | 0.104 | 0.297 | 0.016 |
| clip-vit-base-patch32 | plain | ocr | 0.683 | 0.858 | 0.785 | 13 | 0.104 | 0.297 | 0.016 |
| clip-vit-base-patch32 | food | oracle | 0.694 | 0.907 | 0.807 | 0 | 0.072 | 0.243 | 0.016 |
| clip-vit-base-patch32 | food | ocr | 0.679 | 0.889 | 0.790 | 13 | 0.072 | 0.243 | 0.016 |
| clip-vit-base-patch32 | menu | oracle | 0.700 | 0.906 | 0.812 | 0 | 0.058 | 0.229 | 0.016 |
| clip-vit-base-patch32 | menu | ocr | 0.686 | 0.889 | 0.796 | 13 | 0.058 | 0.229 | 0.016 |
| clip-vit-base-patch16 | plain | oracle | 0.740 | 0.901 | 0.832 | 0 | 0.157 | 0.354 | 0.046 |
| clip-vit-base-patch16 | plain | ocr | 0.721 | 0.881 | 0.813 | 13 | 0.157 | 0.354 | 0.046 |
| clip-vit-base-patch16 | food | oracle | 0.760 | 0.921 | 0.848 | 0 | 0.104 | 0.282 | 0.046 |
| clip-vit-base-patch16 | food | ocr | 0.739 | 0.904 | 0.828 | 13 | 0.104 | 0.282 | 0.046 |
| clip-vit-base-patch16 | menu | oracle | 0.750 | 0.922 | 0.843 | 0 | 0.096 | 0.278 | 0.046 |
| clip-vit-base-patch16 | menu | ocr | 0.732 | 0.907 | 0.824 | 13 | 0.096 | 0.278 | 0.046 |

**Chosen for the API:** `openai/clip-vit-base-patch32` with template `menu` (top-1 0.686 on OCR candidates, 13 samples whose true name the OCR/parser lost).

*top-k* = true dish within the top k of its menu's candidates (chance = 1/dishes-per-menu). *missing* = samples whose true name was not among the OCR-extracted candidates (an upper bound on what better OCR/parsing could recover). *global R@k* = text-to-image retrieval of the right photo among all images.
