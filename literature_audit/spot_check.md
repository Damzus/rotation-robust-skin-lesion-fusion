# Independent spot check of literature-audit CSVs

Date: 2026-11-29. The CSV files were not edited. Full texts came from arXiv PDFs, publisher open-access PDFs (Springer, Nature, SciTePress), Europe PMC full-text XML and NCBI PMC efetch XML. Each coded field was checked against the paper text. Quotes are verbatim from the full text.

Verdict key:
- **confirmed**: the coded value matches the paper.
- **confirmed (minor omission)**: the value is not wrong, but the paper reports something more that the code leaves out. These are not counted as errors.
- **WRONG**: the paper contradicts the code. These are counted as errors.

## Row selection (deterministic)

**File A (lit_rotation.csv).** The candidates were full-text rows only (rows 12 and 24 are abstract-only). Two rules were applied in order:
- Rule 1: include every full-text row whose `fill_reported` value does not begin with a bare "not reported". A row whose value starts "not reported" but goes on to give a quoted fill method also counts. This picks rows **1, 3, 4, 8, 23**.
- Rule 2: for each `split_level` category not yet covered, take the first full-text row in file order. The only category left was lesion/patient, so this adds row **13**.

Coverage: image (rows 1 and 23), not reported (row 3), official challenge split (row 4), external prospective test set (row 8), lesion/patient (row 13).

**File B (lit_ham_splits.csv).** For each distinct `split_level` category, the first full-text row in file order was taken:
- lesion: row **1**
- image + lesion: row **2**
- patient: row **8**
- image (explicit random): row **9**
- image (implied): row **11**
- not reported: row **17**

Rows 9, 11 and 17 satisfy the "at least 2 not reported or image-level" requirement. Rows 1 and 2 are also two of the four leakage papers.

The fields checked per row:
- File A (8 fields): datasets, split_level, rotation_test, fill_reported, interpolation_reported, metrics, multiple_seeds, access.
- File B (8 fields): split_level, split_ratio, duplicate_or_lesion_handling, oversampling_before_split, headline_accuracy, balanced_metrics, multiple_seeds_or_cv, access.

---

## File A: lit_rotation.csv

### A1. Zhang et al., Rotation meanout network (arXiv:2208.00627 / CBM 151)
- datasets: confirmed. "25,331 images across 8 different diagnostic categories" (ISIC 2019).
- split_level: confirmed. "We divide the dataset into the training set, validation set, and testing set according to the ratio of 8:1:1." No lesion or patient grouping is mentioned.
- rotation_test: confirmed. No input-image rotation test. Rotation is applied to feature maps at 90/60/45 degree intervals (Table 5). The paper also says "rotation augmentation is not used here".
- fill_reported: confirmed. "For the interval [≠] 90, we pad the boundary region of the feature maps using zero". This applies to feature maps only, and nothing is said about input images.
- interpolation_reported: confirmed. "We use bilinear interpolation for rotating" (feature maps).
- metrics: confirmed (minor omission). Precision, sensitivity, specificity, Kappa, ROC/AUC (Fig. 5) and retrieval mAP are all present. Retrieval also reports mRR@10, which the code does not list.
- multiple_seeds: confirmed. "The results of the experiments are averaged multiple times and the standard deviations (SD) are reported." The number of runs is not stated.
- access: confirmed (full text).

### A3. Gonzalez-Diaz, ISIC 2017 report (arXiv:1703.01976)
- datasets: confirmed (minor omission). The ISIC 2017 challenge data is used. The report also uses "the ISIC 2016 training dataset", annotated by dermatologists for the structure-segmentation network.
- split_level: confirmed (not reported). No train/validation/test description appears anywhere in the report.
- rotation_test: confirmed. There is no robustness test. "for each given clinical case c, we generate an augmented set of 24 images". The angles are not stated. The 24 views are also combined at inference (Eq. 2 factorisation over views).
- fill_reported: confirmed (crop). "we find and crop the largest inner rectangle ensuring that all pixels belong to the original image".
- interpolation_reported: confirmed (not reported). The full text contains no interpolation term.
- metrics: confirmed (not reported). The report describes the method only and gives no results.
- multiple_seeds: confirmed (not reported).
- access: confirmed.

### A4. Perez et al., Data augmentation for skin lesion analysis (arXiv:1809.01442)
- datasets: confirmed (ISIC 2017; "train dataset (2000 images)").
- split_level: confirmed. "official validation dataset (150 images)", "official test dataset (600 ...".
- rotation_test: confirmed. "averaging the predictions for 64 randomly augmented copies". Scenario D is "Rotate the image by up to 90". No per-angle results are given.
- fill_reported: confirmed. "New pixels are filled symmetrically at edges".
- interpolation_reported: confirmed (not reported). No interpolation term appears in the text.
- metrics: confirmed (melanoma AUC only).
- multiple_seeds: confirmed. "Error bars represent the standard deviation for 6 runs."
- access: confirmed.

### A8. Hekler et al., Multiple dermoscopic photographs (arXiv:2306.02800 / JAAD)
- datasets: confirmed. Training uses "HAM10000 and BCN20000 subsets ... 29,562 images" and the test set is SCP2 with "656 unique lesions".
- split_level: confirmed. The test set is external and prospective. "we randomly sampled one image per lesion".
- rotation_test: confirmed. MV-Artificial uses fastai TTA with "max_rotate 90", "flip_vert True" and five additional images.
- fill_reported: confirmed. The supplementary table lists "pad_mode zeros".
- interpolation_reported: confirmed (not reported). It is not stated in the main text or the supplement.
- metrics: confirmed (AUROC, ECE, maximum confidence change).
- multiple_seeds: confirmed. One final model was trained. "we repeated the downsampling step ... five times". Five-fold CV was used only for the hyperparameter search.
- access: confirmed (arXiv version).

### A13. Gandikota et al., Orbit mapping (arXiv:2209.11916)
- datasets: confirmed (HAM10000, CIFAR10, CUB-200, RotMNIST).
- split_level: confirmed. "split into 8912 train and 1103 validation images using stratified split, ensuring there are no duplicates with the same lesion ids in the train and validation sets".
- rotation_test: confirmed. "test images rotated in steps of 1 using bilinear interpolation", with average and worst-case accuracy.
- fill_reported: confirmed (not reported). The text has no padding, fill, zero or corner wording for image rotation.
- interpolation_reported: confirmed. Bilinear for the HAM10000 test. The nearest/bicubic ablation (Table 2) is "on standard CIFAR10" only.
- metrics: confirmed (clean, average and worst-case accuracy).
- multiple_seeds: confirmed. "over 5 runs" (Table 1 caption, which covers HAM10000).
- access: confirmed.

### A23. Haindl & Zid, Melanoma recognition (VISAPP 2022)
- datasets: confirmed. The paper uses 23,901 images: 2018 JID Editorial, HAM10000, MSK, SONIC and UDA. The code says "incl.", so leaving out UDA is acceptable.
- split_level: confirmed. "We have used the leave-one-out approach for the classification rate estimation". This is image-level, and MSK has "3 to 5 images per lesion".
- rotation_test: confirmed (none). Only flipped versions are mentioned, as a hypothetical augmentation.
- fill_reported: confirmed (not applicable).
- interpolation_reported: confirmed (not applicable). Only subsampling "to the width of 512 px" is described.
- metrics: confirmed (minor omission). Accuracy, per-class sensitivity and precision are reported. Table 3 also gives specificity for 2DSCAR.
- multiple_seeds: confirmed (not reported). Leave-one-out with 1-NN is deterministic.
- access: confirmed.

**File A error rate: 0 / 48 fields WRONG (0%)**, plus 3 minor omissions. All 9 sampled "not reported" codes held up after the methods, setup and supplements were searched.

---

## File B: lit_ham_splits.csv

### B1. Ecer et al., Discover AI 6:1530 (10.1007/s44163-026-02558-5)
- split_level: confirmed (lesion).
- split_ratio: confirmed. "5334, 1068 and 1068 lesions (71.4%, 14.3% and 14.3%)" and "7133, 1426 and 1456 images".
- duplicate_or_lesion_handling: confirmed. The abstract says "split at the lesion level into training, validation, and test sets, so that every image of a given lesion was assigned to a single partition". The methods add "asserted programmatically ... executed on every run" and use lesion-level bootstrap.
- oversampling_before_split: confirmed (no). The only augmentation is "random horizontal and vertical flips and small rotations" on training images, with categorical cross-entropy.
- headline_accuracy: confirmed. "0.807 ± 0.002 ... 0.817 ± 0.002 ... 0.808 ± 0.006".
- balanced_metrics: confirmed (minor omission). The code also leaves out macro-averaged sensitivity (0.594/0.638/0.614), which equals balanced accuracy, and macro specificity.
- multiple_seeds_or_cv: confirmed. "Each architecture was trained three times".
- access: confirmed. The note "three to six percentage points higher under an image-level split" is also confirmed.

### B2. Liu et al., J. Imaging 12(9):437 (10.3390/jimaging12090437)
- split_level: confirmed. The main split is image-level ("Following the split of Datta et al. ... does not enforce lesion-level separation"), with a lesion-disjoint check in Appendix Table A7.
- split_ratio: confirmed. "9187 samples are used for training and 828 for testing" and "Per-lesion 9018/997".
- duplicate_or_lesion_handling: confirmed. "accuracy decreased from 93.12% (seed 42) ... to 86.45%", which is "−6.67 pp".
- oversampling_before_split: **WRONG**. The code says "not reported". The paper says: "SMOTE was applied only after the train/test split and only for teacher pretraining. No synthetic samples were used in validation or testing". The correct value is "no (training-only SMOTE for teacher pretraining, after split; online flips/rotation/colour jitter/MixUp/CutMix)".
- headline_accuracy: confirmed. "LaHKD ... 93.33 ± 0.42%".
- balanced_metrics: confirmed. Per-class P/R/AUC are given, along with "macro-AUC of 96.9%" and weighted P/R/AUC.
- multiple_seeds_or_cv: confirmed. "five random seeds: [42, 56, 123, 246, 2024]" and "Two-sided paired t-tests".
- access: confirmed (Europe PMC PMC13608435).

### B8. Najjar et al., Sci Rep (10.1038/s41598-025-24081-w)
- split_level: confirmed. "patient-level splitting is followed strictly, i.e., images belonging to the same patient do not occur in more than one subset". The grouping variable is not named.
- split_ratio: confirmed. "80% of the dataset for training ... 10% validation and 10% test", with "random_state=101".
- duplicate_or_lesion_handling: confirmed. "standard training, validation and test splits of HAM10000" and "duplicate or near-duplicate images were not shared across splits".
- oversampling_before_split: confirmed (no). "standard cross-entropy loss without class weighting" and "The test set underwent only resizing and normalization".
- headline_accuracy: **WRONG**. 98.67% is the PH2 result, not HAM10000. The abstract says: "accuracies of 97.9%, 97.1%, and 98.67% on MSK10000, HAM10000, and PH2 datasets, respectively". The conclusion repeats "HAM10000 and MSK10000 ... 97.1% and 97.9% accuracy". The correct value is **97.1**.
- balanced_metrics: confirmed (minor omission). The paper also reports "macro-averaged precision, recall, specificity, and F1" and HAM10000 "macro-average=0.966" AUC.
- multiple_seeds_or_cv: confirmed. HAM10000 has a single seeded split, and "5-fold validation splitting is used for the PH2 dataset".
- access: confirmed.

### B9. Srinivasu et al., Sensors 21:2852 (10.3390/s21082852)
- split_level: confirmed. "A random (rand) function is applied to split the data into the training data (7224) and validation data (1255)."
- split_ratio: confirmed. "training data, validation data, and testing data of 85%, 5%, and 10%".
- duplicate_or_lesion_handling: confirmed (not reported).
- oversampling_before_split: confirmed (unclear). "we performed data augmentation techniques to balance all types of lesions to the same range of images. The dataset is divided into three parts ...". The order is implied but not explicit.
- headline_accuracy: confirmed. "accuracy of 85.34%" (Table 3).
- balanced_metrics: **WRONG**. The code says "not reported". The paper reports "Sensitivity, Specificity, Accuracy, Jaccard Similarity Index (JSI), and Mathew Coefficient Correlation (MCC)" (Table 3: Sen 88.24, Spec 92.00, MCC 86.00). The correct value is "sensitivity, specificity, JSI, MCC (averaging not stated); no balanced accuracy or macro metrics".
- multiple_seeds_or_cv: borderline (not counted as an error). There are no seeds or CV. The text vaguely says "The values are evaluated on repeated execution of the proposed model with a varied training level" and "repeated experimentation", without giving a count. A more accurate value would be "not reported (vague 'repeated execution'; no count/seeds)".
- access: confirmed (full text; NCBI PMC8074091).

### B11. Aladhadh et al., Sensors 22:4008 (10.3390/s22114008)
- split_level: confirmed (image, implied). No grouping is mentioned.
- split_ratio: confirmed (70/20/10).
- duplicate_or_lesion_handling: confirmed (not reported).
- oversampling_before_split: confirmed (yes as described). "Table 1 shows the number of images in the original dataset and the number of images in the preprocesses dataset. As a result, 70% of the data were used for training, 20% for validation, and 10% for testing."
- headline_accuracy: confirmed. "The overall test accuracy was 96.14%."
- balanced_metrics: confirmed. Tables 2 and 3 give "Class-Wise Accuracy". Per-class precision, recall and F1 are in Table 4.
- multiple_seeds_or_cv: confirmed (not reported).
- access: confirmed (PMC9182815).

### B17. Naeem et al., MedFusionNet, Sci Rep 15:43811 (10.1038/s41598-025-31816-2)
- split_level: confirmed (not reported). The methods, training and results sections were searched. No train/test partition or ratio is given.
- split_ratio: confirmed (not reported).
- duplicate_or_lesion_handling: confirmed (not reported).
- oversampling_before_split: confirmed. "By incorporating SMOTE into our preprocessing pipeline" and "SMOTE ensures a balanced distribution ... during training". Its timing relative to any split is not stated.
- headline_accuracy: confirmed (98.80%).
- balanced_metrics: confirmed. Only AUC is defined as macro ("The final score is determined by macro-..."). The averaging of precision and recall is not stated.
- multiple_seeds_or_cv: confirmed (not reported).
- access: confirmed.

**File B error rate: 3 / 48 fields WRONG (6.3%).** Errors appear in 3 of the 6 rows (B2, B8, B9). There is also 1 borderline field and 2 minor omissions. Of the 11 sampled "not reported" codes, 2 failed (B2 oversampling and B9 balanced metrics), 1 is borderline (B9 seeds) and 8 held.

**Combined: 3 / 96 fields wrong (3.1%).**

---

## Leakage-paper citations (CrossRef / arXiv API)

1. Abhishek, K., Jain, A., Hamarneh, G. "Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets." *Scientific Data* 12(1), Article 196 (2025). doi:10.1038/s41597-025-04382-5. Published 2025-02-01.
2. Liu, Y., Xie, R., Xie, X., Zheng, H. "Improving Parameter-Efficient Medical Image Classification with Lesion-Aware Hierarchical Knowledge Distillation." *Journal of Imaging* 12(9), 437 (2026). doi:10.3390/jimaging12090437. Published 2026-09-11.
3. Ecer, N., Tel Kankılıç, A., Karakoyun, Ö., Aslancan, B., Kaldan, B. "Diagnostic performance and energy consumption of deep learning models for dermoscopic image classification." *Discover Artificial Intelligence* 6(1), Article 1530 (2026). doi:10.1007/s44163-026-02558-5. Published online 2026-10-17. CrossRef gives the given name "Ayşegül Tel" and the family name "Kankılıç".
4. Vu, T. V., Hai, N. C., Nguyen, N. P., Tu, N. H., Bao, V. N. Q., Anh, N. T. "Less Is More: A Leakage-Controlled Study of Dermoscopic Preprocessing for Joint Skin Lesion Classification and Segmentation with YOLO26." arXiv:2610.08570 [cs.LG], v1, 6 Oct 2026. The arXiv API lists the authors as Truong Viet Vu, Nguyen Chi Hai, Nguyen Phuc Nguyen, Ngo Hoang Tu, Vo Nguyen Quoc Bao and Nguyen Thai Anh. Its full text confirms "the pre-existing image-level split contains 765 lesions spanning more than one subset" and the split of "7,006, 1,504, and 1,503 images from 5,231, 1,117, and 1,120 lesions".

### What Abhishek et al. (2025) report about DermaMNIST lesion overlap
Verbatim quotes:
- "the 10,015 images are in fact derived from only 7,470 unique lesions, and 1,956 of these lesion IDs (~26.18%) contains 2 or more images ... Unfortunately, this was not accounted for when preparing train-valid-test splits for DermaMNIST."
- "our analysis found the following overlaps across partitions: train-test: 886 images (641 lesions), train-valid: 440 images (332 lesions); valid-test: 128 images (113 lesions); train-valid-test: 51 images (40 lesions) (Fig. 1(c)). Such data leakage naturally raises concerns on the reliability of the DermaMNIST benchmarks and related studies."
- Discussion: "with 1,006 of the 7,470 unique lesions (~13.47%) in the dataset being present in more than 1 partition (Fig. 1(c)). ... the lack of such a stratification implies that the corresponding benchmark classification results are not truly reflective of the models' generalization capability and, therefore, we strongly suspect that the models' performance could be inflated."

**Does it measure the effect on accuracy?** No, not as a controlled before/after estimate.
- The authors build DermaMNIST-C by moving leaked images into the training set, and benchmark it in Table 1 (3 repeated runs, AUC and accuracy).
- They then say the two sets of numbers should not be compared: "contrary to the assumption that fixing data leakage in DermaMNIST should decrease performance benchmarks, we emphasize that performance benchmarks for DermaMNIST and DermaMNIST-C should not be compared since these models have been trained and evaluated on dissimilar partitions."
- The abstract does say the authors "measure the effects of these problems on the benchmark results". The actual claim about the leakage effect, though, is a suspected inflation, not a measured one.
- The manuscript should cite this paper for the overlap counts. It should not cite it as a quantified accuracy drop.
