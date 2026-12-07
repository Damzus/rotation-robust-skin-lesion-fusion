"""Write code_audit.csv: how released code fills the corners of rotated test images (searches run 2026-12-06).

Each record was coded from the code at the pinned commit and the library defaults, not from the paper text,
and every record was re-checked against the cited lines. Codes:
  test_stage    pixel (rotation before normalisation) | normalised (after normalisation) | none | unclear
  test_corners  black | norm_mean (fill 0 on the normalised tensor = the normalisation mean) | replicate |
                cropped (no corners reach the model) | unclear
  train_rot     none | black | unclear   (rotation augmentation of the evaluated models, corner content)
  relation      matched (training rotation with the same corner content) | mismatch (training rotation with
                different corner content) | no_train_rotation (the evaluated models never saw rotation corners) |
                no_corners | unclear
Configuration coded: the one the paper reports (or the README recipe for it); notes record other settings.
"""
import csv
import os

GH = "https://github.com/"
F = ["id", "frame", "study", "venue_year", "cite_key", "data", "dermoscopy", "repo", "commit", "test_angles",
     "test_stage", "test_corners", "test_kernel", "train_rot", "relation", "evidence_test", "evidence_train", "notes"]


def link(repo, sha, path, lines=""):
    return f"{GH}{repo}/blob/{sha}/{path}" + (f"#{lines}" if lines else "")


R = []


def add(**k):
    R.append(k)


s = "746ec69ad4f806957a242749a1ffc7a1228dea9f"
add(id="sreconv", frame="published", study="SRE-Conv: Symmetric Rotation Equivariant Convolution for Biomedical Image Classification",
    venue_year="IEEE ISBI 2025", cite_key="du2025sreconv", data="MedMNIST v2 incl. DermaMNIST", dermoscopy="yes",
    repo="XYPB/SRE-Conv", commit=s, test_angles="0-360 step 10", test_stage="normalised", test_corners="norm_mean",
    test_kernel="nearest", train_rot="none", relation="no_train_rotation",
    evidence_test=link("XYPB/SRE-Conv", s, "src/SRE_Conv/transforms.py", "L179-L193") + " ; " + link("XYPB/SRE-Conv", s, "src/main.py", "L233-L253"),
    evidence_train=link("XYPB/SRE-Conv", s, "src/SRE_Conv/transforms.py", "L220-L229"),
    notes="Normalize((0.5,),(0.5,)) then FixRotate (F.rotate, fill 0) -> pixel 0.5 corners; README recipe has no --train-rotate; translation augmentation after Normalize exposes mean-valued border strips")

s = "db26a8a3c3e97acfe656d52a08b8ecc7c8346bfc"
add(id="gmrconv", frame="published", study="GMR-Conv: An Efficient Rotation and Reflection Equivariant Convolution Kernel Using Gaussian Mixture Rings",
    venue_year="arXiv 2025", cite_key="du2025gmrconv", data="NCT-CRC-HE-100K, PatchCamelyon (and non-medical)", dermoscopy="no",
    repo="XYPB/GMR-Conv", commit=s, test_angles="0-360 step 10", test_stage="normalised", test_corners="norm_mean",
    test_kernel="bilinear", train_rot="none", relation="no_train_rotation",
    evidence_test=link("XYPB/GMR-Conv", s, "src/GMR_Conv/transforms.py", "L459-L468") + " ; " + link("XYPB/GMR-Conv", s, "src/GMR_Conv/transforms.py", "L71-L85"),
    evidence_train="README recipes: --moco-aug --translation, no rotation",
    notes="ImageNet (NCT-CRC) or PCam dataset mean in the corners; same group as SRE-Conv and Equi-ViT")

s = "4ae7593a58111f3f832cc40b0fdf9fd79afadd78"
add(id="equivit", frame="published", study="Equi-ViT: Rotational Equivariant Vision Transformer for Robust Histopathology Analysis",
    venue_year="IEEE ISBI 2026 (arXiv 2026)", cite_key="chen2026equivit", data="NCT-CRC-HE-100K / CRC-VAL-HE-7K", dermoscopy="no",
    repo="fyc423/Equi-ViT", commit=s, test_angles="0-330 step 30 in code", test_stage="normalised", test_corners="norm_mean",
    test_kernel="bilinear", train_rot="none", relation="no_train_rotation",
    evidence_test=link("fyc423/Equi-ViT", s, "transforms.py", "L80-L89") + " ; " + link("fyc423/Equi-ViT", s, "main.py", "L166-L178"),
    evidence_train=link("fyc423/Equi-ViT", s, "transforms.py", "L74-L78"),
    notes="ImageNet Normalize then FixRotate, PadTransWrapper default padding 'constant' adds no pad; released main.py lacks args the transform reads")

s = "cdd6bbf454f4bb18351fb0f6bdfbf2e41d64241c"
add(id="tokenstn", frame="published", study="Geometrically Constrained and Token-Based Probabilistic Spatial Transformers",
    venue_year="arXiv 2025", cite_key="schmidt2025tokenstn", data="MedMNIST (and insect datasets)", dermoscopy="no",
    repo="johSchm/TokenSTN", commit=s, test_angles="17 angles in [-180, 180] (22.5 deg steps)", test_stage="normalised",
    test_corners="norm_mean", test_kernel="bilinear", train_rot="black", relation="mismatch",
    evidence_test=link("johSchm/TokenSTN", s, "src/eval.py", "L209-L212") + " ; " + link("johSchm/TokenSTN", s, "src/transform.py", "L219-L224"),
    evidence_train=link("johSchm/TokenSTN", s, "src/train.py", "L212-L222"),
    notes="training: denorm -> resample (zeros) -> norm = black corners; 'rotation' eval: orbit_sampling on the normalised batch with padding_mode zeros = ImageNet-mean corners; configured circular mask is disabled by default (CircularMask enabled=False)")

s = "d73b9035ae8e99032b6c12931beed10e4d0bc12e"
add(id="momentk", frame="published", study="Moment kernels: a simple and scalable approach for equivariance to rotations and reflections in deep convolutional networks",
    venue_year="arXiv 2025", cite_key="fang2025moment", data="DermaMNIST, BloodMNIST, PatchCamelyon", dermoscopy="yes",
    repo="SiqiFang/equivariance", commit=s, test_angles="0-350 step 10", test_stage="pixel", test_corners="replicate",
    test_kernel="bilinear", train_rot="black", relation="mismatch",
    evidence_test=link("SiqiFang/equivariance", s, "classification/benchmark_eval.py", "L52-L66") + " ; " + link("SiqiFang/equivariance", s, "classification/benchmark_eval.py", "L230-L243"),
    evidence_train=link("SiqiFang/equivariance", s, "classification/benchmark_train.py", "L137-L145"),
    notes="paper states replicate-pad resampling for the sweep; code default pad_mode 'zeros' gives black with --no_normalize and the normalisation mean (pixel 0.5) without it, although the code comment says black; training RandomRotation(180) on PIL = black, nearest")

s = "80284ea9b4b1fb830be6d7e5f4a0c34f7c034278"
add(id="duharpur", frame="published", study="Clinically Relevant Vulnerabilities of Deep Machine Learning Systems for Skin Cancer Diagnosis",
    venue_year="J Invest Dermatol 2021", cite_key="duharpur2021", data="ISIC 2018 (melanoma vs naevus)", dermoscopy="yes",
    repo="thelynchlab/adversarial", commit=s, test_angles="0-360 (rotation-translation attack)", test_stage="pixel",
    test_corners="black", test_kernel="nearest", train_rot="black", relation="matched",
    evidence_test=link("thelynchlab/adversarial", s, "difev_adversarial.py", "L148-L164"),
    evidence_train=link("thelynchlab/adversarial", s, "classify.py", "L312-L321"),
    notes="PIL rotate before ToTensor/Normalize in both; fixed 45/180 degree test in the paper is not in the repository")

s = "5c2802f81d9d9a22990e50fee8396c4ce8316510"
add(id="maron", frame="published", study="A benchmark for neural network robustness in skin cancer classification",
    venue_year="Eur J Cancer 2021", cite_key="maron2021benchmark", data="SAM / SAM-P (dermoscopic)", dermoscopy="yes",
    repo="DBO-DKFZ/SCP-Robustness-Benchmark", commit=s, test_angles="rotation sequences (precomputed images)", test_stage="pixel",
    test_corners="unclear", test_kernel="unclear", train_rot="unclear", relation="unclear",
    evidence_test="rotation generation code not released", evidence_train="no training code released",
    notes="precomputed PNGs, so rotation precedes any model normalisation; fill not determinable")

s = "7f77069d31d6aaa97227876ebbd4da2e399f18ce"
add(id="elphick", frame="published", study="Are the latent representations of foundation models for pathology invariant to rotation?",
    venue_year="arXiv 2024", cite_key="elphick2024", data="TCGA-KIRC patches", dermoscopy="no",
    repo="MatousE/rot-invariance-analysis", commit=s, test_angles="12 angles, 30 deg steps", test_stage="pixel",
    test_corners="cropped", test_kernel="bicubic", train_rot="none", relation="no_corners",
    evidence_test=link("MatousE/rot-invariance-analysis", s, "utils/augmentations.py", "L6-L20") + " ; " + link("MatousE/rot-invariance-analysis", s, "args/get_rot_embeddings.yaml"),
    evidence_train="frozen foundation models",
    notes="512 px patch rotated with expand=True and centre-cropped to 256 px, so no corners reach the model; embedding similarity, not accuracy")

s = "4e6ccabd1397fee3736d00d545828b3478e6e314"
add(id="pfmbrittle", frame="published", study="The Good, the Bad, and the Brittle: Benchmarking Robustness and Generalisation of Histopathology Foundation Models",
    venue_year="arXiv 2026", cite_key="yajnik2026brittle", data="NCT-CRC, PANDA, PanNuke, PCam", dermoscopy="no",
    repo="DhLYa/pfm-robustness-toolkit", commit=s, test_angles="0-360 sweep and worst-case search", test_stage="pixel",
    test_corners="black", test_kernel="nearest", train_rot="none", relation="no_train_rotation",
    evidence_test=link("DhLYa/pfm-robustness-toolkit", s, "pfm_robustness/reet/transforms.py", "L144-L156") + " ; " + link("DhLYa/pfm-robustness-toolkit", s, "pfm_robustness/evaluate.py", "L103-L109"),
    evidence_train="training transforms Resize+ToTensor, normalisation applied after any perturbation",
    notes="")

s = "b9d368b2a99121280a48790fbc358ddce9b79cde"
add(id="reet", frame="published", study="REET: robustness evaluation and enhancement toolbox for computational pathology",
    venue_year="Bioinformatics 2022", cite_key="foote2022reet", data="PanNuke", dermoscopy="no",
    repo="alexjfoote/reetoolbox", commit=s, test_angles="search over 0-360", test_stage="pixel",
    test_corners="black", test_kernel="nearest", train_rot="none", relation="no_train_rotation",
    evidence_test=link("alexjfoote/reetoolbox", s, "reetoolbox/transforms.py", "L138-L149") + " ; " + link("alexjfoote/reetoolbox", s, "reetoolbox/utils.py", "L10-L21"),
    evidence_train="standard models: none; optional adversarial training uses the same transform (black)",
    notes="0-255 float tensors, no input normalisation")

s = "fbda28f876f858ebab71a00a51670b4f00c90594"
add(id="bispectrum", frame="published", study="bispectrum: Selective G-Bispectra Made Practical",
    venue_year="NeurIPS 2026 (arXiv 2026)", cite_key="mathe2026bispectrum", data="PatchCamelyon", dermoscopy="no",
    repo="geometric-intelligence/bispectrum", commit=s, test_angles="C8 (multiples of 45)", test_stage="pixel",
    test_corners="black", test_kernel="bilinear", train_rot="black", relation="matched",
    evidence_test=link("geometric-intelligence/bispectrum", s, "experiments/pcam/data.py", "L187-L194") + " ; " + link("geometric-intelligence/bispectrum", s, "experiments/pcam/data.py", "L100-L114"),
    evidence_train=link("geometric-intelligence/bispectrum", s, "experiments/pcam/data.py", "L150-L172"),
    notes="augmented CNN baseline trained with the same C8 rotation; invariant models trained without rotation")

add(id="chuah", frame="published", study="Towards the Generation of Medical Imaging Classifiers Robust to Common Perturbations",
    venue_year="BioMedInformatics 2024", cite_key="chuah2024perturb", data="PneumoniaMNIST, BUSI", dermoscopy="no",
    repo="github.rpi.edu/Hahn-Research-Group/PerturbRobust", commit="6f9df29b78d8ad268fbf8ae72ad1f217b9ab4cf7",
    test_angles="random in [-105, 75)", test_stage="pixel", test_corners="black", test_kernel="bilinear",
    train_rot="none", relation="no_train_rotation",
    evidence_test="SinglePerturbations.ipynb cell 5 (trn_F.affine on PIL, default fill 0)",
    evidence_train="clean classifiers: none; perturbation-trained classifiers: construction cell not located",
    notes="hosted on a public GitHub Enterprise instance")

s = "6ce3b5c89706d8663df1a4243ee25ed680a3ac65"
add(id="movingframe", frame="published", study="Moving Frame Net: SE(3)-Equivariant Network for Volumes",
    venue_year="NeurReps 2022", cite_key="sangalli2022movingframe", data="MedMNIST3D", dermoscopy="no",
    repo="mateussangalli/MovingFrameNetwork", commit=s, test_angles="rotated 3D test set", test_stage="unclear",
    test_corners="unclear", test_kernel="unclear", train_rot="black", relation="unclear",
    evidence_test=link("mateussangalli/MovingFrameNetwork", s, "medmnist_test_all_rotated.py", "L3") + " (imported loader not defined in the repository)",
    evidence_train=link("mateussangalli/MovingFrameNetwork", s, "data_util.py", "L10-L15"),
    notes="scipy.ndimage.rotate defaults (constant 0) in training")

# ---- unpublished public skin-lesion repositories found by GitHub code search
s = "0ace6c5d4832405a9fc5738a7d8a4e80ab7d0377"
add(id="gh_roteqv", frame="github", study="rot-equivar (rotational equivariance of medical foundation models)", venue_year="unpublished",
    cite_key="", data="HAM10000, PathMNIST, PCam", dermoscopy="yes", repo="ulkaraslanovaa/rot-equivar", commit=s,
    test_angles="linspace(0,360,k)", test_stage="normalised", test_corners="norm_mean", test_kernel="nearest",
    train_rot="none", relation="no_train_rotation",
    evidence_test=link("ulkaraslanovaa/rot-equivar", s, "trainers/cls.py", "L258-L278") + " ; " + link("ulkaraslanovaa/rot-equivar", s, "datasets/utils.py", "L134-L137"),
    evidence_train=link("ulkaraslanovaa/rot-equivar", s, "datasets/utils.py", "L96-L120"),
    notes="coded for option 'bc', described in the help text as 'black corners' but applied to the normalised tensor; default 'mec' fills with the mean border colour; optional --augment rotates the PIL image (black)")

s = "6aeb66ebc0d00451bf92c4cd0b0efec576c20fe9"
add(id="gh_safeai", frame="github", study="safe-and-verfied-AI-project", venue_year="unpublished", cite_key="",
    data="HAM10000 28x28 RGB", dermoscopy="yes", repo="afm719/safe-and-verfied-AI-project", commit=s,
    test_angles="+-0.5 to +-45", test_stage="pixel", test_corners="black", test_kernel="bilinear", train_rot="none",
    relation="no_train_rotation", evidence_test=link("afm719/safe-and-verfied-AI-project", s, "test_rotation/find_rotation.py", "L99-L110"),
    evidence_train="no augmentation", notes="kornia rotate on [0,1] data, no normalisation")

s = "143753e297dd01affbcd8af731a754b827dcf243"
add(id="gh_aher", frame="github", study="skin-lesion-robustness", venue_year="unpublished", cite_key="",
    data="HF skin-lesions-classification-dataset", dermoscopy="yes", repo="jaideep-aher/skin-lesion-robustness", commit=s,
    test_angles="15", test_stage="pixel", test_corners="black", test_kernel="bilinear", train_rot="black", relation="matched",
    evidence_test=link("jaideep-aher/skin-lesion-robustness", s, "notebooks/skin_lesion_robustness.ipynb", "L161"),
    evidence_train=link("jaideep-aher/skin-lesion-robustness", s, "notebooks/skin_lesion_robustness.ipynb", "L216-L218"),
    notes="augmented model; baseline model trained without rotation")

s = "2d8b10c495a79746327cbdaf25b9c68dd5d3965f"
add(id="gh_ranjan", frame="github", study="vision-model-robustness-study", venue_year="unpublished", cite_key="",
    data="ISIC 2019", dermoscopy="yes", repo="Rishabh-Ranjan-jp/vision-model-robustness-study", commit=s,
    test_angles="0-90 (intensity x 90)", test_stage="pixel", test_corners="black", test_kernel="nearest", train_rot="black",
    relation="matched",
    evidence_test=link("Rishabh-Ranjan-jp/vision-model-robustness-study", s, "experiments/IsicAugmented.ipynb", "L3382-L3385") + " ; " + link("Rishabh-Ranjan-jp/vision-model-robustness-study", s, "experiments/IsicAugmented.ipynb", "L3419-L3422"),
    evidence_train=link("Rishabh-Ranjan-jp/vision-model-robustness-study", s, "experiments/IsicAugmented.ipynb", "L155"),
    notes="augmented model (RandAugment rotate, black); baseline model trained without rotation")

s = "9e723fdca10055812f66bf71d95a20f378e2526f"
add(id="gh_mcb", frame="github", study="Metamorphic-CircuitBreaker", venue_year="unpublished", cite_key="",
    data="ISIC 2019", dermoscopy="yes", repo="GouthamCS453/Metamorphic-CircuitBreaker", commit=s,
    test_angles="5, 10, 15", test_stage="pixel", test_corners="black", test_kernel="bilinear", train_rot="black",
    relation="matched",
    evidence_test=link("GouthamCS453/Metamorphic-CircuitBreaker", s, "mcb_portable/mcb/transforms.py", "L25-L55"),
    evidence_train=link("GouthamCS453/Metamorphic-CircuitBreaker", s, "src/utils.py", "L127-L143"),
    notes="kernel differs: nearest in training, bilinear at test")

SHORT = {"sreconv": "SRE-Conv (Du et al.)", "gmrconv": "GMR-Conv (Du et al.)", "equivit": "Equi-ViT (Chen et al.)",
         "tokenstn": "TokenSTN (Schmidt et al.)", "momentk": "Moment kernels (Fang et al.)",
         "duharpur": "Du-Harpur et al.", "maron": "Maron et al.", "elphick": "Elphick et al.",
         "pfmbrittle": "Yajnik et al.", "reet": "REET (Foote et al.)", "bispectrum": "bispectrum (Mathe et al.)",
         "chuah": "Chuah et al.", "movingframe": "Moving Frame Net (Sangalli et al.)"}
F.insert(2, "short")
for r in R:
    r["short"] = SHORT.get(r["id"], r["repo"].split("/")[-1])

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_audit.csv")
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=F)
    w.writeheader()
    w.writerows(R)
print(f"wrote {out}: {len(R)} records")
