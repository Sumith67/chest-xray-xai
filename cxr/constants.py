"""Project-wide constants."""

# The 14 thoracic pathologies annotated in NIH ChestX-ray14 (order is fixed and
# defines the output index of every model in this project).
LABELS: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]
NUM_CLASSES = len(LABELS)
NO_FINDING = "No Finding"

# Column names of the official Data_Entry_2017.csv metadata file.
COL_IMAGE = "Image Index"
COL_LABELS = "Finding Labels"
COL_PATIENT = "Patient ID"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISCLAIMER = (
    "Research/educational use only. This model is not a medical device and must "
    "not be used for clinical diagnosis."
)
