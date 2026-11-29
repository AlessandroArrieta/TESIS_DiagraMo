"""# Import libraries"""

import os
import shutil
import numpy as np
import builtins

from handwriting_sample import HandwritingSample
from handwriting_sample.writer import HandwritingSampleWriter

"""# Paths and variables"""

pth_data = "data_SVC"
pth_out = "data_JSON"

"""# Remove annoying text from the command line"""

# keep a reference to the real print
_orig_print = builtins.print

def _filtered_print(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    # suppress only these messages:
    if (
        "Old file-name format no additional meta data" in text
        or "Data has been loaded from an SVC file" in text
        or "Check if data contains first in-air movement" in text
        or "Data do not contain any in-air movement at the beginning" in text
        or "Check if data contains last in-air movement" in text
        or "Data do not contain any in-air movement at the end" in text
        or "Data stored in a JSON file" in text
        or "Data has been loaded from a JSON file" in text
    ):
        return
    # otherwise, behave like normal
    _orig_print(*args, **kwargs)

# override built-in print
builtins.print = _filtered_print

"""# Convert SVC to JSON"""

writer = HandwritingSampleWriter()

# Recreate the output root folder
if os.path.exists(pth_out):
    print(f"Removing existing output folder: {pth_out}")
    shutil.rmtree(pth_out)
os.makedirs(pth_out)
print(f"Created clean output folder: {pth_out}")

# Get all subject folders
subject_folders = [
    d for d in os.listdir(pth_data)
    if os.path.isdir(os.path.join(pth_data, d))
]

for idx, subject_folder in enumerate(subject_folders, start=1):
    print(f"[{idx}/{len(subject_folders)}] Processing subject: {subject_folder}")

    subject_input_path = os.path.join(pth_data, subject_folder)
    subject_output_path = os.path.join(pth_out, subject_folder)
    os.makedirs(subject_output_path, exist_ok=True)

    # Get .svc files
    svc_paths = [
        os.path.join(subject_input_path, f)
        for f in os.listdir(subject_input_path)
        if f.lower().endswith(".svc")
    ]

    if not svc_paths:
        print("  → No .svc files found, skipping.")
        continue

    for svc_path in svc_paths:
        fname = os.path.splitext(os.path.basename(svc_path))[0]
        print(f"  → Converting: {fname}")

        # Load from .svc
        sample_svc = HandwritingSample.from_svc(svc_path)

        # Store data to .json
        sample_svc.to_json(subject_output_path, file_name=fname)

        # Reload from .json
        json_path = os.path.join(subject_output_path, fname + ".json")
        sample_json = HandwritingSample.from_json(json_path)

        # Verification
        column_names = sample_svc.COLUMNS

        for name, svc_vector, json_vector in zip(column_names, sample_svc.data_list, sample_json.data_list):
            if not np.allclose(svc_vector, json_vector):
                # Report only when there’s a mismatch
                print(f"❌ Error: Vector '{name}' is not the same in {svc_path}")

        print(f"  → Converted and verified: {svc_path} → {json_path}")

print("All files processed.")

