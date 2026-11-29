from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_DIR = (
    PROJECT_ROOT
    / "03_features"
    / "all_tasks"
)


print("=" * 75)
print("AUDITORÍA DE FEATURES FALTANTES")
print("=" * 75)


for task_number in range(5, 15):

    path = (
        FEATURES_DIR
        / f"TSK{task_number}_features.csv"
    )

    df = pd.read_csv(path)

    missing = (
        df.isna()
        .sum()
    )

    missing = missing[
        missing > 0
    ]


    print(
        f"\nTSK{task_number}"
    )

    if len(missing) == 0:

        print(
            "  Sin valores faltantes."
        )

        continue


    print(
        "\nFeatures con NaN:"
    )

    print(
        missing.to_string()
    )


    print(
        "\nCasos:"
    )


    rows_with_missing = df[
        df.isna().any(axis=1)
    ]


    for _, row in rows_with_missing.iterrows():

        participant_id = (
            row["participant_id"]
        )

        group = row["group"]

        missing_features = [

            column

            for column
            in df.columns

            if pd.isna(
                row[column]
            )

        ]


        print(
            f"  {participant_id} "
            f"| group={int(group)} "
            f"| {missing_features}"
        )


print(
    "\n"
    + "=" * 75
)

print(
    "AUDITORÍA FINALIZADA"
)

print(
    "=" * 75
)