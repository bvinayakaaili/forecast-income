from pathlib import Path
import re

def save_versioned_csv(df, output_dir: Path, base_name: str):
    """
    Saves df as a new versioned CSV file without overwriting old ones.
    Example: features_v1.csv, features_v2.csv, ...
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find existing versions
    pattern = re.compile(rf"{base_name}_v(\d+)\.csv")
    versions = []

    for file in output_dir.glob(f"{base_name}_v*.csv"):
        match = pattern.match(file.name)
        if match:
            versions.append(int(match.group(1)))

    next_version = max(versions, default=0) + 1
    output_path = output_dir / f"{base_name}_v{next_version}.csv"

    df.to_csv(output_path, index=False)

    print(f"✅ Saved new version: {output_path}")
    return output_path
