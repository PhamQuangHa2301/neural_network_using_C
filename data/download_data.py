from pathlib import Path
from tempfile import TemporaryDirectory

import kagglehub

DATASET = "hojjatk/mnist-dataset"
MNIST_FILES = {
    "train-images.idx3-ubyte": 16 + 60_000 * 28 * 28,
    "train-labels.idx1-ubyte": 8 + 60_000,
    "t10k-images.idx3-ubyte": 16 + 10_000 * 28 * 28,
    "t10k-labels.idx1-ubyte": 8 + 10_000,
}


def has_expected_size(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    if all(has_expected_size(data_dir / name, size) for name, size in MNIST_FILES.items()):
        print(f"MNIST files already exist in {data_dir}")
        return

    # KaggleHub downloads and extracts the dataset archive in the staging directory.
    with TemporaryDirectory(prefix=".mnist-", dir=data_dir) as temp_dir:
        extracted_dir = Path(kagglehub.dataset_download(DATASET, output_dir=temp_dir))
        for name, size in MNIST_FILES.items():
            if not has_expected_size(extracted_dir / name, size):
                raise RuntimeError(f"MNIST file is missing or has an unexpected size: {name}")

        for name in MNIST_FILES:
            (extracted_dir / name).replace(data_dir / name)

    print(f"MNIST files downloaded and extracted to {data_dir}")


if __name__ == "__main__":
    main()
