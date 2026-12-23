"""Obtain the original MATLAB and EDF+ releases for the three MI datasets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import subprocess

ROOT = Path(__file__).resolve().parent
BNCI = "https://lampx.tugraz.at/~bci/database/"
PHYS = "https://physionet.org/files/eegmmidb/1.0.0/"
PHYS_DIR = "PhysionetMI"
MAT_DIRS = {"A": "BNCI2014_001", "B": "BNCI2014_004"}
SUBJECTS = tuple(range(1, 10))
RUNS = (4, 8, 12)


def sources():
    for i in SUBJECTS:
        for run in RUNS:
            name = f"S{i:03d}R{run:02d}.edf"
            yield f"{PHYS_DIR}/{name}", PHYS + f"S{i:03d}/" + name
    for i in SUBJECTS:
        for prefix, dataset in MAT_DIRS.items():
            for part in "TE":
                name = f"{prefix}{i:02d}{part}.mat"
                yield f"{dataset}/{name}", BNCI + dataset[-3:] + "-2014/" + name


def digest(file):
    with file.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
        return h.hexdigest()


def fetch(name, url, expected=None):
    file = ROOT / "raw" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.is_file():
        temp = file.with_suffix(file.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "20", "--max-time",
                        "300", "--retry", "3", "--retry-all-errors", "--output",
                        str(temp), url], check=True)
        if expected and digest(temp) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        temp.replace(file)
    value = digest(file)
    if expected and expected != value:
        raise ValueError(f"SHA-256 mismatch: {name}")
    print(name, file.stat().st_size, flush=True)
    return {"file": name, "source": url, "bytes": file.stat().st_size, "sha256": value}


def main():
    manifest = ROOT / "sources.json"
    old = json.loads(manifest.read_text()) if manifest.exists() else []
    expected = {item["file"]: item["sha256"] for item in old}
    phys_name = PHYS_DIR + "/SHA256SUMS.txt"
    checks = fetch(phys_name, PHYS + "SHA256SUMS.txt", expected.get(phys_name))
    for line in (ROOT / "raw" / phys_name).read_text().splitlines():
        if line.strip():
            checksum, path = line.split(maxsplit=1)
            expected[PHYS_DIR + "/" + Path(path).name] = checksum
    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(fetch, name, url, expected.get(name)) for name, url in sources()]
        items = [checks] + [job.result() for job in jobs]
    manifest.write_text(json.dumps(items, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
