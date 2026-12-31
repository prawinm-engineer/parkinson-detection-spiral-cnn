"""Fetch the two pinned archives and check their contents before training."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = ("https://raw.githubusercontent.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing/"
        "ebbc67fae790eaf5bb85791f7b66818bfb0af618/dataset/")
DIGESTS = {
    "train_set.npz": "e2f9d6812d20082ea234e92366f5d50316249f417858f6682c9b1fa5fb144d96",
    "test_set.npz": "1363089455bcb1596d582db82d5e1c94d5f3a3f92510f06d16389df3e462ea10",
}


def main():
    Path("data").mkdir(exist_ok=True)
    for name, digest in DIGESTS.items():
        path = Path("data") / name
        if path.exists():
            payload = path.read_bytes()
        else:
            with urlopen(ROOT + name, timeout=45) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected file contents for {name}")
        if not path.exists():
            path.write_bytes(payload)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
