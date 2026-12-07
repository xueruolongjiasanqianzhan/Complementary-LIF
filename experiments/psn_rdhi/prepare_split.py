"""Create a separate PSN split from existing integrated frames; never move data."""
import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', required=True, help='Directory containing class folders of NPZ frames')
    p.add_argument('--data-dir', required=True, help='Separate dataset root for this experiment')
    p.add_argument('-T', type=int, default=10)
    args = p.parse_args()
    source = Path(args.frames).resolve()
    target = Path(args.data_dir).resolve() / f'frames_number_{args.T}_split_by_number'
    if target == source:
        p.error('Use a separate data-dir; do not modify the original frame directory')
    classes = ('airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck')
    pairs = []
    for c in classes:
        for i in range(1000):
            name = f'cifar10_{c}_{i}.npz'
            src = source / c / name
            dst = target / ('test' if i < 100 else 'train') / c / name
            if not src.is_file():
                raise FileNotFoundError(src)
            if dst.exists() or dst.is_symlink():
                if not dst.is_symlink() or dst.resolve() != src:
                    raise FileExistsError(dst)
            pairs.append((src, dst))
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_symlink():
            dst.symlink_to(src)
    # Upstream checks this directory before using already integrated frames.
    (Path(args.data_dir) / 'events_np').mkdir(exist_ok=True)
    print('PSN split ready: 9000 train / 1000 test; source files unchanged')

if __name__ == '__main__':
    main()
