import h5py
import sys

def inspect(path, max_demos=20):
    with h5py.File(path, 'r') as f:
        print(f"\nInspecting: {path}\n")
        print("Top-level keys:", list(f.keys()))
        if 'data' in f:
            demos = list(f['data'].keys())
            print('Number of demos:', len(demos))
            to_show = demos[:max_demos]
            for d in to_show:
                grp = f[f"data/{d}"]
                num_samples = grp.attrs.get('num_samples', None)
                tag = grp.attrs.get('tag', None)
                print(f"\n- {d}: tag={tag}, num_samples={num_samples}")
                keys = list(grp.keys())
                print('  keys:', keys)
                for k in keys:
                    try:
                        ds = grp[k]
                        shape = ds.shape
                        dtype = ds.dtype
                        print(f"    {k}: shape={shape}, dtype={dtype}")
                    except Exception as e:
                        print(f"    {k}: (error reading) {e}")
            if len(demos) > max_demos:
                print(f"... and {len(demos)-max_demos} more demos")
        else:
            print("No 'data' group found. Listing full tree:")
            def visitor(name, obj):
                try:
                    print(name, getattr(obj, 'shape', ''))
                except Exception:
                    print(name)
            f.visititems(visitor)

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python scripts/inspect_hdf5.py path/to/dataset.hdf5')
        sys.exit(1)
    path = sys.argv[1]
    inspect(path)
