import json, sys
import numpy as np
ref, new = sys.argv[1], sys.argv[2]
for n in sys.argv[3:]:
    a = np.loadtxt(f"{ref}/{n}_qoi.txt"); b = np.loadtxt(f"{new}/{n}_qoi.txt")
    rel = np.abs(a - b) / np.maximum(np.abs(a).max(axis=0), 1e-300)
    print(n, "shape ok" if a.shape == b.shape else "SHAPE", "max rel per column:", " ".join(f"{x:.1e}" for x in rel.max(axis=0)))
    sa, sb = json.load(open(f"{ref}/{n}_stats.json")), json.load(open(f"{new}/{n}_stats.json"))
    print("   iterations", sa["stats"]["iterations_per_step"], sb["stats"]["iterations_per_step"],
          "linear", sa["stats"].get("num_linear_iterations"), sb["stats"].get("num_linear_iterations"))
    if sa.get("records"):
        ra, rb = np.array([[v for k, v in sorted(r.items()) if isinstance(v, float)] for r in sa["records"]]), np.array([[v for k, v in sorted(r.items()) if isinstance(v, float)] for r in sb["records"]])
        print("   records max rel", (np.abs(ra - rb) / np.maximum(np.abs(ra), 1e-300)).max())
