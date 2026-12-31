# Admissible actions and pair counts

Table XIII reports the workload of the planner alone over 10,800 decisions
at a six-second horizon. Its 60 episodes use the minimum-cost fallback.
[Table VI](README.md) uses the original v2.0.0 horizon sweep with a fixed fallback.

Use Python 3.12, NumPy 2.3.5 and a local copy of the repository
at [76ffeddd](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/76ffeddd7ea803ac5daaee763136c4690ed44d04).
From the diagnostics directory, choose a fresh output file and run

    python planner_counts.py --repo /path/to/76ffeddd --workers 4 --output new_counts.csv

The default reference is `runs/current.csv`. Use `--reference PATH` to change it.
The script verifies the two model files and configuration, then checks loss,
latency, queue overload, interruption count, PSNR-Y and feasibility against
each of the 60 reference episodes at H = 6 s (absolute tolerance 1e-10).
A mismatch stops the run before the output CSV is written.

Each episode contains 180 one-second decisions. B counts admissible actions
after physical screening, duplicate removal, decoder handling, any fallback
and budget screening, just before top-16 ranking. The script sets the cap
to 150 to expose B, reapplies the original top-16 ranking and picks the
highest-scoring retained action. The actor is disabled, so the recomputed
bias of the uncapped set is unused. A singleton includes any case with one
candidate, including fallback. A capped epoch has B greater than 16.

In the manuscript, the symbol B with subscript t denotes the pre-cap count.
The archived output is `runs/planner_counts.csv`. The CSV includes sums, means and maxima for B and the retained count.
The pair and comparison columns sum B squared and B times (B minus 1)
over epochs. The reduction relative to the dense implementation is one
minus total pairs divided by (150 squared times total decisions). This
ratio estimates the work a planner could avoid by skipping masked rows
and columns. The instrumented simulator still forms the dense score array.
These counts do not measure speedup, energy use or execution time on hardware.
