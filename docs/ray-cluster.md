# Running on a Ray cluster

The Ray engines (`ray`, `ray-union`, `ray-anchor`) and the Ray path of the
native HATS matcher join a cluster the same way. This page covers how they
find the cluster, authenticate, get software onto the workers, check those
workers, and pace their work. The engines themselves are described in the
[user guide](usage.md#6-choosing-an-execution-path) and in
[Gaia-anchored masters](ray-anchor.md).

## Which cluster

The driver joins the first of these that is set:

1. `RAY_ADDRESS`. Ray sets it for the driver of a Ray Job. `RAY_ADDRESS=local`
   asks for a private cluster on this machine.
2. `CANFAR_RAY_JOBS_ADDRESS`, the head's Jobs address
   (`http://<head ip>:8265`). The driver connects with Ray Client at
   `ray://<head ip>:10001`.
3. The active canfar-lab cluster. `~/.canfar/lab/ray/active` holds its name,
   and `~/.canfar/lab/ray/clusters/<name>/head.json` gives the head's IP.
   The driver connects with Ray Client at `ray://<head ip>:10001`. A cluster
   whose manager heartbeat is older than
   `RAY_MANAGER_HEARTBEAT_TIMEOUT_SECONDS` (120 s by default) is reported as
   stopped.
4. With none of them, a private cluster on this machine.

A cluster the driver cannot join (unreachable, another Ray or Python, a
refused token) is an error for every Ray engine, whatever `--fallback-policy`
says. An address given as `host:port` must accept a connection within 10 s.
A distributed run never becomes a local one without you asking for it.
`--fallback-policy warn` only lets `engine="ray"` run on one machine when a
private local cluster cannot start.

If the calling program already ran `ray.init`, xmatcher uses that session as
it is and skips the checks below.

## Token

CANFAR clusters require a Ray token, and Ray 2.61 sends one by default. Ray
reads it from `RAY_AUTH_TOKEN` if that is set. Otherwise xmatcher points Ray
at the token file `RAY_AUTH_TOKEN_PATH`, or `~/.ray/auth_token` by default.
A canfar-lab manager writes that file into the `/arc` home when the cluster
starts, so sessions of the cluster's owner already have it.

xmatcher sets `RAY_AUTH_TOKEN_PATH` only while it connects and then restores
the value the calling process had, so later Ray sessions of the same process
are not pointed at the file. A missing token stops the run before it connects,
and the message names the file it looked for. A refused token means the file is not the one the
cluster started with. Restart the cluster
(`canfar lab cluster stop -y && canfar lab cluster start`) if the token
changed. For a cluster without token authentication, set
`RAY_AUTH_MODE=disabled`.

## Ray and Python versions

xmatcher pins `ray[default]==2.61.0`, the version of the CANFAR cluster
images, which run Python 3.13. Ray Client refuses a driver with another Ray
or another Python minor version, and xmatcher reports that refusal with both
versions.

## Software on the workers

xmatcher ships its own code to the cluster. The driver's `xmatcher` package
goes to every node as a Ray `py_modules` package, so workers import the
driver's source, including uncommitted changes, whatever xmatcher their
environment has. No node needs a shared filesystem for this.

The libraries xmatcher needs (Polars, PyArrow, torchsky, hats and the rest)
come from the nodes' environment. Choose how they get there:

- **In the worker image.** Set nothing.
- **An interpreter at a path each node can run.** This can be an environment
  on a shared filesystem, a uv or Pixi environment, or a tarball unpacked on
  each node:

  ```bash
  export XMATCHER_RAY_RUNTIME_ENV='{"py_executable": "/arc/projects/myproject/envs/xmatcher/bin/python"}'
  ```

- **Installed by Ray on each node.** Ray builds a virtualenv per node and
  caches it. List every library at the driver's version, for example:

  ```bash
  export XMATCHER_RAY_RUNTIME_ENV=@/arc/projects/myproject/xmatcher-runtime-env.json
  ```

  with the file holding `{"uv": ["polars==2.1.0", "pyarrow==26.0.1", "torchsky==0.6.0", "hats==0.12.0"]}`
  and the other checked libraries listed below.

`XMATCHER_RAY_RUNTIME_ENV` holds a Ray `runtime_env` as JSON, or `@path` to a
JSON file. xmatcher adds its own package to `py_modules` and leaves the rest
to Ray. When workers run other library versions than the driver, the
refusal message prints a `uv` runtime_env with all of the driver's versions,
ready to use. PyTorch from PyPI is the CUDA build. For CPU-only pools, use
Ray's dictionary form, `{"uv": {"packages": [...], "uv_pip_install_options": [...]}}`,
with options that add `https://download.pytorch.org/whl/cpu` as an extra
index; the refusal message spells them out.

Under Ray Client, the CANFAR path, the head runs part of the driver. It
unpickles the run's objects in a process started with this runtime_env. The
head must therefore be able to import xmatcher's libraries too: from its
image, from a `py_executable` that exists on the head, or through a `uv` or
`pip` runtime_env, which Ray also builds on the head.

## Preflight checks

Before mirroring any input, `ray-union` and `ray-anchor` check that Ray is
installed (`ray-union` without it stops with an error naming the `ray` extra),
that the cluster looks alive and that its token exists. They then join the
cluster and run these checks before they plan, so a stopped cluster, a refused token, a missing Ray install or
a worker with other software is reported before the planner reads every
partition footer.

On a remote cluster, before the first task, the driver runs one probe on
every worker node (a head started without CPUs runs no tasks and is skipped).
If no worker is up, it runs one probe, which makes an autoscaling cluster
start a worker. The probe checks the following, and the run stops if any check
fails:

- **Software.** The worker runs the driver's Python minor version, the same
  xmatcher source, and the same versions of Ray, NumPy, Polars, PyArrow,
  Astropy, SciPy, PyTorch, torchsky, torchfits, hats and cdshealpix. A local
  build suffix such as `+cu126` is ignored. Every task repeats the check, so a
  worker that joins mid-run is checked too.
- **Inputs.** The worker can see the local input trees.
- **Output.** The worker can write into the output directory, the driver
  sees what the worker writes, and the worker sees what the driver writes.

The workers and the driver must share the inputs and the output directory.
On CANFAR that means `/arc` or another mount every node has, not a per-node
`/scratch` or `/tmp`. The check is a write-and-read probe, not a list of
allowed paths, so any filesystem that passes it works.

A private local cluster shares the driver's machine and interpreter, so it is
not checked.

## Pacing

These settings never change a result, so they are environment variables
rather than match options:

| Variable | Default | Effect |
|---|---|---|
| `XMATCHER_RAY_MAX_IN_FLIGHT` | `64` | The most tasks submitted and not yet finished at once. An autoscaling cluster never sees more demand than this. |
| `XMATCHER_RAY_STALL_SECONDS` | `900` | How long without a finished task before the driver logs why. |
| `XMATCHER_RAY_RUNTIME_ENV` | unset | The runtime_env for the nodes (see [above](#software-on-the-workers)). |

Each task asks for one CPU and limits PyTorch to one thread, so tasks
parallelise across CPUs without oversubscribing them. `ray-union` and
`ray-anchor` tasks run in a fresh worker process each (`max_calls=1`): the
process returns its memory when the task ends, and the peak resident memory
each task reports is its own. The driver logs each task's wall time and
peak memory (`-v`) and keeps them under `task_stats` in `resume.state`.

`ray-union` and `ray-anchor` tasks also reserve Ray memory: a 2 GiB worker
baseline plus the task's own estimate, computed while planning from its row
counts and column types (see [Gaia-anchored masters](ray-anchor.md#resume-and-scheduling)
and the `ray-union` section of the [user guide](usage.md#distributed-full-sky-union-ray-union)).
`--task-memory-scale` multiplies it (`0` reserves nothing); small jobs on a
laptop use far less than the baseline.
Small tasks therefore share a node, and a node never takes more large ones
than its memory holds. A reservation is never lowered to fit a node. When the
largest one exceeds the memory of every running worker and of every pool the
canfar-lab autoscaler can start, the run stops before any task is submitted
and names the task. When no worker size is known yet, the run starts and
the stall diagnosis below reports a task that cannot be placed.

When no task has finished for `XMATCHER_RAY_STALL_SECONDS`, the
driver logs one of three diagnoses. The tasks may be infeasible, because no
pool of the CANFAR cluster can hold the largest request. They may be waiting
for a worker that the autoscaler should add. When the canfar-lab
autoscaler keeps failing to start that worker (for example, Skaha cannot pull
the worker image), the message quotes its last launch error. Or, when the
cluster has room, they may simply be long. A stall cancels nothing, and a
diagnosis that fails (for example, a malformed `cluster.json`) is logged
rather than ending the run. When the driver itself fails (a task error,
Ctrl-C), it cancels the tasks it submitted and has not collected yet.

## Who wrote an output

`ray-union` and `ray-anchor` record the writing xmatcher (its version, source
digest and Ray version) in `resume.state`. `ray-anchor` also records it in
each partition's Parquet footer under `xmatcher_writer`. A resumed run
written by another xmatcher source logs a warning. The resume fingerprint, not
the writer, decides which partitions are recomputed.
