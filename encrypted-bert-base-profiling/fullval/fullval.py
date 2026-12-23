#!/usr/bin/env python3
"""Full validation of the encrypted BERT: the four GLUE validation splits, 30 batches, one client key set.

    ./run.sh fullval --hosts <hosts file> [--out <run dir>] [options]

The batches are those of `./run.sh full`: SST-2 val[0:256], [256:512], [512:768], [768:872];
QNLI 22 batches (starts 0, 256, ..., 5376); RTE 2; MRPC 2. A last partial batch repeats its real rows
to fill the 256 slots, and only the real rows are scored.

Stages (every stage is idempotent; a second invocation with the same --out resumes):
  preflight  every node of the hosts file: reachable, GPU model, toolkit, free disk and memory
  source     the source tree is copied once into <run>/source and hashed; every build and every step
             of this run uses that copy, so later edits of the working tree do not reach a running run.
             Each --patch is applied to the copy (or found already applied) and its hash recorded
  fixtures   on the client: the batch fixtures (server/data/generator/provision.py and
             dump_batch_fixture.py: the public checkpoints and the validation inputs only), each
             fingerprinted, and the plaintext references (fullval/plain64.py)
  build      the binary for every (node, CUDA arch) pair, from the source copy, compiled with the define
             -DOBELISK_FULLVAL_BUILD=<build hash>[_<patch hashes>] and stamped (.fv_stamp.json); the keys
             and run stages refuse to start unless every node's stamp, CMakeCache.txt and binary hash
             match this run
  keys       ONE client key set (--bert-keygen): the secret key stays in the client's key directory;
             the evaluation keys are copied to each worker's local disk and verified there. The
             key-set id is the SHA-256 over the evaluation-key files (never the secret key). A run
             never draws a second key set: a resumed run verifies the recorded id and stops if the
             key set is gone. The main secret's Hamming weight is measured on the client from its
             key file and the ephemeral ModRaise weight read from the key generation log; with
             --main-hw / --eph-hw the run refuses to start on a mismatch
  run        each worker slot (one GPU) takes the next batch: the client encrypts the input, the
             ciphertext goes to the worker's local disk, the worker runs the 12 server steps
             (evaluation keys only), and after each step its output is reduced to the two lowest
             RNS limbs (fullval/ctdrop.py), sent to the client, decrypted there and checked by the
             divergence guard of run.sh; the next server step does not wait for the client
  aggregate  per-task counts, MRPC F1, agreement with the float64 plaintext model, exact McNemar,
             and the comparison with an earlier run (--earlier) in <run>/summary.md (fullval/aggregate.py)

Checks before a batch starts on a slot: its GPU has had no compute process of any user and < 100 MiB
in use for 30 s, the node has at least 50 % of its memory available, and its scratch disk has room
(re-checked before every later layer). Ciphertexts live only on the nodes' local scratch directories.
Remote processes are stopped only by PID (worker.sh kill, after checking the PID's command line).

Restarts: a batch whose attempt failed for an infrastructure reason (a server step exits non-zero, a
node or transfer fails) is queued again, at most --max-attempts attempts, always under the same key
set; every attempt is logged. A diverged batch (run.sh's check: a non-finite value or |x| >= 100 in a
decrypted layer) stops and counts its inputs as rejected, unless --retry-diverged.
Create <run>/STOP to let running batches finish and start no new one.

Hosts file (kept outside the repository; see fullval/hosts.example):
  role  node  ssh  port  gpu  arch  scratch  [key=value ...]
Only the node labels appear in the run directory; host names, addresses, users and home directories
are replaced by labels in every log it keeps. Exception: manifest.json keeps the scratch path of a job
that was running when its attempt failed ("current_job"), which a resumed run needs to stop it; replace
those paths before sharing a run directory.

Flags: GD, SSE, SM2FIX default to 1 (the final configuration) and HEAD to 0; set them in the
environment as for run.sh. A run directory keeps the flags it was created with.
"""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
WORKER_SH = (HERE / "worker.sh").read_text()
UTC = datetime.timezone.utc

N_VAL = {"sst2": 872, "qnli": 5463, "rte": 277, "mrpc": 408}
B = 256
# Dispatch order: the four first batches, then the rest.
ORDER = (["sst2", "qnli", "rte", "mrpc", "rte_b256", "mrpc_b256", "sst2_b256", "sst2_b512", "sst2_b768"]
         + [f"qnli_b{s}" for s in range(256, 5463, 256)])
# Server-step wall time per layer (process start to exit) for the dispatch plan, by GPU model.
STEP_S = {"4090": 600, "L40S": 600, "3090": 1100, "PRO 6000": 560, "5090": 470, "H100": 450, "A100": 700}
BW = 113e6                 # bytes/s between the client and the workers, measured over the 1 GbE link
IN_BYTES = 15.2e9          # encrypted layer-0 input (n at 15 limbs + a at 4 limbs)
OUT_BYTES_K2 = 1.61e9      # one layer's output at 2 limbs
EVK_BYTES = 7.05e9         # evaluation keys (29 Galois + relin + 2 SSE)
WORKER_DISK_GB = 45        # input + two layer outputs + reduced copy, per slot
GPU_FREE_S = 30
DEFAULT_MAIN_HW, DEFAULT_EPH_HW = 4096, 64   # the final configuration (SSE=1): main secret, ephemeral ModRaise secret
# switches of the final configuration (GD=1 SSE=1 SM2FIX=1): run.sh turns them on; the driver sets and checks them
FINAL_SWITCHES = {"OBELISK_MODDOWN_EXACT": "1", "OBELISK_RESCALE_ROUND": "1",
                  "OBELISK_SM2_SIGMA_REAL": "1", "OBELISK_SM2_HEINV_PAIR": "1"}
STAMP_DEFINE = "OBELISK_FULLVAL_BUILD"   # build-time define of every fullval build (no source reads it)


def now():
    return datetime.datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def base(b):
    return b.split("_b")[0]


def start_of(b):
    return 0 if b == base(b) else int(b.split("_b")[1])


def n_real(b):
    return min(B, N_VAL[base(b)] - start_of(b))


class InfraError(Exception):
    pass


class FixtureError(InfraError):
    """A batch fixture that differs from the reference copy: queued again, never counted against the slot."""


class Diverged(Exception):
    def __init__(self, layer, why):
        super().__init__(f"layer {layer}: {why}")
        self.layer, self.why = layer, why


class Interrupted(Exception):
    pass


# ── nodes and remote execution ────────────────────────────────────────────────────────────────

class Node:
    def __init__(self, role, name, ssh, port, gpu, arch, scratch, opts, slot=0):
        self.role, self.name, self.ssh, self.port = role, name, ssh, port
        self.gpu, self.arch, self.scratch, self.opts = int(gpu), str(arch), scratch.rstrip("/"), opts
        self.local = ssh in ("local", "-")
        self.info = {}
        self.slot = slot                                   # > 0: one of several slots on one GPU (slots=N)
        self.shared = opts.get("share") == "1" or int(opts.get("slots", "1")) > 1

    @property
    def hostkey(self):
        return "local" if self.local else f"{self.ssh}:{self.port}"

    @property
    def label(self):
        return f"{self.name}/gpu{self.gpu}" + (f"s{self.slot}" if self.slot else "")

    @property
    def key(self):
        return (self.hostkey, self.gpu, self.slot)

    @property
    def need_mib(self):
        """Free GPU memory a server step needs on a shared GPU before it starts."""
        return int(self.opts.get("need_mib", "30000"))

    @property
    def python(self):
        return self.opts.get("python", "python3")

    def ssh_argv(self):
        ctl = os.path.expanduser("~/.ssh/fvctl")
        os.makedirs(ctl, mode=0o700, exist_ok=True)
        return ["ssh", "-p", str(self.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
                "-o", "ControlMaster=auto", "-o", f"ControlPath={ctl}/%C", "-o", "ControlPersist=300"]

    def sh(self, script, timeout=900, stdin=None, retries=4):
        argv = ["bash", "-c", script] if self.local else self.ssh_argv() + [self.ssh, "bash -c " + shlex.quote(script)]
        p = None
        for k in range(retries + 1):
            try:
                p = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                if k == retries:
                    raise InfraError(f"{self.label}: command timed out after {timeout} s")
                continue
            if self.local or p.returncode != 255:
                return p
            time.sleep(10 * (k + 1))
        raise InfraError(f"{self.label}: ssh failed: {p.stderr.strip()[-300:]}")

    def ok(self, script, timeout=900, what=None):
        p = self.sh(script, timeout=timeout)
        if p.returncode != 0:
            raise InfraError(f"{self.label}: {what or script[:120]} failed (rc {p.returncode}): "
                             f"{(p.stderr or p.stdout).strip()[-400:]}")
        return p.stdout

    def helper(self, *args, timeout=900):
        return self.sh("bash -s -- " + " ".join(shlex.quote(str(a)) for a in args), timeout=timeout, stdin=WORKER_SH)

    def kv(self, *args, timeout=900):
        p = self.helper(*args, timeout=timeout)
        return p.returncode, dict(l.split("=", 1) for l in p.stdout.splitlines() if "=" in l)

    def rsync_e(self):
        return " ".join(shlex.quote(a) for a in self.ssh_argv())

    # detached jobs (worker.sh launch / poll / kill)
    def launch(self, jobdir, name, cwd, envfile, argv):
        p = self.helper("launch", jobdir, name, cwd, envfile, *argv, timeout=120)
        pid = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        if p.returncode != 0 or not pid.isdigit():
            raise InfraError(f"{self.label}: launch {name} failed: {(p.stdout + p.stderr).strip()[-300:]}")
        return int(pid)

    def poll(self, jobdir, name):
        p = self.helper("poll", jobdir, name, timeout=120)
        return p.stdout.strip().split()

    def kill(self, jobdir, name, expect):
        p = self.helper("kill", jobdir, name, expect, timeout=120)
        return p.stdout.strip()


def copy(src_node, src, dst_node, dst, is_dir=False, delete=False):
    """Copy a file or a directory between nodes; same host: cp, else rsync over ssh (via the driver
    when both ends are remote)."""
    d_parent = os.path.dirname(dst.rstrip("/"))
    if src_node.hostkey == dst_node.hostkey:
        if is_dir:
            dst_node.ok(f"mkdir -p {shlex.quote(dst)} && cp -a {shlex.quote(src)}/. {shlex.quote(dst)}/",
                        timeout=3600, what="copy")
        else:
            dst_node.ok(f"mkdir -p {shlex.quote(d_parent)} && cp --reflink=auto -f {shlex.quote(src)} "
                        f"{shlex.quote(dst)}.part && mv -f {shlex.quote(dst)}.part {shlex.quote(dst)}",
                        timeout=3600, what="copy")
        return
    if not src_node.local and not dst_node.local:
        with tempfile.TemporaryDirectory(prefix="fv_relay_") as tmp:
            loc = Node("relay", "driver", "local", "-", 0, 0, tmp, {})
            mid = os.path.join(tmp, "x")
            copy(src_node, src, loc, mid, is_dir, delete)
            copy(loc, mid, dst_node, dst, is_dir, delete)
        return
    remote = dst_node if src_node.local else src_node
    if dst_node.local:
        os.makedirs(dst if is_dir else d_parent, exist_ok=True)
    else:
        dst_node.ok(f"mkdir -p {shlex.quote(dst if is_dir else d_parent)}", what="mkdir")
    s = (f"{src_node.ssh}:{src}" if not src_node.local else src) + ("/" if is_dir else "")
    t = (f"{dst_node.ssh}:{dst}" if not dst_node.local else dst) + ("/" if is_dir else "")
    argv = ["rsync", "-a", "-W", "--partial", "-e", remote.rsync_e()] + (["--delete"] if delete else []) + [s, t]
    for k in range(4):
        p = subprocess.run(argv, capture_output=True, text=True)
        if p.returncode == 0:
            return
        time.sleep(15 * (k + 1))
    raise InfraError(f"rsync {src_node.label} -> {dst_node.label} failed: {p.stderr.strip()[-300:]}")


def parse_hosts(path):
    client, workers, line_gpus = None, [], set()
    for ln, line in enumerate(open(path), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) < 7:
            raise SystemExit(f"{path}:{ln}: need role node ssh port gpu arch scratch [key=value ...]")
        opts = dict(x.split("=", 1) for x in f[7:])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", f[1]):
            raise SystemExit(f"{path}:{ln}: node label {f[1]!r} must be [A-Za-z0-9_.-]")
        sc = f[6].rstrip("/")
        if not sc.startswith("/") or len([x for x in sc.split("/") if x]) < 2:
            raise SystemExit(f"{path}:{ln}: scratch must be an absolute path two levels deep or more "
                             f"(the driver removes its own subdirectories there)")
        if f[0] == "client":
            if client:
                raise SystemExit(f"{path}:{ln}: one client only")
            client = Node(f[0], f[1], f[2], f[3], f[4], f[5], f[6], opts)
        elif f[0] == "worker":
            hg = ("local" if f[2] in ("local", "-") else f"{f[2]}:{f[3]}", int(f[4]))
            if hg in line_gpus:
                raise SystemExit(f"{path}:{ln}: {f[1]}/gpu{f[4]} listed twice (use slots=N for several "
                                 "slots on one GPU)")
            line_gpus.add(hg)
            k = int(opts.get("slots", "1"))
            for j in range(1, k + 1) if k > 1 else [0]:
                workers.append(Node(f[0], f[1], f[2], f[3], f[4], f[5], f[6], opts, slot=j))
        else:
            raise SystemExit(f"{path}:{ln}: role must be client or worker")
    if not client or not workers:
        raise SystemExit(f"{path}: needs one client line and at least one worker line")
    return client, workers


def step_estimate(node):
    if "layer_s" in node.opts:
        return float(node.opts["layer_s"])
    name = node.info.get("gpu_name", "")
    for k, v in STEP_S.items():
        if k in name:
            return float(v)
    return 600.0


def batch_time(node, layers=12, bw=BW):
    return 20 + IN_BYTES / bw + layers * step_estimate(node) + OUT_BYTES_K2 / bw + 40


def others_before(slot, f, free, slots, t, layers=12):
    """How many batches the other slots could finish clearly before time f (end-game rule)."""
    k = 0
    for s in slots:
        if s is slot:
            continue
        T = batch_time(s, layers)
        e = max(t, free.get(s, t))
        k += max(0, int((f - 0.1 * T - e) // T))
    return k


def plan(slots, batches, bw=BW, layers=12):
    """The schedule the driver follows: whichever slot frees first takes the next batch, unless the other
    slots could finish every remaining batch before it would (then it stops); the client encrypts and
    uploads one input at a time."""
    free = {s: 0.0 for s in slots}
    live = list(slots)
    link = 0.0
    out = []
    q = list(batches)
    while q:
        s = min(live, key=lambda x: (free[x], step_estimate(x)))
        t = free[s]
        if len(live) > 1 and len(q) <= others_before(s, t + batch_time(s, layers, bw), free, live, t, layers):
            live.remove(s)
            continue
        b = q.pop(0)
        t_up = max(t, link) + 20 + IN_BYTES / bw
        link = t_up
        t_end = t_up + layers * step_estimate(s) + OUT_BYTES_K2 / bw + 40
        out.append((b, s, t_up, t_end))
        free[s] = t_end
    return out, max(e for *_, e in out)


# ── the run ───────────────────────────────────────────────────────────────────────────────────

class Driver:
    def __init__(self, a, client, workers):
        self.a, self.client, self.workers = a, client, workers
        self.run_id = None
        self.out = pathlib.Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.mlock = threading.RLock()
        self.loglock = threading.Lock()
        self.client_gpu = threading.Lock()
        self.uploads = threading.Semaphore(a.uploads)
        self.downloads = threading.Semaphore(a.downloads)
        self.hostlocks = {}
        self.stop = threading.Event()
        self.scrub_pairs = []
        mp = self.out / "manifest.json"
        self.m = json.loads(mp.read_text()) if mp.exists() else {}
        flags = {k: int(os.environ.get(k, d)) for k, d in (("GD", 1), ("SSE", 1), ("SM2FIX", 1), ("HEAD", 0))}
        # the final configuration's weights are the defaults of an SSE run; 0 turns a check off
        dflt = (DEFAULT_MAIN_HW, DEFAULT_EPH_HW) if flags["SSE"] else (None, None)
        expect = {"main_hw": (a.main_hw if a.main_hw is not None else dflt[0]) or None,
                  "eph_hw": (a.eph_hw if a.eph_hw is not None else dflt[1]) or None}
        final = flags["GD"] == 1 and flags["SSE"] == 1 and flags["SM2FIX"] == 1
        set_env = dict(FINAL_SWITCHES) if final and not a.no_final_switches else {}
        set_env.update(dict(x.split("=", 1) for x in (a.set_env or [])))
        if self.m:
            self.run_id = self.m["run_id"]
            if self.m["config"]["flags"] != flags and not a.status:
                raise SystemExit(f"{self.out} was created with {self.m['config']['flags']}, not {flags}")
            exp = self.m["config"].get("expect", {})
            if (a.main_hw is not None or a.eph_hw is not None) and expect != exp and not a.status:
                raise SystemExit(f"{self.out} was created expecting {exp}; start a new --out for other weights")
            if (a.set_env or a.no_final_switches) and set_env != self.m["config"].get("set_env", {}) and not a.status:
                raise SystemExit(f"{self.out} was created with --set-env {self.m['config'].get('set_env')}; "
                                 "start a new --out for other switches")
        else:
            self.run_id = "fv_" + datetime.datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            self.m = {"run_id": self.run_id, "created_utc": now(),
                      "config": {"flags": flags, "client_limbs": a.limbs, "on_diverge": a.on_diverge,
                                 "expect": expect, "set_env": set_env,
                                 "max_attempts": a.max_attempts, "retry_diverged": a.retry_diverged,
                                 "head": "encrypted (HEAD=1) and client-side" if flags["HEAD"] else "client-side"},
                      "batches": {}}
        self.flags = self.m["config"]["flags"]
        self.layers = list(range(12)) if a.layers is None else a.layers
        self.batches = [b for b in ORDER if (a.batches is None or b in a.batches)]
        self.c_root = f"{client.scratch}/root"
        self.c_run = f"{client.scratch}/{self.run_id}"
        self.ks = f"{client.scratch}/keysets/{self.run_id}"
        self.ks_chain = f"{self.ks}/server/data/ks/he_chain"

    # bookkeeping
    def save(self):
        with self.mlock:
            tmp = self.out / "manifest.json.tmp"
            tmp.write_text(json.dumps(self.m, indent=1, sort_keys=False))
            os.replace(tmp, self.out / "manifest.json")

    def scrub(self, text):
        for a, b in self.scrub_pairs:
            text = text.replace(a, b)
        return text

    def log(self, who, msg):
        line = f"{now()} [{who}] {msg}"
        line = self.scrub(line)
        with self.loglock:
            print(line, flush=True)
            with open(self.out / "events.log", "a") as f:
                f.write(line + "\n")

    def write(self, rel, text):
        p = self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.scrub(text))

    def fetch_text(self, node, path, rel, gz=False):
        """Copy a remote text file (a log) into the run directory, scrubbed."""
        p = node.sh(f"cat {shlex.quote(path)}", timeout=600)
        txt = self.scrub(p.stdout if p.returncode == 0 else f"(could not read: rc {p.returncode})\n")
        dst = self.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if gz:
            import gzip
            with gzip.open(str(dst) + ".gz", "wt") as f:
                f.write(txt)
        else:
            dst.write_text(txt)
        return txt

    def hostlock(self, node):
        with self.mlock:
            return self.hostlocks.setdefault((node.hostkey, node.scratch), threading.Lock())

    # ── preflight ──
    def preflight(self):
        nodes = [self.client] + self.workers
        info, errors = {}, []
        for n in nodes:
            try:
                rc, kv = n.kv("info", n.gpu, timeout=120)
            except InfraError as e:
                self.log("preflight", f"{n.label} not reachable: {str(e)[-200:]}"); continue
            if rc != 0 or not kv.get("gpu_name"):
                self.log("preflight", f"{n.label}: no GPU {n.gpu}, or nvidia-smi failed"); continue
            n.info = kv
        # everything that names a host, an address, a user or a home is replaced by the node label
        pairs = []
        for n in nodes:
            if not n.info:
                continue
            for k in ("hostname_f", "hostname", "hostname_s"):
                v = n.info.get(k, "")
                if len(v) >= 3:
                    pairs.append((v, f"<{n.name}>"))
            if not n.local:
                pairs.append((n.ssh, f"<{n.name}>"))
                pairs.append((n.ssh.split("@")[-1], f"<{n.name}>"))
            pairs.append((n.scratch, "<scratch>"))
            if n.info.get("home"):
                pairs.append((n.info["home"], "~"))
            if n.info.get("user") and len(n.info["user"]) >= 3:
                pairs.append((n.info["user"], "<user>"))
        pairs += [(str(self.out), "<run>"), (str(REPO), "<repo>"), (os.path.expanduser("~"), "~")]
        self.scrub_pairs = sorted(set(pairs), key=lambda x: -len(x[0]))
        for n in nodes:
            if not n.info:
                continue
            g = {k: n.info.get(k) for k in ("gpu_name", "driver", "gpu_mem_mib", "power_limit_w", "cpus")}
            g["mem_total_gib"] = round(int(n.info.get("mem_total_kib", 0)) / 2**20, 1)
            g["arch"] = n.arch
            rc, d = n.kv("diskfree", n.scratch, timeout=120)
            g["scratch_free_gib"] = float(d.get("free_gib", 0))
            rc, s = n.kv("gpustate", n.gpu, timeout=120)
            g["busy_now"] = bool(s.get("pids", "").strip()) or int(s.get("used_mib", "0") or 0) >= 100
            info[n.label] = {"role": n.role, **g}
        on_client = [w for w in self.workers if w.hostkey == self.client.hostkey and w.gpu == self.client.gpu]
        if on_client and not on_client[0].shared:
            self.log("driver", f"note: the client GPU is also worker {on_client[0].label}; that slot runs its "
                               "steps one at a time (no overlap of server and client steps)")
        elif on_client:
            self.log("driver", f"note: the client GPU is shared with worker slot(s) "
                               f"{' '.join(w.label for w in on_client)}; each step waits for "
                               f"{on_client[0].need_mib} MiB free")
        need_w = {}
        for w in self.workers:
            need_w.setdefault((w.hostkey, w.scratch), []).append(w)
        drop = set()
        for (hk, sc), ws in need_w.items():
            if not ws[0].info:
                drop.update(x.label for x in ws); continue
            free = info.get(ws[0].label, {}).get("scratch_free_gib", 0)
            need = WORKER_DISK_GB * len(ws) + 2 * EVK_BYTES / 1e9 + 5
            if free < need:
                self.log("preflight", f"{ws[0].name}: {free:.0f} GiB free on its scratch, needs {need:.0f} GiB "
                                      f"for {len(ws)} slot(s): its slots are left out")
                drop.update(x.label for x in ws)
        for x in self.workers:
            if not x.info and x.label not in drop:
                drop.add(x.label)
        if drop:
            self.log("preflight", f"slots left out: {' '.join(sorted(drop))}")
            self.workers = [x for x in self.workers if x.label not in drop]
        if not self.client.info:
            errors.append("the client is not reachable or has no such GPU")
        if not self.workers:
            errors.append("no usable worker slot")
        q = self.client.sh("quota -s 2>/dev/null | awk 'NR>2 && $2 ~ /G$/ {print $2, $3; exit}'")
        if q.returncode == 0 and q.stdout.strip():
            used, soft = (float(x.rstrip("G")) for x in q.stdout.split()[:2])
            info["client_quota_gib"] = {"used": used, "soft": soft}
            if soft - used < 200:
                self.log("preflight", f"warning: the client's disk quota has {soft - used:.0f} GiB left before "
                                      "its soft limit; 30 batch fixtures take about 150 GiB")
        if not self.client.local:
            self.log("driver", f"note: the client is the remote node {self.client.name}; its secret key "
                               "is drawn and kept there (use for a smoke test only)")
        self.write("preflight.json", json.dumps(info, indent=1))
        for e in errors:
            self.log("preflight", "ERROR " + e)
        self.m["nodes"] = info
        self.m["client"] = self.client.label
        self.save()
        return errors

    def probe(self, n):
        """preflight for one node added to the hosts file during the run; True if it can be used."""
        try:
            rc, kv = n.kv("info", n.gpu, timeout=120)
        except InfraError as e:
            self.log("hosts", f"{n.label} not reachable: {str(e)[-200:]}"); return False
        if rc != 0 or not kv.get("gpu_name"):
            self.log("hosts", f"{n.label}: no GPU {n.gpu}, or nvidia-smi failed"); return False
        n.info = kv
        pairs = [(kv.get(k, ""), f"<{n.name}>") for k in ("hostname_f", "hostname", "hostname_s")
                 if len(kv.get(k, "")) >= 3]
        if not n.local:
            pairs += [(n.ssh, f"<{n.name}>"), (n.ssh.split("@")[-1], f"<{n.name}>")]
        pairs += [(n.scratch, "<scratch>")] + ([(kv["home"], "~")] if kv.get("home") else []) \
            + ([(kv["user"], "<user>")] if len(kv.get("user", "")) >= 3 else [])
        self.scrub_pairs = sorted(set(self.scrub_pairs + pairs), key=lambda x: -len(x[0]))
        free = float(n.kv("diskfree", n.scratch, timeout=120)[1].get("free_gib", 0))
        if free < WORKER_DISK_GB + 2 * EVK_BYTES / 1e9:
            self.log("hosts", f"{n.label}: {free:.0f} GiB free on its scratch, not used"); return False
        with self.mlock:
            self.m.setdefault("nodes", {})[n.label] = {
                "role": n.role, "arch": n.arch, "shared_gpu": n.shared, "scratch_free_gib": free,
                "mem_total_gib": round(int(kv.get("mem_total_kib", 0)) / 2**20, 1),
                **{k: kv.get(k) for k in ("gpu_name", "driver", "gpu_mem_mib", "power_limit_w", "cpus")}}
        return True

    def add_slot(self, w):
        """A worker line added to the hosts file during the run: probe, build, keys, then a slot."""
        try:
            if not self.probe(w):
                return
            self.builds(nodes=[w])
            self.verify_builds(nodes=[w])
            self.distribute_keys([w])
        except (SystemExit, Exception) as e:
            self.log("hosts", f"{w.label} not added: {str(e)[-300:]}")
            return
        with self.qlock:
            self.workers.append(w)
            self.live.append(w)
        self.log("hosts", f"{w.label} ({w.info.get('gpu_name')}) joins the run")
        self.slot_loop(w, 0)

    def reload_hosts(self, threads):
        """Hosts-file changes during a run: a new worker line becomes a slot once it is built and holds
        the keys; a line removed or commented out stops taking batches after its current one."""
        try:
            client, workers = parse_hosts(self.a.hosts)
        except SystemExit as e:
            self.log("hosts", f"hosts file not re-read: {e}"); return
        if client.key != self.client.key:
            self.log("hosts", "the client line changed; ignored (a run keeps its client)")
        now_keys = {w.key for w in workers}
        for w in list(self.workers):
            if w.key not in now_keys and w.key not in self.retired:
                self.retired.add(w.key)
                self.log("hosts", f"{w.label} left the hosts file: it finishes its current batch and stops")
        for w in workers:
            running = w.key in threads and threads[w.key].is_alive()
            if w.key in self.retired:                     # removed earlier, listed again
                self.retired.discard(w.key)
                if running:
                    self.log("hosts", f"{w.label} is back in the hosts file"); continue
                self.workers = [x for x in self.workers if x.key != w.key]
            elif running or any(x.key == w.key for x in self.workers):
                continue                                  # already a slot of this run
            self.log("hosts", f"new line {w.label}: probing, building and copying keys")
            t = threading.Thread(target=self.add_slot, args=(w,), daemon=True)
            t.start(); threads[w.key] = t

    # ── source copy ──
    def source(self):
        src = self.out / "source"
        if "source" in self.m and (src / "run.sh").exists():
            h = tree_hash(src)
            if h != self.m["source"]["hash"]:
                raise SystemExit(f"{src} changed since this run started ({h[:12]} != {self.m['source']['hash'][:12]})")
            self.src_id = h[:12]
            self.build_id = self.m["source"]["build_hash"][:12]
            given = {sha_file(p): p for p in (self.a.patch or [])}
            for pr in self.m["source"].get("patches", []):
                if given and pr["sha256"] not in given:
                    raise SystemExit(f"this run was started with patch {pr['name']} ({pr['sha256'][:12]}), "
                                     "which --patch does not give now")
            if given and set(given) - {pr["sha256"] for pr in self.m["source"].get("patches", [])}:
                raise SystemExit("--patch names a patch this run was not started with: start a new --out")
            return
        files = source_files(REPO)
        if src.exists():
            shutil.rmtree(src)
        for f in files:
            d = src / f
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / f, d)
        os.chmod(src / "run.sh", 0o755)
        patches = self.apply_patches(src)
        h = tree_hash(src)
        self.src_id = h[:12]
        bh = build_hash(src)
        self.build_id = bh[:12]
        g = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True).stdout.strip()
        diff = subprocess.run(["git", "-C", str(REPO), "diff"], capture_output=True).stdout
        self.m["source"] = {"hash": h, "build_hash": bh, "patches": patches, "files": len(files),
                            "git_head": g("rev-parse", "HEAD"),
                            "git_dirty_entries": len([l for l in g("status", "--porcelain").splitlines() if l]),
                            "git_diff_sha256": hashlib.sha256(diff).hexdigest(), "copied_utc": now()}
        self.save()
        self.log("driver", f"source copied to <run>/source: {len(files)} files, tree hash {h[:16]}, build hash "
                           f"{bh[:16]}" + "".join(f"; patch {x['name']} {x['sha256'][:12]} {x['how']}" for x in patches))

    def apply_patches(self, src):
        """Each --patch is applied to the source copy (the working tree is not touched), or recorded as
        already present when it applies in reverse; anything else stops the run before it starts."""
        out = []
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(src.parent))
        for p in self.a.patch or []:
            p = pathlib.Path(p).resolve()
            run = lambda *a: subprocess.run(["git", "apply", *a, str(p)], cwd=src, env=env,
                                            capture_output=True, text=True)
            if run("--reverse", "--check").returncode == 0:
                how = "already in the working tree"
            elif run("--check").returncode == 0:
                r = run()
                if r.returncode != 0:
                    raise SystemExit(f"patch {p.name}: {r.stderr.strip()}")
                how = "applied to the source copy"
            else:
                code, comments = patch_lines_present(p, src)
                if code[0] != code[1]:
                    raise SystemExit(f"patch {p.name} neither applies to the working tree nor is already in it "
                                     f"({code[1] - code[0]} of {code[1]} added code lines missing): "
                                     f"{run('--check').stderr.strip()[-300:]}")
                how = (f"already in the working tree (every added code line found; {comments[1] - comments[0]} "
                       f"of {comments[1]} added comment lines differ)")
            files = [l.split("\t")[-1] for l in run("--numstat").stdout.splitlines() if l.strip()]
            if not files:
                files = [l.split("\t")[-1] for l in run("--numstat", "--reverse").stdout.splitlines() if l.strip()]
            out.append({"name": p.name, "sha256": sha_file(p), "how": how, "files": files,
                        "files_sha256": {f: sha_file(src / f) for f in files if (src / f).exists()}})
            shutil.copy2(p, self.out / f"patch_{p.name}")
        return out

    def push_source(self, node, kind="src"):
        """The source copy of this run on a node: fv_src_<tree hash> (scripts, tables), or
        fv_bsrc_<build hash> (what a build compiles; a build directory stays bound to it)."""
        ident = self.src_id if kind == "src" else self.build_id
        dst = f"{node.scratch}/fv_{kind}_{ident}"
        with self.hostlock(node):
            p = node.sh(f"cat {dst}/.fv_src 2>/dev/null")
            if p.stdout.strip() == ident:
                return dst
            loc = Node("relay", "driver", "local", "-", 0, 0, str(self.out), {})
            copy(loc, str(self.out / "source"), node, dst, is_dir=True, delete=True)
            node.ok(f"echo {ident} > {dst}/.fv_src")
        return dst

    # ── environment of one batch (run.sh print-env, in the source copy) ──
    def batch_env(self, b):
        env = dict(os.environ, **{k: str(v) for k, v in self.flags.items()})
        p = subprocess.run(["bash", "run.sh", "print-env", b], cwd=self.out / "source", env=env,
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"run.sh print-env {b}: {p.stdout}{p.stderr}")
        kv = dict(l.split("=", 1) for l in p.stdout.splitlines() if "=" in l)
        meta = {k: kv.pop(k) for k in ("KEYKIND", "CONFIG")}
        # switches the final configuration needs (--set-env): the driver sets them for every client and
        # server step; run.sh may set them too, but never to another value
        for k, v in self.m["config"].get("set_env", {}).items():
            if k in kv and kv[k] != v:
                raise SystemExit(f"refusing to start: run.sh print-env {b} sets {k}={kv[k]}, --set-env asks {k}={v}")
            meta.setdefault("set_env_from_runsh", {})[k] = k in kv
            kv[k] = v
        return kv, meta

    @staticmethod
    def env_file(kv, gpu):
        lines = [f"export {k}={shlex.quote(v)}" for k, v in sorted(kv.items())]
        lines.append(f"export CUDA_VISIBLE_DEVICES={gpu}")
        return "\n".join(lines) + "\n"

    def put(self, node, path, text):
        p = node.sh(f"mkdir -p {shlex.quote(os.path.dirname(path))} && cat > {shlex.quote(path)}",
                    stdin=text, timeout=120)
        if p.returncode != 0:
            raise InfraError(f"{node.label}: cannot write {path}")

    def job(self, node, jobdir, name, cwd, envfile, argv, poll=10, timeout=None, on_poll=None):
        """Run argv detached on node and wait; returns (rc, seconds)."""
        t0 = time.time()
        node.launch(jobdir, name, cwd, envfile, argv)
        lost = 0
        while True:
            time.sleep(poll)
            st = node.poll(jobdir, name)
            if st and st[0] == "done":
                return int(st[1]), time.time() - t0
            if st and st[0] == "lost":
                lost += 1
                if lost >= 2:
                    raise InfraError(f"{node.label}: job {name} vanished (no exit code)")
            else:
                lost = 0
            if on_poll:
                on_poll()
            if timeout and time.time() - t0 > timeout:
                node.kill(jobdir, name, argv[0])
                raise InfraError(f"{node.label}: job {name} exceeded {timeout} s, killed by PID")

    # ── fixtures (client) ──
    def client_py_env(self):
        th = self.client.opts.get("threads", "16")
        return (f"export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS={th} MKL_NUM_THREADS={th} "
                f"HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false\n")

    def sync_client_root(self, c_src):
        # The client's data root is a copy of the source tree (the generators read headers from it) that
        # also holds the fixtures; copying the source over it leaves the fixtures in place.
        r = self.c_root
        self.client.ok(f"mkdir -p {r}/fv_ref && rm -rf {r}/server/data/generator && cp -a {c_src}/. {r}/ "
                       f"&& rm -f {r}/.fv_src", what="client root")
        # the generator's identity, for the fixture records
        gen = sorted((p.name, sha_file(p)) for p in (self.out / "source/server/data/generator").glob("*.py"))
        return hashlib.sha256(json.dumps(gen).encode()).hexdigest()[:16]

    def fixture_complete(self, b, need_refs=True):
        names = [f"cascade_ref/layer{i}_ref_{na}.npy" for i in range(12) for na in "na"] if need_refs else []
        names += ["cascade_ref/embedding.npy", "cascade_ref/mask.npy", "folded_12L/pooler_W_folded.npy"]
        if b != base(b):
            names += ["cascade_ref/n_real.npy", "cascade_ref/labels_tail.npy"]
        d = f"{self.c_root}/server/data/{b}"
        p = self.client.sh(" && ".join(f"test -s {d}/{x}" for x in names))
        return p.returncode == 0

    def prepare_client(self):
        """Source copy on the client, its data root, the fixture job environment (idempotent)."""
        if getattr(self, "gen", None):
            return
        c = self.client
        self.c_src = self.push_source(c)
        self.gen = self.sync_client_root(self.c_src)
        self.fix_envf = f"{self.c_run}/jobs/fixtures.env"
        self.fix_jd = f"{self.c_run}/jobs/fixtures"
        self.put(c, self.fix_envf, self.client_py_env())
        self.fixlock = threading.Lock()

    def make_fixture(self, b):
        """Make one batch fixture on the client CPU (provision.py for a task's first batch, which also
        folds the weights; dump_batch_fixture.py for the others)."""
        c, py, t = self.client, self.client.python, base(b)
        if b != t and not self.fixture_complete(t, need_refs=False):
            self.make_fixture(t)
        if b == t:
            argv = [py, "server/data/generator/provision.py", "--task", t]
        else:
            c.ok(f"rm -rf {self.c_root}/server/data/{b}/cascade_ref")
            argv = [py, "server/data/generator/dump_batch_fixture.py", "--task", t, "--start", str(start_of(b))]
        if b == t:
            c.ok(f"rm -rf {self.c_root}/server/data/{t}/cascade_ref")
        self.log("fixtures", f"making {b}")
        rc, s = self.job(c, self.fix_jd, f"make_{b}", self.c_root, self.fix_envf, argv, poll=10)
        self.fetch_text(c, f"{self.fix_jd}/make_{b}.log", f"fixtures/make_{b}.log")
        if rc != 0 or not self.fixture_complete(b):
            raise InfraError(f"fixture {b} failed (rc {rc}), see <run>/fixtures/make_{b}.log")
        self.log("fixtures", f"made {b} in {s:.0f} s")

    def fingerprint(self, b):
        """Hashes of a batch fixture, recorded once; later calls check the embedding against the record."""
        c = self.client
        fp = f"{self.c_root}/server/data/{b}/.fv_fixture.json"
        p = c.sh(f"cat {fp} 2>/dev/null")
        rec = json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else None
        if rec:
            q = c.sh(f"sha256sum {self.c_root}/server/data/{b}/cascade_ref/embedding.npy")
            if q.stdout.split()[:1] != [rec["embedding"]["sha256"]]:
                # made again (after a restart): accept it only if it equals the recorded one to float rounding
                out = c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py fingerprint {b}", what="fingerprint")
                new = json.loads(out.strip().splitlines()[-1])
                for k in ("embedding", "layer11_ref_n"):
                    o, r = rec[k], new[k]
                    d = max(abs(r["sum_abs"] - o["sum_abs"]) / o["sum_abs"], abs(r["sum_sq"] - o["sum_sq"]) / o["sum_sq"],
                            abs(r["sum"] - o["sum"]) / o["sum_abs"])
                    if d > 1e-6:
                        raise InfraError(f"fixture {b}: remade {k} differs from its fingerprint ({d:.2e})")
                if new["mask"]["sha256"] != rec["mask"]["sha256"]:
                    raise InfraError(f"fixture {b}: remade mask differs from its fingerprint")
                self.log("fixtures", f"{b} made again; equal to its fingerprint to float rounding")
            if rec.get("generator") != self.gen:
                self.log("fixtures", f"note: {b} was made by generator {rec.get('generator')}, the source "
                                     f"copy has {self.gen}")
        else:
            out = c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py fingerprint {b}", what="fingerprint")
            rec = json.loads(out.strip().splitlines()[-1])
            rec["generator"] = self.gen
            self.put(c, fp, json.dumps(rec))
        with self.mlock:
            self.m.setdefault("fixtures", {})[b] = rec
        if self.a.fixture_ref:
            self.compare_fixtures({b: rec}, quiet=True)
        return rec

    def ensure_fixture(self, b):
        with self.fixlock:
            if not self.fixture_complete(b):
                self.make_fixture(b)
            self.fingerprint(b)
        self.save()

    def fixtures(self, dry=False):
        """--fixtures all: make every batch fixture now (about 45 s of client CPU and 4.7 GB each);
        jit (default): make each task's first batch now (it also folds the weights the workers need)
        and every other batch right before it runs."""
        c = self.client
        self.prepare_client()
        bs = self.m.get("batches", {})
        open_ = [b for b in self.batches if bs.get(b, {}).get("status") not in ("done", "diverged")]
        missing = [b for b in open_ if not self.fixture_complete(b)]
        self.log("fixtures", f"{len(open_) - len(missing)} of {len(open_)} open batch fixtures present"
                             + (f"; to make ({self.a.fixtures}): {' '.join(missing)}" if missing else ""))
        if dry:
            return missing
        now_ = missing if self.a.fixtures == "all" else [b for b in missing if b == base(b)]
        for t in sorted({base(b) for b in self.batches}, key=ORDER.index):
            if not self.fixture_complete(t, need_refs=False) and t not in now_:
                now_.append(t)
        for b in now_:
            if not self.fixture_complete(b, need_refs=b not in bs or bs[b].get("status") not in ("done", "diverged")):
                self.make_fixture(b)
        for b in self.batches:
            if self.fixture_complete(b, need_refs=False):
                self.fingerprint(b)
        self.save()
        # plaintext references and the small files aggregate.py needs
        tasks = sorted({base(b) for b in self.batches})
        py = c.python
        rc, s = self.job(c, self.fix_jd, "plain64", self.c_root, self.fix_envf,
                         [py, "fullval/plain64.py", "--tasks", *tasks, "--out", "fv_ref",
                          "--threads", c.opts.get("threads", "16")], poll=10)
        self.fetch_text(c, f"{self.fix_jd}/plain64.log", "fixtures/plain64.log")
        if rc != 0:
            raise SystemExit("plain64.py failed, see <run>/fixtures/plain64.log")
        loc = Node("relay", "driver", "local", "-", 0, 0, str(self.out), {})
        for t in tasks:
            for f in (f"labels_{t}.npy", f"plain64_{t}.npz"):
                copy(c, f"{self.c_root}/fv_ref/{f}", loc, str(self.out / "ref" / f))
            for f in ("pooler_W_folded", "pooler_b_folded", "classifier_W", "classifier_b"):
                copy(c, f"{self.c_root}/server/data/{t}/folded_12L/{f}.npy", loc, str(self.out / f"ref/head_{t}/{f}.npy"))
        copy(c, f"{self.c_root}/server/data/guard_bounds.json", loc, str(self.out / "ref/guard_bounds.json"))
        self.write_fixture_table()
        self.log("fixtures", "fixtures ready" + ("" if self.a.fixtures == "all" else
                                                 " (the other batches are made right before they run)")
                 + "; plaintext references in <run>/ref")
        return []

    def write_fixture_table(self):
        recs = self.m.get("fixtures", {})
        with open(self.out / "fixtures.tsv", "w") as f:
            f.write("batch\tstart\tn_real\tembedding_sha256\tmask_sha256\tlayer11_ref_n_sha256\tref_layers\tgenerator\n")
            for b in ORDER:
                if b in recs:
                    r = recs[b]
                    f.write(f"{b}\t{start_of(b)}\t{n_real(b)}\t{r['embedding']['sha256']}\t{r['mask']['sha256']}\t"
                            f"{r.get('layer11_ref_n', {}).get('sha256', '')}\t{len(r.get('ref_layers', []))}\t"
                            f"{r.get('generator', '')}\n")
        if self.a.fixture_ref and recs:
            self.compare_fixtures(recs)

    def compare_fixtures(self, recs, quiet=False):
        """Against fingerprints of another copy. The inputs (embedding, mask, labels, n_real) must be
        identical or have the same sums (|sum| relative to sum|x|, sum|x| and sum x^2) to 1e-6, which is
        float32 rounding of the embedding layer. The plaintext reference (layer11_ref_n) only feeds the
        per-layer cosines and the plaintext-cascade column: below 1e-4 relative it is a logged warning
        (another machine's float64 cascade), above it a failure."""
        other = {}
        for line in open(self.a.fixture_ref):
            if line.strip():
                r = json.loads(line); other[r["batch"]] = r
        rows = ["batch\tfile\tresult\tmax_rel_stat_diff"]
        for b, r in recs.items():
            o = other.get(b)
            if not o:
                rows.append(f"{b}\t-\tnot in reference\t"); continue
            for k in ("embedding", "mask", "labels_tail", "n_real", "layer11_ref_n"):
                if k not in r or k not in o:
                    continue
                if r[k]["sha256"] == o[k]["sha256"]:
                    rows.append(f"{b}\t{k}\tidentical\t0"); continue
                sa = max(abs(o[k]["sum_abs"]), 1e-300)
                d = max(abs(r[k]["sum"] - o[k]["sum"]) / sa, abs(r[k]["sum_abs"] - o[k]["sum_abs"]) / sa,
                        abs(r[k]["sum_sq"] - o[k]["sum_sq"]) / max(abs(o[k]["sum_sq"]), 1e-300))
                if d < 1e-6:
                    res = "same statistics"
                elif k.startswith("layer") and d < 1e-4:
                    res = "reference within 1e-4 (warning)"
                else:
                    res = "DIFFERENT"
                rows.append(f"{b}\t{k}\t{res}\t{d:.3g}")
        bad = [r for r in rows if "DIFFERENT" in r]
        if quiet:
            for b in recs:
                res = sorted({r.split("\t")[2] for r in rows[1:] if r.startswith(b + "\t")})
                warn = [r for r in rows[1:] if r.startswith(b + "\t") and "warning" in r]
                self.log("fixtures", f"{b} vs reference copy: {', '.join(res)}"
                         + (f" ({'; '.join(w.split(chr(9))[1] + ' ' + w.split(chr(9))[3] for w in warn)})" if warn else ""))
            if bad:
                raise FixtureError(f"fixture differs from the reference copy: {bad[0]}")
            return
        self.write("fixtures_vs_reference.tsv", "\n".join(rows) + "\n")
        self.log("fixtures", f"compared with {os.path.basename(self.a.fixture_ref)}: "
                             f"{sum('identical' in r for r in rows)} identical, "
                             f"{sum('same statistics' in r for r in rows)} same statistics, {len(bad)} different")

    # ── builds ──
    def build_dir(self, node):
        return f"{node.scratch}/fv_build_sm{node.arch}_{self.build_id}"

    def builds(self, dry=False, nodes=None):
        nodes = nodes if nodes is not None else [self.client] + self.workers
        todo = {}
        for n in nodes:
            todo.setdefault((n.hostkey, n.scratch, n.arch), n)
        recs = self.m.setdefault("builds", {})

        def one(n):
            bd = self.build_dir(n)
            key = f"{n.name}_sm{n.arch}"
            with self.hostlock(n):
                ok, why = self.stamp_ok(n)
                if ok:
                    recs[key] = {**recs.get(key, {}), "binary_sha256": why, "build_hash": self.build_id,
                                 "define": f"{STAMP_DEFINE}={self.stamp_value()}"}
                    return f"{key}: built ({self.build_id})"
                if dry:
                    return f"{key}: would build sm_{n.arch} on {n.name}"
            src = self.push_source(n, "bsrc")
            cuda = n.opts.get("cuda", "/usr/local/cuda")
            cmake = n.opts.get("cmake", "cmake")
            jobs = n.opts.get("jobs", "16")
            define = f"-D{STAMP_DEFINE}={self.stamp_value()}"
            script = (f"export PATH={cuda}/bin:$PATH CUDACXX={cuda}/bin/nvcc; {cuda}/bin/nvcc --version | tail -1; "
                      f"{cmake} --version | head -1; rm -f {bd}/.fv_built {bd}/.fv_stamp.json; "
                      f"{cmake} -S {src} -B {bd} -DCMAKE_CUDA_ARCHITECTURES={n.arch} "
                      f"'-DCMAKE_CXX_FLAGS={define}' '-DCMAKE_CUDA_FLAGS={define}' && "
                      f"{cmake} --build {bd} -j{jobs} --target obelisk && "
                      f"({artifact_list(bd)}) > {bd}/.fv_built.tmp && mv {bd}/.fv_built.tmp {bd}/.fv_built")
            jd = f"{n.scratch}/{self.run_id}/jobs"
            self.log(key, f"building sm_{n.arch}")
            with self.hostlock(n):
                rc, s = self.job(n, jd, f"build_sm{n.arch}", src, "", ["bash", "-c", script], poll=20)
            txt = self.fetch_text(n, f"{jd}/build_sm{n.arch}.log", f"builds/{key}.log")
            if rc != 0:
                raise SystemExit(f"build {key} failed (rc {rc}), see <run>/builds/{key}.log")
            arts = n.ok(f"cat {bd}/.fv_built")
            sha = hashlib.sha256(arts.encode()).hexdigest()
            nv = next((l for l in txt.splitlines() if l.startswith("Build cuda")), "")
            stamp = {"build_hash": self.m["source"]["build_hash"], "define": f"{STAMP_DEFINE}={self.stamp_value()}",
                     "patches": sorted(x["sha256"] for x in self.m["source"].get("patches", [])), "arch": n.arch,
                     "binary_sha256": sha, "artifacts": arts.splitlines(), "nvcc": nv}
            self.put(n, f"{bd}/.fv_stamp.json", json.dumps(stamp))
            recs[key] = {"binary_sha256": sha, "build_hash": self.build_id, "nvcc": nv, "secs": round(s),
                         "define": stamp["define"]}
            return f"{key}: built in {s:.0f} s"

        with cf.ThreadPoolExecutor(len(todo)) as ex:
            for r in ex.map(one, todo.values()):
                self.log("build", r)
        for n in nodes:                             # every node label points at the build it uses
            rep = todo[(n.hostkey, n.scratch, n.arch)]
            if f"{rep.name}_sm{rep.arch}" in recs:
                recs[f"{n.name}_sm{n.arch}"] = recs[f"{rep.name}_sm{rep.arch}"]
        self.save()

    def stamp_value(self):
        """The build-time define every object of this run's binaries is compiled with: the build hash
        and the patch hashes."""
        ps = "_".join(sorted(x["sha256"][:12] for x in self.m["source"].get("patches", [])))
        return f"{self.build_id}" + (f"_{ps}" if ps else "")

    def stamp_ok(self, n):
        """(True, artifact hash) if n's build was compiled from this run's source copy and patches: the
        stamp, the define in CMakeCache.txt and the hash over the executable and the shared libraries it
        loads from the build directory (libPhantom.so holds the library fixes) agree; else (False, why)."""
        bd = self.build_dir(n)
        p = n.sh(f"cat {bd}/.fv_stamp.json 2>/dev/null; echo; "
                 f"grep -c -- '-D{STAMP_DEFINE}={self.stamp_value()}' {bd}/CMakeCache.txt 2>/dev/null; "
                 f"echo ==; {artifact_list(bd)} 2>/dev/null")
        head, _, arts = p.stdout.partition("==\n")
        lines = head.strip().splitlines()
        try:
            st = json.loads(lines[0]); hits = int(lines[1])
        except (IndexError, ValueError):
            return False, "no build stamp"
        sha = hashlib.sha256(arts.encode()).hexdigest()
        want = sorted(x["sha256"] for x in self.m["source"].get("patches", []))
        if st.get("build_hash") != self.m["source"]["build_hash"] or st.get("patches") != want:
            return False, "built from another source or patch set"
        if st.get("binary_sha256") != sha or hits < 2:
            return False, "binary or configuration changed after the build"
        return True, sha

    def binary_reads(self, n, names):
        """The switches whose names the node's executable or a shared library it loads from the build
        directory contains (std::getenv reads them by name)."""
        if not names:
            return []
        bd = self.build_dir(n)
        files = f"$(cd {bd} && {ARTIFACT_FILES} | sed 's|^|{bd}/|')"
        out = n.sh(f"F=\"{files}\"; " + " ; ".join(
            f"grep -q -a -F -- {shlex.quote(x)} $F && echo {shlex.quote(x)}" for x in names)).stdout.split()
        return [x for x in names if x in out]

    def verify_builds(self, nodes=None):
        bad = []
        names = sorted(self.m["config"].get("set_env", {}))
        for n in nodes if nodes is not None else [self.client] + self.workers:
            ok, why = self.stamp_ok(n)
            if not ok:
                bad.append(f"{n.label}: {why}")
            elif names:
                got = self.binary_reads(n, names)
                if got != names:
                    bad.append(f"{n.label}: its binary does not read {', '.join(x for x in names if x not in got)}")
                with self.mlock:
                    self.m.setdefault("binary_reads", {})[n.label] = got
        if bad:
            raise SystemExit("refusing to start: " + "; ".join(bad) + " (run the build stage)")
        self.log("build", f"every binary carries build {self.stamp_value()}")

    def check_weights(self, rec):
        """Refuse to run unless the key set has the expected main-secret and ephemeral weights."""
        exp = self.m["config"].get("expect", {})
        bad = []
        if exp.get("main_hw") is not None and rec.get("main_hw_measured") != exp["main_hw"]:
            bad.append(f"main secret Hamming weight {rec.get('main_hw_measured')} (measured on the client), "
                       f"expected {exp['main_hw']}")
        if exp.get("eph_hw") is not None and rec.get("eph_hw_logged") != exp["eph_hw"]:
            bad.append(f"ephemeral ModRaise secret weight {rec.get('eph_hw_logged')} (key generation log), "
                       f"expected {exp['eph_hw']}")
        for k, e in (("main_hw_keygen_line", "main_hw"), ("eph_hw_keygen_line", "eph_hw")):
            if exp.get(e) is not None and rec.get(k) is not None and rec[k] != exp[e]:
                bad.append(f"key generation reports {k.split('_')[0]} weight {rec[k]}, expected {exp[e]}")
        if bad:
            raise SystemExit("refusing to start: " + "; ".join(bad))

    def measure_weights(self, rec):
        c = self.client
        out = c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py skweight "
                   f"{self.ks_chain}/keys/secret_key.txt", timeout=1800, what="main-secret weight")
        r = json.loads(out.strip().splitlines()[-1])
        rec["main_hw_measured"] = r.get("hamming_weight")
        txt = (self.out / "keys/keygen.log").read_text() if (self.out / "keys/keygen.log").exists() else ""
        m = re.findall(r"\[sse\] sparse secret: (\d+) nonzero coefficients -> (\d+)", txt)
        rec["eph_hw_logged"] = int(m[-1][1]) if m else None
        rec["eph_source_nonzero"] = int(m[-1][0]) if m else None
        k = re.findall(r"\[sse\] keys: main secret HW (\d+).*?\(HW (\d+)\)", txt)
        rec["main_hw_keygen_line"] = int(k[-1][0]) if k else None
        rec["eph_hw_keygen_line"] = int(k[-1][1]) if k else None
        rec["sse_lines"] = [l for l in txt.splitlines() if l.startswith("[sse]")]

    # ── one key set ──
    def keys(self, dry=False):
        c = self.client
        rec = self.m.get("keyset")
        if not dry:
            self.prepare_client()
            self.verify_builds()
        if rec:
            lst = c.helper("sha256tree", f"{self.ks_chain}/eval_keys", timeout=1800).stdout
            if hashlib.sha256(lst.encode()).hexdigest() != rec["id"]:
                raise SystemExit("the recorded key set is missing or changed; a run never draws a second "
                                 "key set: start a new --out")
            self.log("keys", f"key set {rec['id'][:16]} verified on the client")
            self.check_weights(rec)
        elif dry:
            self.log("keys", f"would draw one key set on {c.label} (SSE={self.flags['SSE']}) "
                             f"and copy ~{EVK_BYTES / 1e9:.1f} GB of evaluation keys to "
                             f"{len({(w.hostkey, w.scratch) for w in self.workers})} worker scratch dir(s)")
            return
        else:
            kv, meta = self.batch_env(self.batches[0])
            envf = f"{self.c_run}/jobs/keygen.env"
            self.put(c, envf, self.env_file(kv, c.gpu))
            c.ok(f"rm -rf {self.ks} && mkdir -p {self.ks_chain}")
            bin_ = f"{self.build_dir(c)}/bin/obelisk"
            with self.client_gpu:
                self.wait_client_gpu(8192)
                rc, s = self.job(c, f"{self.c_run}/jobs", "keygen", self.ks, envf,
                                 [bin_, "--bert-keygen", "--task", "ks"], poll=5)
            self.fetch_text(c, f"{self.c_run}/jobs/keygen.log", "keys/keygen.log")
            if rc != 0:
                raise SystemExit("key generation failed, see <run>/keys/keygen.log")
            c.ok(f"echo {meta['KEYKIND']} > {self.ks_chain}/keys/secret_key.kind && chmod 700 {self.ks_chain}/keys")
            lst = c.helper("sha256tree", f"{self.ks_chain}/eval_keys", timeout=1800).stdout
            kid = hashlib.sha256(lst.encode()).hexdigest()
            size = int(c.ok(f"du -sb {self.ks_chain}/eval_keys | cut -f1").strip())
            self.m["keyset"] = rec = {"id": kid, "run_sh_keykind": meta["KEYKIND"], "eval_key_bytes": size,
                                      "created_utc": now(), "client": c.label, "keygen_s": round(s, 1)}
            self.write("keys/keyset_files.sha256", lst)
            self.write("keys/keyset_id.txt", kid + "\n")
            self.measure_weights(rec)
            self.save()
            self.log("keys", f"drew key set {kid[:16]} ({size / 2**30:.2f} GiB evaluation keys); "
                             f"main secret Hamming weight {rec['main_hw_measured']} (measured on the client), "
                             f"ephemeral ModRaise weight {rec['eph_hw_logged']} (key generation log); "
                             "the secret key stays in the client's key directory")
            self.check_weights(rec)
        self.distribute_keys(self.workers)

    def distribute_keys(self, workers):
        """The evaluation keys to every worker scratch, verified there by their hashes."""
        c, rec = self.client, self.m["keyset"]
        done = set()
        for w in workers:
            k = (w.hostkey, w.scratch)
            if k in done:
                continue
            done.add(k)
            dst = self.evk_dir(w)
            with self.hostlock(w):
                if w.sh(f"cat {dst}/.fv_evk 2>/dev/null").stdout.strip() == rec["id"]:
                    continue
                t0 = time.time()
                copy(c, f"{self.ks_chain}/eval_keys", w, dst, is_dir=True, delete=True)
                got = w.helper("sha256tree", dst, timeout=1800).stdout
                got = "\n".join(l for l in got.splitlines() if not l.endswith(".fv_evk")) + "\n"
                if hashlib.sha256(got.encode()).hexdigest() != rec["id"]:
                    raise SystemExit(f"{w.name}: evaluation keys differ after the copy")
                w.ok(f"echo {rec['id']} > {dst}/.fv_evk")
            self.log("keys", f"evaluation keys on {w.name} verified ({time.time() - t0:.0f} s)")

    def evk_dir(self, w):
        return f"{w.scratch}/{self.run_id}/evk"

    def wait_client_gpu(self, need_mib):
        c = self.client
        if any(w.hostkey == c.hostkey and w.gpu == c.gpu and not w.shared for w in self.workers):
            # the client GPU is also an exclusive worker slot (smoke test): it must be empty, not just roomy
            self.gpu_wait(c, self.a.gpu_free_secs, "client")
            return
        tot = int(c.info.get("gpu_mem_mib", 0) or 0)
        t0 = time.time()
        while not self.stop.is_set():
            rc, s = c.kv("gpustate", c.gpu, timeout=120)
            used = int(s.get("used_mib", "0") or 0)
            if tot - used >= need_mib:
                return
            if time.time() - t0 > 60:
                self.log("client", f"waiting for {need_mib} MiB on the client GPU ({tot - used} free)")
                t0 = time.time()
            time.sleep(15)
        raise Interrupted()

    # ── worker preparation (once per host) ──
    def prepare_worker(self, w):
        with self.hostlock(w):
            wd = f"{w.scratch}/{self.run_id}/weights"
            tasks = sorted({base(b) for b in self.batches})
            if w.sh(f"cat {wd}/.fv_ok 2>/dev/null").stdout.strip() == ",".join(tasks):
                return
            for t in tasks:
                copy(self.client, f"{self.c_root}/server/data/{t}/folded_12L", w, f"{wd}/{t}/folded_12L",
                     is_dir=True, delete=True)
                for f in ("softmax_exp_c.npy", "tanh_window.npy", "tanh_coeffs.npy"):
                    copy(self.client, f"{self.c_root}/server/data/{t}/{f}", w, f"{wd}/{t}/{f}")
            w.ok(f"echo {','.join(tasks)} > {wd}/.fv_ok")
            self.log(w.name, "weights copied")

    def slot_root(self, w):
        return f"{w.scratch}/{self.run_id}/slot{w.gpu}" + (f"_{w.slot}" if w.slot else "")

    def setup_slot(self, w):
        src = self.push_source(w)
        self.prepare_worker(w)
        r = self.slot_root(w)
        w.ok(f"mkdir -p {r}/server/data {r}/jobs && ln -sfn {src}/server/data/gd_tables {r}/server/data/gd_tables "
             f"&& ln -sfn {src}/server/data/sm2fix {r}/server/data/sm2fix", what="slot root")
        return src

    # ── the scheduler ──
    def run(self):
        bs = self.m["batches"]
        for b in self.batches:
            rec = bs.setdefault(b, {"status": "pending", "attempts": []})
            if rec["status"] == "running":
                last = rec["attempts"][-1]
                cj = last.get("current_job")
                if cj:
                    n = next((x for x in self.workers + [self.client] if x.label == cj["node"]), None)
                    if n:
                        r = n.kill(cj["jobdir"], cj["name"], cj["expect"])
                        self.log("driver", f"{b}: left-over job {cj['name']} of attempt {last['n']}: {r}")
                last.update(result="interrupted (driver stopped)", end=last.get("end") or now())
                rec["status"] = "pending"
        self.save()
        self.queue = [b for b in self.batches if bs[b]["status"] in ("pending", "failed")]
        if not self.queue:
            self.log("driver", "every batch is finished")
            return
        self.prepare_client()
        self.verify_builds()
        self.check_weights(self.m["keyset"])
        self.qlock = threading.Lock()
        slots = sorted(self.workers, key=step_estimate)
        self.live = list(slots)
        self.expect_free = {}
        self.log("driver", f"{len(self.queue)} batch(es) to run on {len(slots)} slot(s); key set "
                           f"{self.m['keyset']['id'][:16]}; layers {self.layers[0]}-{self.layers[-1]}")
        self.retired = set()
        threads = {}
        for i, w in enumerate(slots):
            t = threading.Thread(target=self.slot_loop, args=(w, i * 2), daemon=True)
            t.start(); threads[w.key] = t
        mt, last = os.path.getmtime(self.a.hosts), time.time()
        self.reload_hosts(threads)      # lines added between the driver's start and now
        while any(t.is_alive() for t in threads.values()):
            time.sleep(2)
            if time.time() - last > 30:
                last = time.time()
                try:
                    m2 = os.path.getmtime(self.a.hosts)
                except OSError:
                    continue
                if m2 != mt:
                    mt = m2
                    self.reload_hosts(threads)
        self.save()
        left = [b for b in self.batches if self.m["batches"][b]["status"] not in ("done", "diverged")]
        if left:
            self.log("driver", f"{len(left)} batch(es) not finished ({' '.join(left)}); run the same command "
                               "again (same --out, same key set) when slots are free")
        else:
            self.cleanup_workers()

    def cleanup_workers(self):
        """After the last batch: this run's evaluation keys, weights and slot directories leave every
        worker scratch; a host with cleanup=all (e.g. a RAM disk) also loses its source copies and builds.
        The client's key set stays until the results are final."""
        done = set()
        for w in self.workers:
            k = (w.hostkey, w.scratch)
            if k in done:
                continue
            done.add(k)
            run_dir = f"{w.scratch}/{self.run_id}"
            if w.hostkey == self.client.hostkey and w.scratch == self.client.scratch:
                cmd = f"rm -rf {run_dir}/evk {run_dir}/weights {run_dir}/slot*"
            else:
                cmd = f"rm -rf {run_dir}"
            if w.opts.get("cleanup") == "all":
                cmd += f" {w.scratch}/fv_src_* {w.scratch}/fv_bsrc_* {w.scratch}/fv_build_*; rmdir {w.scratch} 2>/dev/null; true"
            r = w.sh(cmd, timeout=1800)
            self.log("cleanup", f"{w.name}: {'removed' if r.returncode == 0 else 'cleanup failed'} "
                                f"{'everything under its scratch' if w.opts.get('cleanup') == 'all' else 'this run’s keys, weights and slots'}")

    def take(self, w):
        """The next batch for slot w, or None. End-game rule: w waits while the other live slots
        could finish every remaining batch clearly before w would finish one."""
        said = False
        while True:
            with self.qlock:
                if (self.out / "STOP").exists() or self.stop.is_set() or not self.queue \
                        or w.key in getattr(self, "retired", set()):
                    return None
                t = time.time()
                f = t + batch_time(w, len(self.layers))
                if len(self.live) <= 1 or len(self.queue) > others_before(
                        w, f, self.expect_free, self.live, t, len(self.layers)):
                    self.expect_free[w] = f
                    return self.queue.pop(0)
            if not said:
                self.log(w.label, "waiting: faster slots will finish the remaining batches sooner")
                said = True
            time.sleep(60)

    def slot_loop(self, w, delay):
        try:
            self._slot_loop(w, delay)
        finally:
            with self.qlock:
                if w in self.live:
                    self.live.remove(w)
                self.expect_free.pop(w, None)

    def _slot_loop(self, w, delay):
        time.sleep(delay)
        strikes = 0
        try:
            src = self.setup_slot(w)
        except Exception as e:
            self.log(w.label, f"slot setup failed, slot not used: {e}")
            return
        while True:
            b = self.take(w)
            if b is None:
                return
            rec = self.m["batches"][b]
            att = {"n": len(rec["attempts"]) + 1, "slot": w.label, "gpu": w.info.get("gpu_name"),
                   "start": now(), "keyset": self.m["keyset"]["id"][:16]}
            with self.mlock:
                rec["attempts"].append(att); rec["status"] = "running"
            self.save()
            try:
                summary = self.run_batch(w, b, att, src)
            except Interrupted:
                with self.mlock:
                    att.update(result="interrupted", end=now()); rec["status"] = "pending"
                self.save()
                self.cleanup_batch(w, b, att)
                return
            except Diverged as e:
                with self.mlock:
                    att.update(result=f"diverged at layer {e.layer} ({e.why})", end=now())
                    again = self.a.retry_diverged and att["n"] < self.a.max_attempts
                    rec["status"] = "pending" if again else "diverged"
                    if again:
                        with self.qlock:
                            self.queue.insert(0, b)
                self.save()
                self.log(w.label, f"{b}: attempt {att['n']} diverged at layer {e.layer} ({e.why})"
                                  + ("; queued again" if again else "; its inputs count as rejected"))
                self.cleanup_batch(w, b, att)
                if not again:
                    self.finish_rejected(b, att, f"diverged_l{e.layer}")
            except (InfraError, Exception) as e:
                tb = traceback.format_exc()
                self.write(f"batches/{b}/a{att['n']}/error.txt", tb)
                strikes += 0 if isinstance(e, FixtureError) else 1
                with self.mlock:
                    att.update(result=self.scrub(f"failed: {str(e)[:300]}"), end=now())
                    again = att["n"] < self.a.max_attempts
                    rec["status"] = "pending" if again else "failed"
                    if again:
                        with self.qlock:
                            self.queue.insert(0, b)
                self.save()
                self.log(w.label, f"{b}: attempt {att['n']} failed: {str(e)[:300]}"
                                  + ("; queued again" if again else "; no attempts left"))
                self.cleanup_batch(w, b, att)
                if strikes >= 2:
                    self.log(w.label, "two failures on this slot, slot retired")
                    return
            else:
                strikes = 0
                with self.mlock:
                    att.update(result="done", end=now(), **summary); rec["status"] = "done"
                    att.pop("current_job", None)
                self.save()

    def set_job(self, att, node, jobdir, name, expect):
        with self.mlock:
            att["current_job"] = {"node": node.label, "jobdir": jobdir, "name": name, "expect": expect}
        self.save()

    def cleanup_batch(self, w, b, att):
        """Remove an attempt's ciphertexts and decrypted outputs (logs stay)."""
        try:
            w.sh(f"rm -rf {self.slot_root(w)}/server/data/{b}")
            self.client.sh(f"rm -rf {self.c_root}/server/data/{b}/he_chain {self.c_root}/server/data/{b}__full")
        except Exception as e:
            self.log(w.label, f"{b}: cleanup failed: {e}")

    def finish_rejected(self, b, att, reason):
        c = self.client
        cd = f"{self.c_run}/batches/{b}"
        c.ok(f"mkdir -p {cd} && cd {self.c_root} && {c.python} fullval/clientside.py rejected {b} "
             f"{start_of(b)} {n_real(b)} {cd}/preds.tsv {reason}")
        loc = Node("relay", "driver", "local", "-", 0, 0, str(self.out), {})
        copy(c, f"{cd}/preds.tsv", loc, str(self.out / f"batches/{b}/preds.tsv"))

    def gpu_wait(self, w, secs, who):
        """Exclusive slot: the GPU has had no compute process of any user and < 100 MiB in use for secs
        seconds. Shared GPU (share=1 or slots=N in the hosts file, e.g. a 96 GB card next to the client):
        at least need_mib MiB free, twice 10 s apart; other processes are allowed and logged."""
        t0 = time.time()
        if w.shared:
            tot = int(w.info.get("gpu_mem_mib", 0) or 0)
            said = 0.0
            while not self.stop.is_set():
                ok = 0
                for _ in range(2):
                    st = w.kv("gpustate", w.gpu, timeout=120)[1]
                    free = tot - int(st.get("used_mib", "0") or 0)
                    ok += free >= w.need_mib
                    time.sleep(10)
                if ok == 2:
                    return time.time() - t0
                if time.time() - said > 600:
                    self.log(who, f"shared GPU: {free} MiB free, waiting for {w.need_mib} MiB "
                                  f"(processes {st.get('pids', '').strip() or 'none'})")
                    said = time.time()
                time.sleep(20)
            raise Interrupted()
        while not self.stop.is_set():
            p = w.helper("gpufree", w.gpu, secs, 600, timeout=900)
            if p.returncode == 0:
                return time.time() - t0
            self.log(who, f"GPU busy ({p.stdout.strip()}), waiting")
        raise Interrupted()

    def mem_wait(self, w, who):
        t0 = None
        while not self.stop.is_set():
            p = w.helper("memok", 50, timeout=120)
            if p.returncode == 0:
                return
            if t0 is None or time.time() - t0 > 600:
                self.log(who, f"host memory below 50 % free ({p.stdout.strip()}), waiting")
                t0 = time.time()
            time.sleep(30)
        raise Interrupted()

    def run_batch(self, w, b, att, src):
        c, t, st, nr = self.client, base(b), start_of(b), n_real(b)
        k = att["n"]
        who = f"{w.label} {b}#{k}"
        adir = f"batches/{b}/a{k}"
        loc = Node("relay", "driver", "local", "-", 0, 0, str(self.out), {})
        kv, meta = self.batch_env(b)
        bin_c = f"{self.build_dir(c)}/bin/obelisk"
        bin_w = f"{self.build_dir(w)}/bin/obelisk"
        serial = (w.hostkey == c.hostkey and w.gpu == c.gpu and not w.shared)
        # records: environment, key set, node
        envtxt = "".join(f"{x}={kv[x]}\n" for x in sorted(kv))
        flags = " ".join(f"{x}={v}" for x, v in self.flags.items())
        ks = self.m["keyset"]
        exp = self.m["config"].get("expect", {})
        pl = "".join(f"# patch {x['name']} sha256 {x['sha256']} ({x['how']})\n" for x in self.m["source"].get("patches", []))
        se = self.m["config"].get("set_env", {})
        if se:
            reads = self.m.get("binary_reads", {})
            pl += "".join(f"# switch {k}={v} set by the driver for every step"
                          f"{' (run.sh sets the same)' if meta.get('set_env_from_runsh', {}).get(k) else ''}; "
                          f"read by the worker and client binaries: "
                          f"{'yes' if k in reads.get(w.label, []) and k in reads.get(c.label, []) else 'NO'}\n"
                          for k, v in sorted(se.items()))
        self.write(f"{adir}/env.txt", f"# {flags}\n"
                   f"# main secret Hamming weight {ks.get('main_hw_measured')} (measured on the client from its key; "
                   f"key generation reports {ks.get('main_hw_keygen_line')}; expected {exp.get('main_hw', '-')})\n"
                   f"# ephemeral ModRaise secret weight {ks.get('eph_hw_logged')} (key generation log; expected "
                   f"{exp.get('eph_hw', '-')})\n"
                   f"# key set {ks['id']}\n{pl}"
                   f"# source {self.m['source']['hash']}, build {self.stamp_value()} (-D{STAMP_DEFINE})\n"
                   f"# CUDA_VISIBLE_DEVICES=<the slot's GPU>\n" + envtxt)
        self.write(f"{adir}/keyset_id.txt", self.m["keyset"]["id"] + "\n")
        bk = f"{w.name}_sm{w.arch}"
        hinfo = {"slot": w.label, "gpu_index": w.gpu, **{x: w.info.get(x) for x in
                 ("gpu_name", "driver", "gpu_mem_mib", "power_limit_w", "cpus")},
                 "cuda_arch": w.arch, "binary_sha256": self.m.get("builds", {}).get(bk, {}).get("binary_sha256"),
                 "shared_gpu": w.shared, "slot_on_gpu": w.slot,
                 "client": c.label, "client_gpu": c.info.get("gpu_name"), "attempt": k}
        self.write(f"{adir}/host.txt", "".join(f"{x}={v}\n" for x, v in hinfo.items()))
        self.log(who, f"start on {w.info.get('gpu_name')}")

        # client: the batch fixture (made now if missing), a fresh chain directory with the key set's
        # key directory, the input encryption
        self.ensure_fixture(b)
        cb = f"{self.c_root}/server/data/{b}"
        cj = f"{self.c_run}/jobs/{b}_a{k}"
        c.ok(f"rm -rf {cb}/he_chain {cb}__full && mkdir -p {cb}/he_chain/ct {cj} && "
             f"ln -sfn {self.ks_chain}/keys {cb}/he_chain/keys")
        self.put(c, f"{cj}/env.sh", self.env_file(kv, c.gpu))

        # worker: batch directory on local disk, evaluation keys and weights linked
        r = self.slot_root(w)
        wb = f"{r}/server/data/{b}"
        wj = f"{r}/jobs/{b}_a{k}"
        wd = f"{w.scratch}/{self.run_id}/weights/{t}"
        w.ok(f"rm -rf {wb} {wj} && mkdir -p {wb}/cascade_ref {wb}/he_chain/ct {wj} && "
             f"ln -sfn {wd}/folded_12L {wb}/folded_12L && cp {wd}/softmax_exp_c.npy {wd}/tanh_window.npy "
             f"{wd}/tanh_coeffs.npy {wb}/ && ln -sfn {self.evk_dir(w)} {wb}/he_chain/eval_keys", what="batch dir")
        self.put(w, f"{wj}/env.sh", self.env_file(kv, w.gpu))
        p = w.kv("diskfree", r)[1]
        if float(p.get("free_gib", 0)) < WORKER_DISK_GB:
            raise InfraError(f"only {p.get('free_gib')} GiB free on the worker scratch")
        # one input at a time exists on the client: the upload slot is held from the encryption on
        with self.uploads:
            with self.client_gpu:
                self.wait_client_gpu(16384)
                self.set_job(att, c, cj, "encrypt", bin_c)
                rc, s = self.job(c, cj, "encrypt", self.c_root, f"{cj}/env.sh",
                                 [bin_c, "--bert-encrypt-input", "--task", b], poll=3)
            self.fetch_text(c, f"{cj}/encrypt.log", f"{adir}/client_encrypt.log")
            if rc != 0:
                c.sh(f"rm -f {cb}/he_chain/ct/input_n.ctbin {cb}/he_chain/ct/input_a.ctbin")
                raise InfraError(f"input encryption failed (rc {rc})")
            rows = {"encrypt_s": round(s, 1)}
            t0 = time.time()
            try:
                copy(c, f"{cb}/cascade_ref/mask.npy", w, f"{wb}/cascade_ref/mask.npy")
                for na in "na":
                    copy(c, f"{cb}/he_chain/ct/input_{na}.ctbin", w, f"{wb}/he_chain/ct/input_{na}.ctbin")
            finally:
                c.sh(f"rm -f {cb}/he_chain/ct/input_n.ctbin {cb}/he_chain/ct/input_a.ctbin")
            rows["upload_s"] = round(time.time() - t0, 1)
        self.log(who, f"input encrypted ({rows['encrypt_s']} s) and on the worker ({rows['upload_s']} s)")

        # GPU and memory checks, then the layers
        waited = self.gpu_wait(w, self.a.gpu_free_secs, who)
        self.mem_wait(w, who)
        layer_rows, div = {}, {"layer": None, "why": None}
        dropped = {i: threading.Event() for i in self.layers}
        ex = cf.ThreadPoolExecutor(1)
        futs = []

        def check():
            for f in futs:
                if f.done() and f.exception():
                    raise f.exception()
            if div["layer"] is not None and self.a.on_diverge == "stop":
                raise Diverged(div["layer"], div["why"])
            if self.stop.is_set():
                raise Interrupted()

        def fetch(i):
            ct = f"{wb}/he_chain/ct/layer{i}_out_n.ctbin"
            k2 = f"{wb}/he_chain/ct/layer{i}_out_n.k{self.a.limbs}.ctbin"
            row = layer_rows[i]
            try:
                d = json.loads(w.ok(f"{w.python} {src}/fullval/ctdrop.py {ct} {k2} {self.a.limbs}",
                                    timeout=1800, what="ctdrop").strip().splitlines()[-1])
                row["ctdrop_s"] = d["secs"]
                if self.a.check_drop:
                    with self.downloads:
                        copy(w, ct, c, f"{cb}__full/he_chain/ct/layer{i}_out_n.ctbin")
            finally:
                dropped[i].set()
            t1 = time.time()
            with self.downloads:
                copy(w, k2, c, f"{cb}/he_chain/ct/layer{i}_out_n.ctbin")
                copy(w, f"{wb}/he_chain/layer{i}_server.txt", c, f"{cb}/he_chain/layer{i}_server.txt")
            w.ok(f"rm -f {k2}")
            row["download_s"] = round(time.time() - t1, 1)
            with self.client_gpu:
                self.wait_client_gpu(4096)
                rc, s = self.job(c, cj, f"decrypt{i}", self.c_root, f"{cj}/env.sh",
                                 [bin_c, "--bert-decrypt-layer", str(i), "--task", b], poll=2)
                if self.a.check_drop:
                    c.ok(f"mkdir -p {cb}__full/he_chain && cd {cb}__full && for x in cascade_ref folded_12L; do "
                         f"ln -sfn {cb}/$x $x; done && ln -sfn {self.ks_chain}/keys he_chain/keys", what="alias")
                    rc2, _ = self.job(c, cj, f"decrypt{i}_full", self.c_root, f"{cj}/env.sh",
                                      [bin_c, "--bert-decrypt-layer", str(i), "--task", f"{b}__full"], poll=2)
                    self.fetch_text(c, f"{cj}/decrypt{i}_full.log", f"{adir}/client_decrypt_layer{i}_full_limbs.log")
                    cmpj = c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py compare "
                                f"{cb}/he_chain/layer{i}_he_n.npy {cb}__full/he_chain/layer{i}_he_n.npy")
                    row["check_drop"] = json.loads(cmpj.strip().splitlines()[-1])
                    c.ok(f"rm -rf {cb}__full/he_chain/ct {cb}__full/he_chain/layer{i}_he_*.npy")
            row["decrypt_s"] = round(s, 1)
            txt = self.fetch_text(c, f"{cj}/decrypt{i}.log", f"{adir}/client_decrypt_layer{i}.log")
            c.ok(f"rm -f {cb}/he_chain/ct/layer{i}_out_n.ctbin")
            keep = "--keep" if self.a.keep_npy else ""
            res = json.loads(c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py layer {b} {i} {st} {nr} {keep}",
                                  what="guard").strip().splitlines()[-1])
            if self.a.prune_fixtures and i != 11:
                # this layer's plaintext reference has served its purpose (its cosine and probe are in
                # layers.tsv); a restart of the batch makes the fixture again
                c.sh(f"rm -f {cb}/cascade_ref/layer{i}_ref_n.npy {cb}/cascade_ref/layer{i}_ref_a.npy")
            if rc != 0:
                if "non-finite" in txt:
                    res["status"] = "DIVERGED"; res["why"] = "non-finite decrypted values"
                else:
                    raise InfraError(f"layer {i}: client decryption failed (rc {rc})")
            row.update(res)
            if row.get("status") != "ok" and div["layer"] is None:
                div["layer"] = i
                div["why"] = row.get("why") or f"max |x| = {row.get('max_abs')}"
            rc_ = row.get("results_ct", {})
            self.log(who, f"layer {i}: server {row.get('server_s')} s, cos_n {rc_.get('cos_n', float('nan')):.7f}, "
                          f"max|x| {row.get('max_abs', float('nan')):.3g}, guard {row.get('status')}"
                          + (f", drop check {row['check_drop']}" if "check_drop" in row else ""))
            self.write_layers(adir, layer_rows)

        try:
            for j, i in enumerate(self.layers):
                check()
                if serial:
                    for f in futs:
                        f.result()
                    check()
                if j > 0 and w.shared:
                    self.gpu_wait(w, 0, who)
                    self.mem_wait(w, who)
                elif j > 0:
                    p = w.kv("gpustate", w.gpu)[1]
                    if p.get("pids", "").strip():
                        self.log(who, f"another process on the GPU ({p['pids'].strip()}), waiting for "
                                      f"{self.a.gpu_free_secs} s free")
                        self.gpu_wait(w, self.a.gpu_free_secs, who)
                    self.mem_wait(w, who)
                layer_rows[i] = {"layer": i, "started": now()}
                w.sh(f"rm -f {wb}/he_chain/layer{i}_server.txt")
                self.set_job(att, w, wj, f"step{i}", bin_w)
                killed = {"done": False}
                rc, s = self.job(w, wj, f"step{i}", r, f"{wj}/env.sh",
                                 [bin_w, "--bert-step", str(i), "--task", b], poll=10,
                                 on_poll=lambda: self._watch(w, wj, f"step{i}", bin_w, div, killed))
                steplog = self.fetch_text(w, f"{wj}/step{i}.log", f"{adir}/server_layer{i}.log", gz=True)
                sse = re.findall(r"\[sse\] on: main secret HW (\d+).*?\(HW (\d+)\)", steplog)
                exp = self.m["config"].get("expect", {})
                if sse:
                    layer_rows[i]["sse_hw"] = f"{sse[-1][0]}/{sse[-1][1]}"
                    if (exp.get("main_hw") and int(sse[-1][0]) != exp["main_hw"]) or \
                            (exp.get("eph_hw") and int(sse[-1][1]) != exp["eph_hw"]):
                        raise InfraError(f"layer {i}: the server step reports main/ephemeral weights "
                                         f"{sse[-1][0]}/{sse[-1][1]}, expected {exp.get('main_hw')}/{exp.get('eph_hw')}")
                srv = w.sh(f"cat {wb}/he_chain/layer{i}_server.txt").stdout.split()
                if self.stop.is_set():
                    raise Interrupted()
                if div["layer"] is not None and self.a.on_diverge == "stop":
                    check()
                if rc != 0 or len(srv) < 3:
                    tail = w.sh(f"tail -5 {wj}/step{i}.log").stdout
                    raise InfraError(f"layer {i}: server step rc {rc}: {self.scrub(tail).strip()[-300:]}")
                al = w.sh(f"grep -c '^\\[alloc\\]' {wj}/step{i}.log").stdout.strip()
                layer_rows[i].update(server_s=float(srv[0]), peak_gib=float(srv[1]), key_load_s=float(srv[2]),
                                     step_wall_s=round(s, 1), alloc_retries=int(al or 0))
                # the step's input is no longer needed once the previous output has been reduced
                if j == 0:
                    w.ok(f"rm -f {wb}/he_chain/ct/input_n.ctbin {wb}/he_chain/ct/input_a.ctbin")
                else:
                    prev = self.layers[j - 1]
                    dropped[prev].wait()
                    if prev != 11:
                        w.ok(f"rm -f {wb}/he_chain/ct/layer{prev}_out_n.ctbin")
                futs.append(ex.submit(fetch, i))
            if self.flags["HEAD"] and self.layers[-1] == 11:
                for f in futs:
                    f.result()
                check()
                self.set_job(att, w, wj, "head", bin_w)
                rc, s = self.job(w, wj, "head", r, f"{wj}/env.sh", [bin_w, "--bert-head", "--task", b], poll=10)
                self.fetch_text(w, f"{wj}/head.log", f"{adir}/server_head.log")
                if rc != 0:
                    raise InfraError(f"encrypted head failed (rc {rc})")
                with self.downloads:
                    copy(w, f"{wb}/he_chain/ct/head_logits.ctbin", c, f"{cb}/he_chain/ct/head_logits.ctbin")
                with self.client_gpu:
                    self.wait_client_gpu(4096)
                    rc, s2 = self.job(c, cj, "decrypt_logits", self.c_root, f"{cj}/env.sh",
                                      [bin_c, "--bert-decrypt-logits", "--task", b], poll=2)
                self.fetch_text(c, f"{cj}/decrypt_logits.log", f"{adir}/client_decrypt_logits.log")
                if rc != 0:
                    raise InfraError("logit decryption failed")
                rows.update(head_s=round(s, 1))
            for f in futs:
                f.result()
            check()
        finally:
            ex.shutdown(wait=True)
            self.write_layers(adir, layer_rows)
        # predictions, records, cleanup
        loc_b = self.out / "batches" / b
        cd = f"{self.c_run}/batches/{b}"
        c.ok(f"mkdir -p {cd} && cp {cb}/he_chain/results_ct.csv {cd}/results_ct.csv")
        copy(c, f"{cd}/results_ct.csv", loc, str(self.out / adir / "results_ct.csv"))
        summ = {}
        if self.layers[-1] == 11 and self.layers[0] == 0 and c.sh(f"test -s {cb}/he_chain/layer11_he_n.npy").returncode:
            # (--on-diverge continue) layer 11 decrypted to non-finite values: no prediction
            self.finish_rejected(b, att, "nonfinite_l11")
            summ = {"n": nr, "correct": 0, "rejected": nr}
        elif self.layers[-1] == 11 and self.layers[0] == 0:
            out = c.ok(f"cd {self.c_root} && {c.python} fullval/clientside.py preds {b} {st} {nr} "
                       f"{cd}/preds.tsv {cd}/cls.npy", what="preds")
            summ = json.loads(out.strip().splitlines()[-1])
            for f in ("preds.tsv", "cls.npy"):
                copy(c, f"{cd}/{f}", loc, str(self.out / adir / f))
            self.write(f"{adir}/preds_summary.json", json.dumps(summ, indent=1))
        for f in ("env.txt", "keyset_id.txt", "host.txt", "layers.tsv", "preds.tsv", "cls.npy", "results_ct.csv"):
            if (self.out / adir / f).exists():
                shutil.copy2(self.out / adir / f, loc_b / f)
        w.ok(f"rm -rf {wb} {wj}/env.sh")
        c.ok(f"rm -rf {cb}/he_chain {cb}__full")
        if self.a.prune_fixtures and summ:
            # the remaining per-layer reference; the inputs, the layer-11 reference and the fingerprint stay
            c.ok(f"rm -f {cb}/cascade_ref/layer11_ref_a.npy")
        self.log(who, "done" + (f": {summ.get('correct')}/{summ.get('n')} correct, {summ.get('rejected')} rejected"
                                if summ else ""))
        return {"correct": summ.get("correct"), "rejected": summ.get("rejected"), **rows}

    def _watch(self, w, jobdir, name, expect, div, killed):
        if killed["done"]:
            return
        if self.stop.is_set() or (div["layer"] is not None and self.a.on_diverge == "stop"):
            killed["done"] = True
            r = w.kill(jobdir, name, expect)
            self.log(w.label, f"stopped {name} by PID: {r}")

    def write_layers(self, adir, rows):
        cols = ["layer", "server_s", "step_wall_s", "peak_gib", "key_load_s", "alloc_retries", "sse_hw", "ctdrop_s",
                "download_s", "decrypt_s", "cos_n", "cos_a", "mean_n", "max_n", "max_abs", "status",
                "probe_hits", "probe_hits_ref", "probe_agree_ref", "n"]
        lines = ["\t".join(cols)]
        for i in sorted(rows):
            r = dict(rows[i]); r.update(r.pop("results_ct", {}))
            lines.append("\t".join("" if r.get(x) is None else str(r.get(x)) for x in cols))
        self.write(f"{adir}/layers.tsv", "\n".join(lines) + "\n")

    # ── aggregate ──
    def aggregate(self):
        argv = [sys.executable, str(HERE / "aggregate.py"), "--run", str(self.out)]
        if self.a.earlier:
            argv += ["--earlier", self.a.earlier]
        if self.a.twin:
            argv += ["--twin", self.a.twin]
        p = subprocess.run(argv, capture_output=True, text=True)
        print(p.stdout + p.stderr)
        if p.returncode != 0:
            raise SystemExit("aggregate.py failed")

    # ── dry run ──
    def dry_run(self):
        todo = self.fixtures(dry=True)
        self.builds(dry=True)
        self.keys(dry=True)
        exp = self.m["config"].get("expect", {})
        self.log("dry-run", f"expected weights: main secret {exp.get('main_hw') or 'not checked'}, ephemeral "
                            f"{exp.get('eph_hw') or 'not checked'}; patches: " + ("; ".join(
                                f"{x['name']} {x['sha256'][:12]} {x['how']}" for x in self.m["source"].get("patches", []))
                                or "none"))
        se = self.m["config"].get("set_env", {})
        if se:
            for b in self.batches:                       # refuses on a conflict with run.sh
                kv, meta = self.batch_env(b)
            fr = meta.get("set_env_from_runsh", {})
            self.log("dry-run", "switches: " + ", ".join(
                f"{k}={v} ({'run.sh sets it too' if fr.get(k) else 'set by the driver; run.sh does not'})"
                for k, v in sorted(se.items())))
            for n in [self.client] + self.workers:
                if self.stamp_ok(n)[0]:
                    got = self.binary_reads(n, sorted(se))
                    self.log("dry-run", f"{n.label}: binary reads {len(got)} of {len(se)} switches"
                                        + ("" if len(got) == len(se) else
                                           f" (missing {', '.join(x for x in sorted(se) if x not in got)})"))
        slots = [w for w in self.workers if w.info]
        if not slots:
            self.log("dry-run", "no usable worker slot, no dispatch plan")
            return
        sched, wall = plan(slots, self.batches, layers=len(self.layers))
        lines = [f"dispatch plan ({len(slots)} slot(s), {len(self.batches)} batch(es), layers per batch "
                 f"{len(self.layers)}, link {BW / 1e6:.0f} MB/s):"]
        for b, s, t0, t1 in sched:
            lines.append(f"  {b:12s} {s.label:16s} {s.info.get('gpu_name', '?'):45s} "
                         f"start {t0 / 3600:5.2f} h  end {t1 / 3600:5.2f} h")
        lines.append(f"estimated wall time {wall / 3600:.2f} h (fixtures to make first: {len(todo)})")
        busy = [w.label for w in slots if self.m["nodes"].get(w.label, {}).get("busy_now")]
        lines.append(f"slots busy right now (another process on the GPU): {', '.join(busy) or 'none'}")
        self.write("plan.txt", "\n".join(lines) + "\n")
        print("\n".join(lines))
        if self.a.earlier:
            ref = self.out / "ref"
            if not (ref / "guard_bounds.json").exists():
                self.log("dry-run", "no <run>/ref yet (run --only fixtures first); aggregation test skipped")
                return
            argv = [sys.executable, str(HERE / "aggregate.py"), "--as-run", self.a.earlier, "--earlier", self.a.earlier,
                    "--ref", str(ref), "--out", str(self.out / "dryrun_earlier"), "--label", "earlier run [CLS], dry run"]
            if self.a.twin:
                argv += ["--twin", self.a.twin]
            p = subprocess.run(argv, capture_output=True, text=True)
            print(p.stdout[-4000:] + p.stderr[-2000:])


def source_files(repo):
    """Every source file of the tree: tracked and untracked-not-ignored, without the generated data,
    the other agents' security/ folder and byte code."""
    p = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       capture_output=True)
    if p.returncode == 0:
        files = [f for f in p.stdout.decode().split("\0") if f]
    else:
        files = [str(x.relative_to(repo)) for x in repo.rglob("*") if x.is_file()]
    keep = []
    for f in files:
        if not (repo / f).is_file():
            continue
        if f.startswith(("security/", ".git/", "build")) or "__pycache__" in f or f.endswith(".pyc"):
            continue
        if f.startswith("server/data/") and not (
                f.startswith(("server/data/generator/", "server/data/gd_tables/", "server/data/sm2fix/"))
                or f == "server/data/guard_bounds.json"
                or re.fullmatch(r"server/data/[a-z0-9]+/(softmax_exp_c|tanh_window|tanh_coeffs)\.npy", f)):
            continue
        keep.append(f)
    return sorted(set(keep))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_lines_present(patch, root):
    """((found, total) added code lines, (found, total) added comment lines) of a unified diff in the
    files under root, line by line; for a patch already in a tree whose context has moved since."""
    cur, added = None, {}
    for l in open(patch, errors="replace").read().splitlines():
        if l.startswith("+++ "):
            cur = l[4:].split("\t")[0]
            cur = cur[2:] if cur.startswith("b/") else cur
            added.setdefault(cur, [])
        elif l.startswith("+") and cur and l[1:].strip():
            added[cur].append(l[1:].rstrip())
    code, com = [0, 0], [0, 0]
    for f, ls in added.items():
        q = pathlib.Path(root) / f
        have = {x.rstrip() for x in q.read_text(errors="replace").splitlines()} if q.exists() else set()
        for x in ls:
            t = x.strip()
            c = com if t.startswith(("//", "#", "*", "/*")) else code
            c[1] += 1
            c[0] += x in have
    return tuple(code), tuple(com)


# the executable and every shared library it loads from inside the build directory, relative paths
ARTIFACT_FILES = ("{ echo bin/obelisk; ldd bin/obelisk | awk '$3 ~ /^\\// {print $3}' | while read -r f; do "
                  "case \"$f\" in \"$PWD\"/*) echo \"${f#$PWD/}\";; esac; done; } | LC_ALL=C sort -u")


def artifact_list(bd):
    """Shell: "sha256  relative path" for the build's executable and its in-build shared libraries."""
    return f"cd {bd} && {ARTIFACT_FILES} | xargs sha256sum"


def build_hash(root):
    """Hash of what the binary is compiled from: the tree without the Python driver, the generators,
    the data tables, run.sh and documentation."""
    root = pathlib.Path(root)
    lines = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        r = str(p.relative_to(root))
        if r.startswith(("fullval/", "server/data/")) or r.endswith(".md") or r in ("run.sh", ".fv_src"):
            continue
        lines.append(f"{sha_file(p)}  {r}")
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def tree_hash(root):
    root = pathlib.Path(root)
    lines = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        lines.append(f"{sha_file(p)}  {p.relative_to(root)}")
    txt = "\n".join(lines) + "\n"
    (root.parent / "source_files.sha256").write_text(txt)
    return hashlib.sha256(txt.encode()).hexdigest()


def print_status(out):
    m = json.loads((pathlib.Path(out) / "manifest.json").read_text())
    print(f"{m['run_id']}  key set {m.get('keyset', {}).get('id', '-')[:16]}  flags {m['config']['flags']}")
    cnt = {}
    for b in ORDER:
        r = m["batches"].get(b)
        if not r:
            continue
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
        last = r["attempts"][-1] if r["attempts"] else {}
        print(f"  {b:12s} {r['status']:9s} attempts {len(r['attempts'])}  {last.get('slot', ''):16s} "
              f"{last.get('result', '')[:60]:60s} {last.get('correct', '')}")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))


def parse_layers(s):
    if s is None:
        return None
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hosts", help="hosts file (outside the repository)")
    ap.add_argument("--out", help="run directory (default: <client scratch>/runs/<run id>)")
    ap.add_argument("--only", help="comma-separated stages: fixtures, build, keys, run, aggregate (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="walk the flow without GPU work: fixture status, "
                    "builds, key plan, dispatch plan, and with --earlier the aggregation on that run's outputs")
    ap.add_argument("--status", action="store_true", help="print the state of --out and exit")
    ap.add_argument("--batches", help="comma-separated subset of the 30 batches")
    ap.add_argument("--layers", help="layer range, e.g. 0 or 0-11 (a smoke test runs fewer than 12)")
    ap.add_argument("--limbs", type=int, default=2, help="RNS limbs kept in what the client receives (default 2)")
    ap.add_argument("--check-drop", action="store_true",
                    help="also send the full ciphertext and check that it decrypts to the same values (smoke test)")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--retry-diverged", action="store_true", help="queue a diverged batch again (same key set)")
    ap.add_argument("--on-diverge", choices=["stop", "continue"], default="stop")
    ap.add_argument("--keep-npy", action="store_true", help="keep every decrypted layer output on the client")
    ap.add_argument("--gpu-free-secs", type=int, default=GPU_FREE_S,
                    help=f"seconds a GPU must have been empty before a batch starts on it (default {GPU_FREE_S})")
    ap.add_argument("--uploads", type=int, default=1, help="concurrent input uploads (default 1)")
    ap.add_argument("--downloads", type=int, default=3, help="concurrent layer-output downloads (default 3)")
    ap.add_argument("--patch", action="append", help="patch file of the final configuration, applied to the run's "
                    "source copy (or verified present); repeatable; its hash goes into every build and record")
    ap.add_argument("--main-hw", type=int, help=f"expected Hamming weight of the main secret (SSE=1 default "
                    f"{DEFAULT_MAIN_HW}, 0 = not checked); measured on the client from the drawn key and compared "
                    "with what key generation and every server step print; the run refuses to start on a mismatch")
    ap.add_argument("--eph-hw", type=int, help=f"expected Hamming weight of the ephemeral ModRaise secret (SSE=1 "
                    f"default {DEFAULT_EPH_HW}, 0 = not checked), from the key generation and server step logs")
    ap.add_argument("--no-final-switches", action="store_true",
                    help="do not require the final configuration's switches (" + ", ".join(FINAL_SWITCHES) + "=1)")
    ap.add_argument("--set-env", action="append", metavar="NAME=VALUE",
                    help="a switch of the final configuration (repeatable): set for every client and server step, "
                         "recorded in env.txt and the manifest; the run refuses to start if run.sh sets it to another "
                         "value or if a node's binary does not read it")
    ap.add_argument("--fixture-ref", help="JSON lines of fixture fingerprints from another copy, to compare")
    ap.add_argument("--fixtures", choices=["jit", "all"], default="jit",
                    help="make every batch fixture in the fixtures stage (all), or each right before its batch (jit)")
    ap.add_argument("--keep-fixtures", dest="prune_fixtures", action="store_false",
                    help="keep the per-layer plaintext references (by default each is deleted on the client once "
                         "its layer is checked: 0.4 GB per layer)")
    ap.add_argument("--earlier",
                    help="decrypted layer-11 [CLS] of an earlier run to compare with (npz of <batch>__cls)")
    ap.add_argument("--twin", help="directory with deployed_sm2fix_<task>.npz (twin_eval.py)")
    a = ap.parse_args()
    a.layers = parse_layers(a.layers)
    a.batches = None if not a.batches else a.batches.split(",")
    if a.status:
        print_status(a.out); return
    if not a.hosts:
        ap.error("--hosts is required")
    if a.batches and any(b not in ORDER for b in a.batches):
        ap.error(f"unknown batch in --batches; valid: {' '.join(ORDER)}")
    client, workers = parse_hosts(a.hosts)
    if a.out:
        rec = pathlib.Path(a.out).resolve() / "source" / "fullval" / "fullval.py"
        if rec.exists() and rec.resolve() != pathlib.Path(__file__).resolve() and not os.environ.get("FV_REEXEC") \
                and rec.read_bytes() != pathlib.Path(__file__).read_bytes():
            # an existing run is driven by the driver of its own source copy
            os.environ["FV_REEXEC"] = "1"
            os.execv(sys.executable, [sys.executable, str(rec)] + sys.argv[1:])
    if not a.out:
        a.out = os.path.join(client.scratch if client.local else os.path.expanduser("~/fullval_runs"), "runs",
                             "fv_" + datetime.datetime.now(UTC).strftime("%Y%m%d_%H%M%S"))
    d = Driver(a, client, workers)
    stages = ["fixtures", "build", "keys", "run", "aggregate"] if not a.only else a.only.split(",")

    def stop(sig, frm):
        d.log("driver", f"signal {sig}: stopping (running steps are killed by PID)")
        d.stop.set()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    d.log("driver", f"run {d.run_id}, flags {d.flags}, {len(d.batches)} batch(es), "
                    f"{len(workers)} worker slot(s), client {client.label}")
    errors = d.preflight()
    d.source()
    if a.dry_run:
        d.dry_run(); return
    if errors and any(s in stages for s in ("build", "keys", "run")):
        raise SystemExit("preflight failed: " + "; ".join(errors))
    if "fixtures" in stages:
        d.fixtures()
    if "build" in stages:
        d.builds()
    if "keys" in stages:
        d.keys()
    if "run" in stages:
        if not d.m.get("keyset"):
            raise SystemExit("no key set yet: run the keys stage first")
        d.run()
    if "aggregate" in stages and all(d.m["batches"].get(b, {}).get("status") in ("done", "diverged")
                                     for b in d.batches) and d.layers == list(range(12)):
        d.aggregate()
    d.log("driver", "finished")


if __name__ == "__main__":
    main()
