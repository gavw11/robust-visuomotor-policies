import argparse, os, subprocess, time, shutil, yaml
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True)
ap.add_argument("--seeds", type=int, nargs="*")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/sweep.yaml"))                    
st = cfg["stages"][args.stage]                     
lr = Path(os.path.expanduser(cfg["lerobot_dir"]))                   
out = Path("results/runs").resolve() / args.stage
seeds = args.seeds or st["seeds"]
kind = st.get("kind", "blank")
tag = "" if kind == "blank" else f"_{kind}"
print(args.stage, seeds, st["modes"], st["durations"])

runs = [(seed, mode, d) for seed in seeds for mode in st["modes"] for d in st["durations"]]

def command(seed, mode, folder):
    cmd = ["lerobot-eval",
           "--policy.path=" + cfg["checkpoint"].format(seed=seed),        
           "--env.type=aloha", "--env.task=AlohaTransferCube-v0",
           f"--eval.n_episodes={st['episodes']}",
           f"--eval.batch_size={cfg['batch_size']}",
           f"--seed={st['env_seed']}",
           f"--output_dir={folder}"]
    return cmd + cfg["modes"][mode]["flags"]

def variables(mode, d, folder):
    env = dict(os.environ,
               PYTHONPATH=str(Path("scripts").resolve()),            
               RVP_DURATION=str(d),
               RVP_GLITCH_SEED=str(cfg["glitch_seed"]),
               RVP_OUT=str(folder / "rvp.npz"),
               RVP_CF="1" if st.get("cf") else "0",
               RVP_KIND=kind,
               RVP_PLANS="1" if st.get("plans") else "0")
    rule = cfg["modes"][mode]["rule"]
    if rule:
        env["RVP_RULE"] = rule
    return env

for i, (seed, mode, d) in enumerate(runs):
    folder = out / f"s{seed}_{mode}{tag}_d{d}"
    cmd = command(seed, mode, folder)
    env = variables(mode, d, folder)
    if args.dry_run:
        mine = " ".join(f"{k}={v}" for k, v in env.items() if k.startswith("RVP_"))
        print(mine, " ".join(cmd), "\n")
        continue

    if (folder / "eval_info.json").exists():
        print("skip", folder.name)        
        continue
    if folder.exists():
        shutil.rmtree(folder)
    log = Path(str(folder) + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=lr, env=env, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        done_at = None
        while p.poll() is None:
            time.sleep(5)
            if done_at is None and (folder / "eval_info.json").exists():
                done_at = time.time()
            if done_at and time.time() - done_at > 60:
                print("finished but stuck on exit, killing", folder.name)
                os.killpg(p.pid, 9)
                p.wait()
    secs = time.time() - t0
    if p.returncode != 0 and not (folder / "eval_info.json").exists():
        raise SystemExit(f"{folder.name} failed, see {log}")

    rate = [line.strip() for line in open(log) if "Success rate" in line]
    per_ep = secs / st["episodes"]
    hours_left = (len(runs) - i - 1) * st["episodes"] * per_ep / 3600
    print(folder.name, rate[-1] if rate else "no Success rate line",
          f"{per_ep:.1f} s/episode, about {hours_left:.1f} h left")
