#!/usr/bin/env python3
"""Build an unprivileged Ubuntu 24.04 (noble) root tree with the toolchain cmix-neif-2.0 pins.

No root, no apt, no maintainer scripts: the package indexes of the Ubuntu archive snapshot named in
neif2's install.sh are read, the dependency closure of the build packages is resolved here, each
.deb is downloaded (sha256 checked against the index) and unpacked with `dpkg-deb -x`.
The tree is then used through bwrap (scripts/neif2/in_rootfs.sh).

usage: make_rootfs.py <rootfs dir> [<deb cache dir>]
"""
import hashlib, lzma, os, re, subprocess, sys, urllib.request

SNAP = "20260927T160000Z"
BASE = f"https://snapshot.ubuntu.com/ubuntu/{SNAP}"
SUITES = ["noble-updates", "noble-security", "noble"]  # priority order
COMPS = ["main", "universe"]
WANT = ("build-essential make binutils gawk python3 clang-18 lld-18 llvm-18 libclang-rt-18-dev "
        "bash dash coreutils tar sed grep findutils diffutils gzip patch time").split()
REFERENCE = """clang-18=1:18.1.3-1ubuntu1 libclang-cpp18=1:18.1.3-1ubuntu1 libllvm18=1:18.1.3-1ubuntu1
libclang-common-18-dev=1:18.1.3-1ubuntu1 libclang-rt-18-dev=1:18.1.3-1ubuntu1 lld-18=1:18.1.3-1ubuntu1
llvm-18=1:18.1.3-1ubuntu1 llvm-18-linker-tools=1:18.1.3-1ubuntu1 gcc=4:13.2.0-7ubuntu1 g++=4:13.2.0-7ubuntu1
gcc-13=13.3.0-6ubuntu2~24.04.1 gcc-13-x86-64-linux-gnu=13.3.0-6ubuntu2~24.04.1 g++-13=13.3.0-6ubuntu2~24.04.1
g++-13-x86-64-linux-gnu=13.3.0-6ubuntu2~24.04.1 cpp-13-x86-64-linux-gnu=13.3.0-6ubuntu2~24.04.1
libgcc-13-dev=13.3.0-6ubuntu2~24.04.1 libstdc++-13-dev=13.3.0-6ubuntu2~24.04.1 libstdc++6=14.2.0-4ubuntu2~24.04.1
libgcc-s1=14.2.0-4ubuntu2~24.04.1 libc6=2.39-0ubuntu8.9 libc6-dev=2.39-0ubuntu8.9 libc-dev-bin=2.39-0ubuntu8.9
linux-libc-dev=6.8.0-142.142 binutils=2.42-4ubuntu2.10 binutils-x86-64-linux-gnu=2.42-4ubuntu2.10
libbinutils=2.42-4ubuntu2.10 libgmp10=2:6.3.0+dfsg-2ubuntu6.1 libmpfr6=4.2.1-1build1.1 libmpc3=1.3.1-1build1.1
libisl23=0.26-3build1.1 make=4.3-4.1build2 gawk=1:5.2.1-2ubuntu0.1 python3.12-minimal=3.12.3-1ubuntu0.17""".split()


def fetch(url, path):
    if not os.path.exists(path):
        tmp = path + ".part"
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.rename(tmp, path)
    return path


def main():
    root = os.path.abspath(sys.argv[1])
    cache = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else root + ".debs")
    os.makedirs(cache, exist_ok=True)
    pkgs, provides = {}, {}
    for suite in SUITES:
        for comp in COMPS:
            p = fetch(f"{BASE}/dists/{suite}/{comp}/binary-amd64/Packages.xz",
                      os.path.join(cache, f"Packages_{suite}_{comp}.xz"))
            for para in lzma.open(p, "rt", encoding="utf-8").read().split("\n\n"):
                d = dict(re.findall(r"^([A-Za-z0-9-]+): (.*(?:\n .*)*)", para, re.M))
                n = d.get("Package")
                if not n or n in pkgs:  # first suite in priority order wins
                    continue
                pkgs[n] = d
                for pv in d.get("Provides", "").split(","):
                    pv = pv.strip().split(" ")[0]
                    if pv:
                        provides.setdefault(pv, []).append(n)
    todo, done = list(WANT), []
    while todo:
        n = todo.pop()
        if n in done:
            continue
        if n not in pkgs:
            cands = provides.get(n, [])
            got = [c for c in cands if c in done]
            if got or not cands:
                if not cands:
                    print("unresolved:", n, file=sys.stderr)
                continue
            todo.append(sorted(cands)[0])
            continue
        done.append(n)
        d = pkgs[n]
        for field in ("Pre-Depends", "Depends"):
            for dep in d.get(field, "").split(","):
                alt = dep.split("|")[0].strip()
                alt = re.sub(r"\s*\(.*?\)", "", alt).split(":")[0].strip()
                if alt:
                    todo.append(alt)
    bad = 0
    for ref in REFERENCE:
        n, v = ref.split("=", 1)
        have = pkgs[n]["Version"] if n in done else None
        if have != v:
            bad += 1
            print(f"VERSION DIFFERS {n}: resolved {have}, reference {v}")
    print(f"{len(done)} packages resolved; {len(REFERENCE) - bad}/{len(REFERENCE)} reference versions match")
    os.makedirs(root, exist_ok=True)
    for d in ("usr/bin", "usr/sbin", "usr/lib", "usr/lib64", "tmp", "proc", "dev", "work", "etc"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    for l in ("bin", "sbin", "lib", "lib64"):
        if not os.path.lexists(os.path.join(root, l)):
            os.symlink("usr/" + l, os.path.join(root, l))
    with open(os.path.join(root, "PACKAGES.txt"), "w") as lst:
        for n in sorted(done):
            d = pkgs[n]
            deb = fetch(f"{BASE}/{d['Filename']}", os.path.join(cache, os.path.basename(d["Filename"])))
            h = hashlib.sha256(open(deb, "rb").read()).hexdigest()
            assert h == d["SHA256"], f"sha256 mismatch for {deb}"
            # this NFS rejects ':' in file names (only perl man pages have one): skip those
            p1 = subprocess.Popen(["dpkg-deb", "--fsys-tarfile", deb], stdout=subprocess.PIPE)
            subprocess.run(["tar", "-x", "-C", root, "--exclude=*:*", "--no-same-owner"], stdin=p1.stdout, check=True)
            assert p1.wait() == 0
            lst.write(f"{n}={d['Version']} {h}\n")
    # what maintainer scripts / alternatives would have created
    for link, target in (("usr/bin/sh", "dash"), ("usr/bin/awk", "gawk"), ("usr/bin/cc", "gcc"), ("usr/bin/c++", "g++")):
        p = os.path.join(root, link)
        if not os.path.lexists(p):
            os.symlink(target, p)
    print("rootfs ready:", root)


if __name__ == "__main__":
    main()
