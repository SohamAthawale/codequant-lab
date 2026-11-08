#!/bin/bash
# Runs INSIDE codequant/aider-polyglot with --network none: every exercise's reference solution (mapped onto the
# solution files listed in .meta/config.json) must pass with the test command Aider uses.
B=/opt/polyglot-benchmark; W=/tmp/ref
for d in $B/*/exercises/practice/*/; do
  lang=$(echo "$d" | awk -F/ '{print $(NF-4)}'); ex=$(basename "$d"); mkdir -p "$W/$lang"; rm -rf "$W/$lang/$ex"
  cp -r "$d" "$W/$lang/$ex"; cd "$W/$lang/$ex" || continue       # keep the real dir name (C++ CMake derives names from it)
  python3 - <<'PY'
import json, shutil
c = json.load(open(".meta/config.json"))["files"]
for src in c.get("example", []):               # match by extension (C++ lists 2 solution files, 1 example .h)
    ext = src.rsplit(".", 1)[-1]
    for dst in c.get("solution", []):
        if dst.rsplit(".", 1)[-1] == ext:
            shutil.copy(src, dst)
PY
  [ -f .meta/Cargo-example.toml ] && cp .meta/Cargo-example.toml Cargo.toml
  case $lang in
    java) cp -r .meta/src/reference/java/. src/main/java/; sed -i 's/@Disabled.*//' src/test/java/*.java; cmd="./gradlew test";;   # multi-file references
    rust) cmd="cargo test -- --include-ignored";;
    go) cmd="go test ./...";;
    javascript) cmd="/aider/benchmark/npm-test.sh";;
    cpp) cmd="/aider/benchmark/cpp-test.sh";;
    python) cmd="pytest -q";;
  esac
  if timeout 300 bash -c "$cmd" > /tmp/out.txt 2>&1; then echo "PASS $lang/$ex"; else echo "FAIL $lang/$ex :: $(grep -iE 'error|could not|cannot|fail' /tmp/out.txt | head -1 | cut -c1-140)"; fi
done
