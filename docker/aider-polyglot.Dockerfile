# Aider polyglot benchmark (layer 4) = Aider v0.86.0's own benchmark image + the pinned polyglot exercises
# (Aider-AI/polyglot-benchmark @7e0611e), with Gradle/JUnit and Cargo caches warmed at BUILD time so the exercises'
# tests run inside a container that has no internet (it joins only the internal lab network to reach llm:8080).
# Build context: work/aider (holds polyglot-benchmark/).
FROM codequant/aider-bench:v0.86.0
COPY polyglot-benchmark /opt/polyglot-benchmark
# Warm Gradle for EVERY Java exercise: some (hangman, rest-api) need their own jars (RxJava, org.json).
# `test` (not compileTestJava): the JUnit engine is a RUNTIME dependency and must be cached too. Then restore the
# exercise templates to pristine (no build/ or .gradle/ leftovers that Aider would copy into each run).
RUN for d in /opt/polyglot-benchmark/java/exercises/practice/*/; do (cd "$d" && ./gradlew --no-daemon -q test > /dev/null 2>&1 || true); done; \
    ls /root/.gradle/wrapper/dists; du -sh /root/.gradle/caches/modules-2 | cut -f1; \
    git -C /opt/polyglot-benchmark clean -fdxq && git -C /opt/polyglot-benchmark status --short | head -3
# Pre-fetch every crate the exercises' reference solutions use (.meta/Cargo-example.toml), so a model that adds e.g.
# `regex` can still build with no network; cargo then runs offline from this cache.
RUN for d in /opt/polyglot-benchmark/rust/exercises/practice/*/; do \
      (cd "$d" && cargo fetch -q) || true; \
      if [ -f "$d/.meta/Cargo-example.toml" ]; then t=$(mktemp -d); cp -r "$d"/. "$t"; cp "$d/.meta/Cargo-example.toml" "$t/Cargo.toml"; \
        (cd "$t" && cargo fetch -q) || true; rm -rf "$t"; fi; done
ENV CARGO_NET_OFFLINE=true
# Aider's Dockerfile installs `jest` unpinned; Jest 30 dropped the toThrowError alias the exercises' specs use, so
# correct solutions failed. Pin the Jest 29 line its published runs used (verified with reference solutions offline).
RUN cd /npm-install && npm install --no-audit --no-fund jest@29.7.0 && npx jest --version
ENV AIDER_DOCKER=1 AIDER_BENCHMARK_DIR=/benchmarks
WORKDIR /aider
