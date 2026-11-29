# Stage 1: Compile optimized Rust release binary
FROM rust:1.85-slim-bookworm AS builder
WORKDIR /app

COPY Cargo.toml Cargo.lock ./
# Cache dependency compilation
RUN mkdir src && echo "fn main() {}" > src/main.rs && cargo build --release && rm -rf src

COPY src ./src
COPY static ./static
RUN touch src/main.rs && cargo build --release

# Stage 2: Minimal cross-platform runtime image (~35 MB + 11.8 MB models)
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/target/release/tf-jst /usr/local/bin/tf-jst
COPY models/*.bin ./models/

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "tf-jst serve --models-dir /app/models --port ${PORT:-8000}"]
