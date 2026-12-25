bin := home_directory() / ".local/bin"
exe := "fintax"

check:
    blood check
    blood lint

test: check
    blood test

build: check
    mkdir -p target/blood
    blood build --release --lto full fintax.main -o target/blood/fintax

clean:
    rm -rf target

install: build
    mkdir -p "{{bin}}"
    install -m 0755 "target/blood/{{exe}}" "{{bin}}/{{exe}}"

uninstall:
    rm -f "{{bin}}/{{exe}}"

gen-model:
    python3 tools/gen_fintax_model.py

gen-test-data: build
    python3 tools/gen_fintax_test_data.py

corpus-fetch:
    python3 training/build_corpus.py --fetch-oss --fetch-only

corpus-build:
    python3 training/build_corpus.py --clean

train:
    uv run --with numpy --with scipy --with scikit-learn python training/train.py --curated "" --extra .fintax-data/train
    python3 tools/gen_fintax_model.py

eval: build
    mkdir -p .fintax-data/reports
    python3 training/evaluate.py --dir .fintax-data/val --bin target/blood/fintax --jobs 8 --json-out .fintax-data/reports/val.json
    python3 training/evaluate.py --dir .fintax-data/blind --bin target/blood/fintax --jobs 8 --no-segments --json-out .fintax-data/reports/blind.json
    python3 training/probes.py --bin target/blood/fintax --json-out .fintax-data/reports/probes.json

rebuild-all: corpus-fetch corpus-build train build eval
