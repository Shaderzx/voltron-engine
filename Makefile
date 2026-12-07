.PHONY: all build clean test

all: build

build:
	@if [ ! -f build/CMakeCache.txt ]; then \
		if command -v ninja >/dev/null 2>&1; then cmake -B build -G Ninja; else cmake -B build; fi; \
	fi
	cmake --build build -j

test: build
	./build/test_voltron_core

clean:
	rm -rf build
