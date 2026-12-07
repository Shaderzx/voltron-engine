.PHONY: all build clean test

all: build

build:
	cmake -B build -G Ninja
	cmake --build build

test: build
	./build/test_voltron_core

clean:
	rm -rf build
