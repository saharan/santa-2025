#! /bin/bash

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 [debug|release]"
  exit 1
fi

MODE=$1
if [ "$MODE" == "debug" ]; then
    FLAGS="-fdiagnostics-color=always -g3 -O0 -mavx2 -mfma -Wl,-z,stack-size=1073741824 -Wall -Wunused -Werror -Wno-error=parentheses -Wno-parentheses -std=c++20"
    OUTPUT_DIR="debug"
    echo "Build mode: Debug"
elif [ "$MODE" == "release" ]; then
    FLAGS="-fdiagnostics-color=always -g -O3 -mavx2 -ffp-contract=fast -mfma -Wall -Wunused -Werror -Wno-error=parentheses -Wno-parentheses -std=c++20"
    OUTPUT_DIR="release"
    echo "Build mode: Release"
else
    echo "Invalid mode: $MODE. Use 'debug' or 'release'."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Setting ulimit..."
ulimit -s 134217728

SINGLE_SRC="Main_single.cpp"
echo "Generating single-file source: $SINGLE_SRC"

awk '
{
    if ($0 ~ /^[[:space:]]*#include[[:space:]]+"Main\.h"[[:space:]]*$/) {
        while ((getline line < "Main.h") > 0) {
            print line
        }
        close("Main.h")
    } else {
        print
    }
}
' Main.cpp > "$SINGLE_SRC"

if [ $? -ne 0 ]; then
    echo "Failed to generate single-file source."
    exit 1
fi

echo "Starting compilation: /usr/bin/g++ $FLAGS -o $OUTPUT_DIR/Main Main.cpp"
/usr/bin/g++ $FLAGS -o "$OUTPUT_DIR/Main" Main.cpp

if [ $? -ne 0 ]; then
    echo "Compilation failed."
    exit 1
fi

echo "Build complete."
echo "Submission source generated: $SINGLE_SRC"
